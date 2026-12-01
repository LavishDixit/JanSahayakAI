
import os
import re
import gc
import sys
import json
import time
import numpy as np
from collections import OrderedDict
from threading import Lock
from dotenv import load_dotenv
from fastembed import TextEmbedding
from rank_bm25 import BM25Okapi

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# ============================================================
# CONFIG
# ============================================================
EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
GEMINI_MODEL_NAME = "gemini-3.5-flash-lite"

SEMANTIC_WEIGHT = 0.5
KEYWORD_WEIGHT = 0.5
TOP_K_CHUNKS = 5          # chunks for the first answer attempt
WIDE_TOP_K = 10           # chunks for the second attempt

QUERY_REWRITE = os.getenv("QUERY_REWRITE", "1") != "0"
GEMINI_TRANSPORT = os.getenv("GEMINI_TRANSPORT", "rest")          # 'rest' or 'grpc'
GEMINI_TIMEOUT_S = int(os.getenv("GEMINI_TIMEOUT_S", "25"))
REWRITE_TIMEOUT_S = int(os.getenv("REWRITE_TIMEOUT_S", "8"))
ANSWER_MAX_WORDS = int(os.getenv("ANSWER_MAX_WORDS", "160"))   # shorter answers = faster answers
MAX_OUTPUT_TOKENS = int(os.getenv("MAX_OUTPUT_TOKENS", "1000"))
CACHE_SIZE = 128

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INDEX_DIR = os.path.join(BASE_DIR, "data", "index")
MODEL_CACHE_DIR = os.path.join(BASE_DIR, "models")  # kept inside the project (git-ignored), so no re-download


def tokenize(text):
    # Interning makes repeated words share one string object (saves RAM).
    return [sys.intern(t) for t in re.findall(r"\w+", text.lower())]


def _name_tokens(filename):
    """File name as plain words, e.g. 'PM Krishi Sinchayee Yojana (PMKSY) - Irrigation.pdf'."""
    return re.sub(r"[_\-\u2013\u2014.()]+", " ", os.path.splitext(filename)[0])


def log(msg):
    try:
        print(msg)
    except Exception:
        print(msg.encode("ascii", "backslashreplace").decode())


# ============================================================
# Startup (runs once)
# ============================================================
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError("GEMINI_API_KEY nahi mili! Local: .env file, Render: Environment variable.")

# 1) Embedding model first (largest startup memory spike)
print("Loading embedding model...")
embedding_model = TextEmbedding(model_name=EMBEDDING_MODEL_NAME, cache_dir=MODEL_CACHE_DIR, threads=1)
try:
    list(embedding_model.embed(["warm up"]))   # first inference is slow; do it now, not on the first user question
except Exception as e:
    print(f"[warm-up skipped] {e}")
gc.collect()

# 2) Index snapshot + BM25
print("Loading index snapshot...")
embeddings = np.load(os.path.join(INDEX_DIR, "embeddings.npy")).astype(np.float32)
with open(os.path.join(INDEX_DIR, "chunks.json"), "r", encoding="utf-8") as f:
    chunks = json.load(f)

if embeddings.shape[0] != len(chunks):
    raise ValueError("embeddings.npy and chunks.json do not match - run scripts/export_index.py again")

documents = [c["text"] for c in chunks]
metadatas = [{"filename": c["filename"], "jurisdiction": c["jurisdiction"]} for c in chunks]
embedding_norms = np.linalg.norm(embeddings, axis=1)

bm25 = BM25Okapi([tokenize(_name_tokens(m["filename"]) + " " + doc) for m, doc in zip(metadatas, documents)])
gc.collect()

# 3) Gemini client last (grpc import is heavy)
import google.generativeai as genai

genai.configure(api_key=api_key, transport=GEMINI_TRANSPORT)
gemini_model = genai.GenerativeModel(GEMINI_MODEL_NAME)
print(f"Ready! Total chunks loaded: {len(documents)} | query rewrite: {'ON' if QUERY_REWRITE else 'OFF'} | gemini transport: {GEMINI_TRANSPORT}")

# ============================================================
# FastAPI app
# ============================================================
app = FastAPI(title="JanSahayak API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class QuestionRequest(BaseModel):
    question: str


class SourceInfo(BaseModel):
    filename: str
    jurisdiction: str


class AnswerResponse(BaseModel):
    answer: str
    sources: list[SourceInfo]


def normalize_scores(scores):
    scores = np.array(scores, dtype=float)
    min_s, max_s = scores.min(), scores.max()
    if max_s - min_s < 1e-9:
        return np.zeros_like(scores)
    return (scores - min_s) / (max_s - min_s)


def memory_info():
    """Current and peak resident memory in MB (Linux hosts like Render; None elsewhere)."""
    info = {"rss_mb": None, "peak_mb": None}
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    info["rss_mb"] = round(int(line.split()[1]) / 1024)
                elif line.startswith("VmHWM:"):
                    info["peak_mb"] = round(int(line.split()[1]) / 1024)
    except Exception:
        pass
    return info


# ---------------- query rewrite (romanised Hindi / typos) ----------------
_rewrite_off_until = 0.0   # after a failed rewrite call, skip rewriting for 2 minutes

HINGLISH_MARKERS = {
    "ke", "ka", "ki", "ko", "me", "mein", "mai", "hai", "hain", "hoon", "kya", "kaise", "kab",
    "kaun", "kitna", "kitne", "batao", "bataiye", "btao", "mujhe", "mera", "meri", "mere",
    "chahiye", "milta", "milegi", "milega", "karna", "kare", "karo", "wala", "wali", "liye",
    "baare", "bare", "yojana",
}


def needs_rewrite(query):
    if not QUERY_REWRITE or time.time() < _rewrite_off_until:
        return False
    if re.search(r"[\u0900-\u097F]", query):  # already Devanagari
        return False
    words = re.findall(r"[a-zA-Z]+", query.lower())
    if not words:
        return False
    if len(words) <= 4:
        return True
    return any(w in HINGLISH_MARKERS for w in words)


def rewrite_query(query):
    """Ask Gemini for corrected English + Hindi (Devanagari) keywords; fall back to the original query."""
    global _rewrite_off_until
    prompt = (
        "You help a search system over Indian government scheme documents (English and Hindi).\n"
        "The user question below may be English, romanised Hindi or contain typos.\n"
        "Output ONE line of search keywords: (1) the corrected English keywords, including the full official scheme "
        "name and its common abbreviation if you know it (for example PMKSY, PM-KISAN, PMFBY, AB PM-JAY); "
        "(2) then the same keywords in Hindi (Devanagari). No explanation, no quotes, no numbering.\n\n"
        f"Question: {query}\nKeywords:"
    )
    try:
        resp = gemini_model.generate_content(
            prompt,
            generation_config={"temperature": 0, "max_output_tokens": 200},
            request_options={"timeout": REWRITE_TIMEOUT_S},
        )
        extra = " ".join(resp.text.split())
        if extra:
            return f"{query} {extra[:300]}"
    except Exception as e:
        _rewrite_off_until = time.time() + 120
        log(f"[rewrite skipped for 120s] {e}")
    return query


def combined_scores(query):
    query_embedding = np.array(list(embedding_model.embed([query]))[0], dtype=np.float32)
    semantic_scores = embeddings @ query_embedding / (embedding_norms * np.linalg.norm(query_embedding))
    keyword_scores = bm25.get_scores(tokenize(query))
    return SEMANTIC_WEIGHT * normalize_scores(semantic_scores) + KEYWORD_WEIGHT * normalize_scores(keyword_scores)


def _ranks(scores):
    order = np.argsort(-scores)
    ranks = np.empty_like(order)
    ranks[order] = np.arange(len(scores))
    return ranks


def hybrid_retrieve(question, search_query=None, top_k=WIDE_TOP_K):
    """Rank chunks for the question. If a rewritten query exists, fuse both rankings (reciprocal rank fusion),
    so a bad rewrite cannot hide what the original wording would have found, and the other way round."""
    scores = combined_scores(question)
    if search_query and search_query != question:
        scores = 1.0 / (60 + _ranks(scores)) + 1.0 / (60 + _ranks(combined_scores(search_query)))

    top_indices = np.argsort(scores)[::-1][:top_k]
    return [
        {
            "text": documents[idx],
            "filename": metadatas[idx]["filename"],
            "jurisdiction": metadatas[idx]["jurisdiction"],
        }
        for idx in top_indices
    ]


def _context_text(retrieved_chunks):
    blocks = []
    for i, chunk in enumerate(retrieved_chunks, start=1):
        blocks.append(f"[Excerpt {i} | {chunk['filename']} | {chunk['jurisdiction']}]\n{chunk['text']}")
    return "\n\n".join(blocks)


def build_prompt(query, retrieved_chunks):
    context_text = _context_text(retrieved_chunks)
    prompt = f"""You are JanSahayak, an assistant that answers questions about Indian government schemes using ONLY the document excerpts given below.

RULES:
1. Use only the CONTEXT below. Never invent figures, dates, names or conditions.
2. The question may be in English, Hindi (Devanagari) or romanised Hindi, and scheme names may appear in either script in the CONTEXT (for example 'devnarayan' = देवनारायण, 'scooty' = स्कूटी, 'yojana' = योजना). Treat them as the same.
3. If the question is only a scheme name or a topic, give a short overview from the CONTEXT: what it is, who it is for, the main benefits and key conditions.
4. If the CONTEXT answers the question fully or partly, give that information and say clearly which part is missing. Partial or incomplete information is NOT a reason to refuse. Reply with exactly NOT_FOUND (nothing else) ONLY when the CONTEXT contains nothing at all about the scheme or topic asked.
5. Reply in the language of the question: English -> English; Hindi in Devanagari -> Hindi; romanised Hindi -> simple romanised Hindi (Hinglish).
6. Be clear and direct and keep the answer within about {ANSWER_MAX_WORDS} words unless the question explicitly asks for full details. Use short bullet points for eligibility, amounts and required documents.
7. End with a line 'Source(s):' followed by each source file name once, exactly as written in the excerpt headers.

CONTEXT:
{context_text}

QUESTION: {query}

ANSWER:"""
    return prompt


def build_summary_prompt(query, retrieved_chunks):
    """Second attempt after NOT_FOUND: ask for a summary of what the excerpts say (models refuse this less often)."""
    context_text = _context_text(retrieved_chunks)
    prompt = f"""You are JanSahayak. The CONTEXT below was retrieved from Indian government scheme documents for this user input: "{query}"

TASK: Summarise what the CONTEXT says that is relevant to the user input. If the input is only a scheme name or a topic, give a short overview: what it is, who it is for, the main benefits and the key conditions. Say clearly if some parts are missing from the CONTEXT.

RULES:
- Use only the CONTEXT. Never invent figures, dates, names or conditions.
- The CONTEXT may use Hindi (Devanagari) or English for the same scheme name.
- Reply with exactly NOT_FOUND (nothing else) ONLY if the CONTEXT contains nothing at all about the topic.
- Reply in the language of the user input (English -> English; Hindi in Devanagari -> Hindi; romanised Hindi -> simple romanised Hindi).
- Keep it within about {ANSWER_MAX_WORDS} words, with short bullet points.
- End with a line 'Source(s):' followed by each source file name once, exactly as written in the excerpt headers.

CONTEXT:
{context_text}

ANSWER:"""
    return prompt


# ---------------- small in-memory answer cache ----------------
_answer_cache = OrderedDict()
_cache_lock = Lock()


def _cache_key(question):
    return " ".join(question.lower().split())


def cache_get(key):
    with _cache_lock:
        if key in _answer_cache:
            _answer_cache.move_to_end(key)
            return _answer_cache[key]
    return None


def cache_put(key, value):
    with _cache_lock:
        _answer_cache[key] = value
        _answer_cache.move_to_end(key)
        while len(_answer_cache) > CACHE_SIZE:
            _answer_cache.popitem(last=False)


# ---------------- answer clean-up and sources ----------------
_DEVANAGARI_MARKS = r"[\u0900-\u0903\u093A-\u094F\u0951-\u0957\u0962\u0963]"


def clean_answer(text):
    text = (text or "").strip()
    # a newline directly before a Devanagari vowel sign / virama / nasal mark splits a word: join it
    text = re.sub(r"\n+(?=" + _DEVANAGARI_MARKS + ")", "", text)
    # short one-paragraph answers should not be broken over several lines
    if "\n" in text and len(text) < 220 and not re.search(r"(^|\n)\s*([-*\u2022]|\d+\.)", text):
        text = " ".join(text.split())
    return text


def cited_sources(answer_text, unique_keys):
    """Keep only the retrieved documents whose file name appears in the answer text."""
    low = answer_text.lower()
    cited = []
    for filename, jurisdiction in unique_keys:
        stem = os.path.splitext(filename)[0].lower()
        if stem and stem in low:
            cited.append((filename, jurisdiction))
    return cited


_FOREIGN_SCRIPTS = r"[\u0980-\u0DFF\u25CC]"   # Bengali..Sinhala + dotted circle; Devanagari (U+0900-097F) is kept


def strip_foreign_scripts(text):
    """Remove stray characters from unrelated scripts that the model occasionally emits."""
    return re.sub(_FOREIGN_SCRIPTS, "", text)


def strip_sources_line(text):
    """The UI shows sources separately, so drop the trailing 'Source(s):' line from the answer text."""
    idx = text.lower().rfind("source(s):")
    if idx != -1 and len(text) - idx <= 500:
        text = text[:idx]
    return text.rstrip(" *\n")


def is_abstention(text):
    t = (text or "").strip()
    if not t or re.match(r"^\W*NOT_FOUND\b", t, flags=re.I):
        return True
    return len(t) < 260 and bool(re.search(r"not available in the provided|उपलब्ध नहीं|uplabdh nahi", t, flags=re.I))


_STRICT_HINGLISH = HINGLISH_MARKERS - {"yojana", "me"}


def not_found_message(question):
    if re.search(r"[\u0900-\u097F]", question):
        return "यह जानकारी उपलब्ध दस्तावेज़ों में नहीं है।"
    if set(re.findall(r"[a-zA-Z]+", question.lower())) & _STRICT_HINGLISH:
        return "Yeh jaankari diye gaye documents me uplabdh nahi hai."
    return "This information is not available in the provided documents."


def call_llm(prompt):
    response = gemini_model.generate_content(
        prompt,
        generation_config={"temperature": 0.2, "max_output_tokens": MAX_OUTPUT_TOKENS},
        request_options={"timeout": GEMINI_TIMEOUT_S},
    )
    return response.text


def excerpt_fallback(retrieved_chunks):
    """Shown when Gemini does not answer: the most relevant document excerpts, with file names."""
    lines = ["The AI answering service did not respond in time, so here are the most relevant excerpts from the documents instead. Please open the source files for full details."]
    seen = set()
    for c in retrieved_chunks:
        if c["filename"] in seen:
            continue
        seen.add(c["filename"])
        snippet = " ".join(c["text"].split())[:450]
        lines.append(f"- {c['filename']}: {snippet}...")
        if len(seen) == 3:
            break
    return "\n".join(lines)


@app.get("/")
def health_check():
    mem = memory_info()
    return {
        "status": "JanSahayak API chal raha hai",
        "total_chunks": len(documents),
        "memory_mb": mem["rss_mb"],
        "peak_memory_mb": mem["peak_mb"],
        "query_rewrite": QUERY_REWRITE,
        "gemini_transport": GEMINI_TRANSPORT,
        "cached_answers": len(_answer_cache),
    }


@app.get("/documents")
def list_documents():
    seen = set()
    doc_list = []
    for meta in metadatas:
        key = (meta["filename"], meta["jurisdiction"])
        if key not in seen:
            seen.add(key)
            doc_list.append({"filename": meta["filename"], "jurisdiction": meta["jurisdiction"]})
    doc_list.sort(key=lambda d: (d["jurisdiction"], d["filename"]))
    return {"total": len(doc_list), "documents": doc_list}


def _unique_keys(chunks):
    keys, seen = [], set()
    for c in chunks:
        k = (c["filename"], c["jurisdiction"])
        if k not in seen:
            seen.add(k)
            keys.append(k)
    return keys


@app.post("/ask", response_model=AnswerResponse)
def ask_question(request: QuestionRequest):
    question = request.question.strip()
    key = _cache_key(question)
    cached = cache_get(key)
    if cached is not None:
        log(f"[cache hit] {question!r}")
        return cached

    t0 = time.perf_counter()
    search_query = rewrite_query(question) if needs_rewrite(question) else question
    t1 = time.perf_counter()
    all_chunks = hybrid_retrieve(question, search_query, top_k=WIDE_TOP_K)
    retrieved_chunks = all_chunks[:TOP_K_CHUNKS]
    t2 = time.perf_counter()

    used_chunks = retrieved_chunks
    llm_ok = True
    retried = False
    found = True
    try:
        raw = call_llm(build_prompt(question, retrieved_chunks))
        if is_abstention(raw):
            retried = True
            used_chunks = all_chunks                      # wider net, summarise-style prompt
            raw = call_llm(build_summary_prompt(question, all_chunks))
        unique_keys = _unique_keys(used_chunks)
        if is_abstention(raw):
            found = False
            answer_text = not_found_message(question)
            chosen = []
        else:
            cited = cited_sources(raw, unique_keys)       # file names appear in the raw 'Source(s):' line
            answer_text = clean_answer(strip_foreign_scripts(strip_sources_line(raw)))
            if cited:
                chosen = cited
            elif len(answer_text) >= 160:                 # a real answer that forgot to list files
                chosen = unique_keys
            else:
                chosen = []
    except Exception as e:
        llm_ok = False
        log(f"[gemini failed] {e}")
        unique_keys = _unique_keys(used_chunks)
        answer_text = excerpt_fallback(retrieved_chunks)
        chosen = cited_sources(answer_text, unique_keys)
    t3 = time.perf_counter()

    log(
        f"[timing] rewrite={t1 - t0:.2f}s retrieve={t2 - t1:.2f}s gemini={t3 - t2:.2f}s "
        f"ok={llm_ok} retried={retried} found={found} | query={search_query[:100]!r} "
        f"| top5={[k[0] for k in _unique_keys(retrieved_chunks)]} | shown={[k[0] for k in chosen]}"
    )

    result = AnswerResponse(
        answer=answer_text,
        sources=[SourceInfo(filename=f, jurisdiction=j) for f, j in chosen],
    )
    if chosen and llm_ok and found:      # cache only real, sourced answers
        cache_put(key, result)
    return result
