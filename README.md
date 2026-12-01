# JanSahayak

**An AI assistant that answers questions about Indian government schemes, in English or Hindi, using only real government documents, and shows its sources.**

Final-year B.Tech (CSE – AI & ML) capstone project, VIT Bhopal University (DSN4091).

> **Disclaimer:** JanSahayak is a student project. It is **not** an official Government of India or State Government product. Answers are generated from publicly available scheme documents that may be outdated. Always confirm eligibility and application details with the concerned authority.

**Live demo:** _add link after deployment_

---

## What it does

Scheme rules (eligibility, income limits, amounts) are spread across long PDFs on many portals, often scanned and often in Hindi. JanSahayak lets a user ask a question in plain language and returns an answer written only from the relevant parts of those documents, along with the documents it searched.

- Question answering in **English and Hindi**
- **Retrieval-Augmented Generation (RAG)**: the LLM sees only retrieved document text, and is told to say so when the answer is not in the documents
- **Hybrid retrieval**: semantic (embedding) search combined with BM25 keyword search
- **OCR** for scanned PDFs (Tesseract, Hindi + English)
- Per-document **classification**, **entity extraction** and **summaries** (stored as metadata)
- REST API (FastAPI) and a plain HTML/CSS/JavaScript frontend

## Coverage

63 documents:

| Jurisdiction | Documents | Domains |
|---|---|---|
| Central Government | 41 | Education, Health, Agriculture |
| Madhya Pradesh | 12 | Education / scholarships |
| Rajasthan | 10 | Education / scholarships |

The project was motivated by a Smart India Hackathon problem statement from the Government of Rajasthan (a language-agnostic citizen-service chatbot).

## How it works

```
Pipeline 1 – offline, run when documents are added
  PDF → text (OCR if scanned) → classification / entities / summary
      → chunks → embeddings → vector index

Pipeline 2 – live, for every question
  question → hybrid search (embeddings + BM25) → top 5 chunks
           → Gemini writes an answer from those chunks only
           → answer + source documents
```

## Tech stack

| Layer | Tools |
|---|---|
| PDF text + OCR | pdfplumber, pdf2image, Poppler, Tesseract (`hin+eng`) |
| Embeddings | `paraphrase-multilingual-MiniLM-L12-v2` (indexing with sentence-transformers; deployed backend uses FastEmbed/ONNX) |
| Vector store | ChromaDB at indexing time; the backend loads an exported snapshot (`data/index/`) |
| Keyword search | rank_bm25 |
| LLM | Google Gemini API (`gemini-3.5-flash-lite`) |
| Classification | scikit-learn (TF-IDF + Logistic Regression) |
| Entity extraction | spaCy (`en_core_web_sm`) + regular expressions |
| Backend | FastAPI, Uvicorn |
| Frontend | HTML, CSS, JavaScript (no build step) |

## Results so far

These are small, manual evaluations. There is **no formal retrieval or answer-accuracy benchmark yet**.

- **Hybrid vs. semantic-only retrieval:** on one benchmark query ("scholarship for orphan students"), the correct document (AICTE Swanath Scholarship) ranked 8th with semantic search alone and 1st with hybrid search.
- **Document classifier** (scheme / policy / circular): 85% accuracy on a 13-document held-out set, trained on 63 labelled documents (38 / 22 / 3). Too small to be a robust estimate.
- **Bilingual OCR:** an English-only first pass produced unreadable Hindi; adding the Hindi language pack fixed it.

## Repository structure

```
backend/main.py        FastAPI app (GET /, GET /documents, POST /ask)
frontend/index.html    Single-file frontend
scripts/               Data pipeline scripts (see below)
data/index/            Exported embeddings + chunks used by the backend
data/vector_store/     ChromaDB store created by build_vector_store.py
requirements.txt       Dependencies for the deployed backend
requirements_full.txt  Dependencies for the full data pipeline
```

Source PDFs (`data/raw/`) and processed JSON files (`data/processed/`) are **not** committed. The PDFs are public documents from official government portals.

## Getting started (run the app)

**Requirements:** Python 3.11 and a Google Gemini API key.

```bash
git clone <this-repo-url>
cd <repo-folder>

python -m venv venv
# Windows: venv\Scripts\activate      macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file in the project root (never commit it):

```
GEMINI_API_KEY=your_key_here
```

Start the backend:

```bash
uvicorn backend.main:app --port 8000
```

The first start downloads the embedding model (about 250 MB). Then open `frontend/index.html` in a browser. For local use, `API_BASE` in `index.html` should be `http://localhost:8000`.

## Adding or rebuilding documents

Needs `pip install -r requirements_full.txt`, Tesseract (with the Hindi language data), Poppler, and `python -m spacy download en_core_web_sm`. Set the Tesseract and Poppler paths at the top of `scripts/ingest.py`.

Place PDFs in `data/raw/central/`, `data/raw/mp/` or `data/raw/rajasthan/` (the folder name becomes the jurisdiction tag), then run from the project root:

```bash
python scripts/ingest.py             # text extraction + OCR
python scripts/check_data_quality.py # flags empty/corrupt outputs
python scripts/ner_extract.py        # entities
python scripts/summarize.py          # summaries (uses the Gemini API; free-tier quota applies)
python scripts/auto_label.py         # draft labels -> review data/labels.csv by hand
python scripts/train_classifier.py   # classifier + category per document
python scripts/build_vector_store.py # chunks + embeddings -> ChromaDB
python scripts/export_index.py       # snapshot used by the backend
```

## API

`POST /ask`

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is PM-KISAN scheme?"}'
```

```json
{
  "answer": "...",
  "sources": [
    { "filename": "RevisedPM-KISANOperationalGuidelines(English).pdf", "jurisdiction": "central" }
  ]
}
```

`GET /documents` lists all indexed documents. `GET /` is a health check.

## Deployment

Designed for free-tier hosting: the backend on a Python web host and the frontend as a static site. Notes:

- Start command: `uvicorn backend.main:app --host 0.0.0.0 --port $PORT`
- Set `GEMINI_API_KEY` as an environment variable on the host (do not commit `.env`).
- Free hosts with 512 MB RAM could not run PyTorch, which is why the deployed backend uses FastEmbed (ONNX) and an exported index instead of sentence-transformers and ChromaDB.
- Free instances may sleep when idle, so the first request after a pause can take about a minute.
- In `frontend/index.html`, set `API_BASE` to the deployed backend URL (no trailing slash).

## Limitations

- Romanised Hindi (Hinglish) and typo-heavy questions retrieve poorly; clean English or Devanagari works best.
- The sources list shows the top retrieved documents, which are not always all cited in the answer.
- Classification, entity extraction and summaries are stored per document but are not yet used in live answers or the UI.
- The eligibility form builds a natural-language question for the RAG pipeline; it is not a rules engine.
- Entity extraction is reliable only on English-majority documents; Hindi-dominant documents get regex-based amounts and percentages only.
- A few source PDFs have unreadable text because of font-encoding problems.
- Answers depend on the indexed documents, which can be out of date.
- Free-tier LLM quotas limit usage. The `google-generativeai` package used here is deprecated and should be replaced by the newer Google SDK.

## Team

VIT Bhopal University, School of Computing Science and Engineering, B.Tech CSE (AI & ML).

| Member | Area |
|---|---|
| Lavish Dixit | Architecture, ingestion and OCR, retrieval, RAG, backend, deployment |
| Lakshya Paneri | Data collection and curation |
| Kunal | Named entity recognition |
| Yashi Jain | Document classification |
| Saloni Pokharna | Summarization, frontend |
| Ujjawal Kumar Sharma | Testing, documentation |

## Data and license

The scheme documents are public documents published by the respective Central and State Government departments; their copyright remains with those authorities. No license has been added to this repository yet; add a `LICENSE` file before making it public if you want others to reuse the code.
