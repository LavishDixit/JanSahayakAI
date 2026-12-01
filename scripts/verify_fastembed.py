"""
JanSahayak - check that FastEmbed (ONNX) matches the original PyTorch model
---------------------------------------------------------------------------
Your stored chunk vectors were made with sentence-transformers (PyTorch).
The deployed backend embeds QUERIES with FastEmbed. This script measures, on
real queries, how close the two query vectors are and whether the top-5
retrieved chunks change.

Run after export_index.py:
    pip install fastembed
    python scripts/verify_fastembed.py

How to read the result (per query):
    cosine >= 0.98 and top-5 overlap >= 4/5 and same top-1  -> safe to deploy
Otherwise send me the printed output.
"""
import os
import json
import numpy as np
from sentence_transformers import SentenceTransformer
from fastembed import TextEmbedding

OLD_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
NEW_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

QUERIES = [
    "scholarship for orphan students",
    "What is PM-KISAN scheme?",
    "Ayushman Bharat PM-JAY benefits and eligibility",
    "देवनारायण छात्रा स्कूटी योजना के लिए पात्रता क्या है?",
    "insurance for crop",
    "meri fasal kharab ho gayi",
]

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INDEX_DIR = os.path.join(BASE_DIR, "data", "index")


def cos_all(matrix, vec):
    return matrix @ vec / (np.linalg.norm(matrix, axis=1) * np.linalg.norm(vec))


def main():
    embeddings = np.load(os.path.join(INDEX_DIR, "embeddings.npy"))
    with open(os.path.join(INDEX_DIR, "chunks.json"), "r", encoding="utf-8") as f:
        chunks = json.load(f)

    print("Loading both models (FastEmbed downloads ~200 MB the first time)...")
    old_model = SentenceTransformer(OLD_NAME)
    new_model = TextEmbedding(model_name=NEW_NAME)

    all_ok = True
    for q in QUERIES:
        v_old = old_model.encode([q])[0]
        v_new = np.array(list(new_model.embed([q]))[0])

        vec_cos = float(v_old @ v_new / (np.linalg.norm(v_old) * np.linalg.norm(v_new)))
        top_old = list(np.argsort(cos_all(embeddings, v_old))[::-1][:5])
        top_new = list(np.argsort(cos_all(embeddings, v_new))[::-1][:5])
        overlap = len(set(top_old) & set(top_new))
        same_top1 = top_old[0] == top_new[0]

        ok = vec_cos >= 0.98 and overlap >= 4 and same_top1
        all_ok = all_ok and ok
        print(f"\nQuery: {q}")
        print(f"  vector cosine : {vec_cos:.4f}")
        print(f"  top-5 overlap : {overlap}/5   same top-1: {same_top1}")
        print(f"  top-1 (old)   : {chunks[top_old[0]]['filename']}")
        print(f"  top-1 (new)   : {chunks[top_new[0]]['filename']}")
        print(f"  verdict       : {'OK' if ok else 'CHECK'}")

    print("\nOVERALL:", "SAFE TO DEPLOY" if all_ok else "SOME QUERIES DIFFER - send me this output")


if __name__ == "__main__":
    main()
