"""
JanSahayak - one-time index export
-----------------------------------
Reads your existing ChromaDB store and writes a compact snapshot:
    data/index/embeddings.npy   (chunk vectors)
    data/index/chunks.json      (chunk text + filename + jurisdiction)
The deployed backend loads this snapshot instead of ChromaDB.
Search was already brute-force numpy + BM25, so results do not change.

Run from the project root (your normal venv, chromadb installed):
    python scripts/export_index.py
"""
import os
import json
import numpy as np
import chromadb

COLLECTION_NAME = "jansahayak_documents"
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VECTOR_STORE_DIR = os.path.join(BASE_DIR, "data", "vector_store")
OUT_DIR = os.path.join(BASE_DIR, "data", "index")


def main():
    client = chromadb.PersistentClient(path=VECTOR_STORE_DIR)
    collection = client.get_collection(COLLECTION_NAME)
    data = collection.get(include=["documents", "embeddings", "metadatas"])

    embeddings = np.array(data["embeddings"], dtype=np.float32)
    chunks = [
        {"text": doc, "filename": meta["filename"], "jurisdiction": meta["jurisdiction"]}
        for doc, meta in zip(data["documents"], data["metadatas"])
    ]
    assert embeddings.shape[0] == len(chunks), "vectors and chunks do not match"

    os.makedirs(OUT_DIR, exist_ok=True)
    np.save(os.path.join(OUT_DIR, "embeddings.npy"), embeddings)
    with open(os.path.join(OUT_DIR, "chunks.json"), "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False)

    emb_mb = os.path.getsize(os.path.join(OUT_DIR, "embeddings.npy")) / 1e6
    txt_mb = os.path.getsize(os.path.join(OUT_DIR, "chunks.json")) / 1e6
    print(f"Saved {len(chunks)} chunks, vectors shape {embeddings.shape}")
    print(f"embeddings.npy = {emb_mb:.1f} MB, chunks.json = {txt_mb:.1f} MB -> {OUT_DIR}")


if __name__ == "__main__":
    main()
