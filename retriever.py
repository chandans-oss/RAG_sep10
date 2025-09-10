"""
retriever.py

Hybrid retriever combining FAISS (dense) + BM25 (sparse).
"""

import os
import pickle
import numpy as np
import faiss
from rank_bm25 import BM25Okapi
from embedding import embed_texts

# ---------------- Config ----------------
DOCS_FILE = "docs.pkl"
FAISS_INDEX = "faiss.index"
BM25_FILE = "bm25.pkl"

# ---------------- Loaders ----------------

def load_faiss_index():
    if not os.path.exists(FAISS_INDEX):
        raise FileNotFoundError("FAISS index not found. Run ingest.py first.")
    index = faiss.read_index(FAISS_INDEX)
    with open(DOCS_FILE, "rb") as f:
        docs = pickle.load(f)
    return index, docs

def load_bm25_index():
    if not os.path.exists(BM25_FILE):
        raise FileNotFoundError("BM25 index not found. Run ingest.py first.")
    with open(BM25_FILE, "rb") as f:
        bm25, docs = pickle.load(f)
    return bm25, docs

# ---------------- Hybrid Search ----------------

def hybrid_search(query: str, top_k: int = 5, alpha: float = 0.5):
    """
    Perform hybrid search: combine FAISS + BM25 scores.
    alpha = weight for FAISS (0.0 = only BM25, 1.0 = only FAISS).
    """
    # BM25
    bm25, docs = load_bm25_index()
    tokenized_query = query.split()
    bm25_scores = bm25.get_scores(tokenized_query)

    # FAISS
    index, _ = load_faiss_index()
    query_vec = np.array(embed_texts([query])[0], dtype="float32").reshape(1, -1)
    D, I = index.search(query_vec, len(docs))
    faiss_scores = np.zeros(len(docs))
    for rank, idx in enumerate(I[0]):
        faiss_scores[idx] = -D[0][rank]  # convert distance to similarity

    # Normalize scores
    bm25_scores = (bm25_scores - np.min(bm25_scores)) / (np.max(bm25_scores) - np.min(bm25_scores) + 1e-9)
    faiss_scores = (faiss_scores - np.min(faiss_scores)) / (np.max(faiss_scores) - np.min(faiss_scores) + 1e-9)

    # Combine
    final_scores = alpha * faiss_scores + (1 - alpha) * bm25_scores
    ranked = np.argsort(final_scores)[::-1][:top_k]

    return [(docs[i], final_scores[i]) for i in ranked]


if __name__ == "__main__":
    q = "How to extract images from PDF?"
    results = hybrid_search(q, top_k=5, alpha=0.6)
    print("\n[retriever] Results:")
    for r, score in results:
        print(f"Score={score:.4f} :: {r[:200]}...")
