"""
embedding.py

Embeddings helper for RAG pipeline using Google Gemini.
Supports both ADC (gcloud auth application-default login) and API key.
"""

import time
import numpy as np
from typing import List
import google.generativeai as genai

# ---------------- Config ----------------
GEMINI_MODEL = "models/embedding-001"

# Configure client
try:
    genai.configure()  # Uses ADC if available
except Exception:
    # fallback: requires GOOGLE_API_KEY in env
    import os
    api_key = os.getenv("GOOGLE_API_KEY")
    if api_key:
        genai.configure(api_key=api_key)
    else:
        raise RuntimeError("No credentials found. Run `gcloud auth application-default login` or set GOOGLE_API_KEY.")

# ---------------- Embedding ----------------

def embed_texts(texts: List[str], retries: int = 3, backoff: float = 2.0) -> List[np.ndarray]:
    """
    Embed multiple texts using Gemini embedding-001.
    Returns a list of float32 numpy arrays suitable for FAISS.
    """
    if not texts:
        return []

    for attempt in range(retries):
        try:
            embeddings = []
            for t in texts:
                response = genai.embed_content(
                    model=GEMINI_MODEL,
                    content=t,
                )
                vec = response["embedding"]["values"]
                embeddings.append(np.array(vec, dtype="float32"))
            return embeddings

        except Exception as e:
            print(f"[embed_texts] Error: {e} (attempt {attempt+1}/{retries})")
            time.sleep(backoff * (attempt + 1))

    raise RuntimeError("Failed to fetch embeddings from Gemini after retries.")


def get_embedding_dim() -> int:
    """Return the dimension of embedding-001 vectors."""
    vec = embed_texts(["dimension probe"])[0]
    return len(vec)
