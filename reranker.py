"""
reranker.py

Re-ranks a set of candidate passages using Gemini LLM.
Given: query: str, passages: list[dict] (from retriever)
Output: passages annotated with 'llm_score' and sorted desc.

This implementation sends one single prompt asking for JSON mapping of indices->scores,
so it's a single API call per re-rank.
"""

import os
import json
import re
import time
from typing import List, Dict
from google import genai

API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise ValueError("Please set GEMINI_API_KEY in env")

client = genai.Client(api_key=API_KEY)
RERANK_MODEL = "models/text-bison-001"  # adjust per availability
MAX_TOKENS = 512


def _call_gemini(prompt: str, max_output_tokens: int = MAX_TOKENS, temperature: float = 0.0) -> str:
    """
    Robust wrapper for a text generation call. Try several possible client methods.
    Returns raw text.
    """
    try:
        # try new responses API pattern
        resp = client.responses.create(model=RERANK_MODEL, input=prompt, max_output_tokens=max_output_tokens, temperature=temperature)
        # extract text
        if hasattr(resp, "output") and isinstance(resp.output, list) and len(resp.output) > 0:
            # some SDKs return structured output
            out = resp.output[0].content if hasattr(resp.output[0], "content") else str(resp.output[0])
            return out
        # fallback: convert to string
        return str(resp)
    except Exception:
        try:
            # fallback pattern
            resp = client.generate(model=RERANK_MODEL, prompt=prompt, max_output_tokens=max_output_tokens, temperature=temperature)
            return str(resp)
        except Exception as e:
            raise RuntimeError(f"Gemini call failed: {e}")


def rerank_with_gemini(query: str, passages: List[Dict], top_k: int = 5, timeout: float = 30.0) -> List[Dict]:
    """
    passages: list of dicts with at least 'preview' field.
    Returns top_k passages sorted by llm_score (added as 'llm_score').
    """
    if not passages:
        return []

    # Build compact candidate block
    candidate_text = "\n\n".join([f"[{i}] {p['preview']}" for i, p in enumerate(passages)])
    prompt = f"""
You are an assistant that ranks short candidate passages for relevance to a query.

QUERY:
{query}

CANDIDATES:
{candidate_text}

TASK:
For each candidate (indexed 0..{len(passages)-1}), assign a relevance score between 0 and 1 (1 = highly relevant, 0 = irrelevant).
Return ONLY a JSON object mapping index to score. Example:
{{"0": 0.9, "1": 0.2, "2": 0.75}}
Make sure the JSON is valid and nothing else is printed.
"""

    raw = _call_gemini(prompt, max_output_tokens=512, temperature=0.0)
    # find first {...} JSON object in response
    try:
        match = re.search(r"\{.*\}", raw, re.S)
        if not match:
            # fallback: try to parse lines of "index:score"
            raise ValueError("No JSON found")
        d = json.loads(match.group(0))
    except Exception:
        # On failure, fall back to a simple heuristic: preserve original order but set llm_score = combined score average
        for i, p in enumerate(passages):
            p["llm_score"] = p.get("score", 0.0)
        return sorted(passages, key=lambda x: x["llm_score"], reverse=True)[:top_k]

    # attach llm_score
    for i, p in enumerate(passages):
        s = float(d.get(str(i), 0.0))
        p["llm_score"] = s

    return sorted(passages, key=lambda x: x["llm_score"], reverse=True)[:top_k]
