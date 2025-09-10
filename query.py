"""
query.py

Top-level script to:
 - run hybrid retrieval (retriever.py)
 - rerank top candidates with Gemini (reranker.py)
 - build a concise RAG prompt and call Gemini to produce an answer
 - return answer + passages (with provenance)
"""

import os
import time
from google import genai
from retriever import HybridRetriever
from reranker import rerank_with_gemini
from typing import List, Dict

API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise ValueError("Please set GEMINI_API_KEY in env")

client = genai.Client(api_key=API_KEY)
LLM_MODEL = "models/text-bison-001"
MAX_TOKENS = 512


def _call_gemini_for_answer(prompt: str, max_output_tokens: int = MAX_TOKENS, temperature: float = 0.2) -> str:
    try:
        resp = client.responses.create(model=LLM_MODEL, input=prompt, max_output_tokens=max_output_tokens, temperature=temperature)
        if hasattr(resp, "output") and isinstance(resp.output, list) and len(resp.output) > 0:
            out = resp.output[0].content if hasattr(resp.output[0], "content") else str(resp.output[0])
            return out
        return str(resp)
    except Exception:
        try:
            resp = client.generate(model=LLM_MODEL, prompt=prompt, max_output_tokens=max_output_tokens, temperature=temperature)
            return str(resp)
        except Exception as e:
            raise RuntimeError(f"Gemini call failed: {e}")


def build_rag_prompt(question: str, passages: List[Dict], max_context_chars: int = 3000) -> str:
    """
    Build a concise RAG prompt using the top passages.
    Instruct the model to use ONLY the context; if answer not present, say "I don't know".
    """
    context_parts = []
    total = 0
    for p in passages:
        snippet = f"[{p.get('path','unknown')}|chunk:{p.get('chunk_id')}]\\n{p.get('preview','')}\\n\\n"
        if total + len(snippet) > max_context_chars:
            break
        context_parts.append(snippet)
        total += len(snippet)

    context = "\n".join(context_parts)
    prompt = f"""
You are a concise, factual assistant.

Use ONLY the passages provided in CONTEXT to answer the question. Do NOT hallucinate facts not present in the context.
If the answer is not present, respond: "I don't know."

CONTEXT:
{context}

QUESTION:
{question}

Answer format:
- Start with a one-sentence direct answer.
- Then, if applicable, a short explanation (2-3 sentences).
- End with a "Sources:" line listing the chunk ids and file paths you used (comma-separated).
"""
    return prompt


def rag_query(question: str, top_k: int = 12, alpha: float = 0.5, rerank_k: int = 5) -> Dict:
    """
    Full pipeline:
      1. retrieve top_k candidates (hybrid)
      2. rerank top candidates (rerank_k) using Gemini LLM
      3. build prompt with reranked passages
      4. call Gemini to produce final answer
    Returns dict with 'answer' and 'passages'
    """
    retriever = HybridRetriever()
    # 1) base retrieval
    candidates = retriever.retrieve(question, top_k=top_k, alpha=alpha, fetch_candidates=max(top_k*4, 50))
    if not candidates:
        return {"answer": "I don't know.", "passages": []}

    # 2) rerank
    reranked = rerank_with_gemini(question, candidates, top_k=rerank_k)

    # 3) build prompt
    prompt = build_rag_prompt(question, reranked)

    # 4) call genai
    answer_text = _call_gemini_for_answer(prompt)
    retriever.close()
    return {
        "answer": answer_text,
        "passages": reranked
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("question", type=str)
    parser.add_argument("--top_k", type=int, default=12)
    parser.add_argument("--alpha", type=float, default=0.5, help="BM25 weight (0..1)")
    parser.add_argument("--rerank_k", type=int, default=5)
    args = parser.parse_args()

    out = rag_query(args.question, top_k=args.top_k, alpha=args.alpha, rerank_k=args.rerank_k)
    print("=== ANSWER ===\\n")
    print(out["answer"])
    print("\\n=== PASSAGES ===\\n")
    for p in out["passages"]:
        print(f"[{p['chunk_id']}] score={p.get('llm_score', p.get('score',0.0)):.4f} path={p['path']}")
        print(p['preview'][:400])
        print("----\\n")
