"""
chat_memory.py

Simple chat loop with short-term conversation history + long-term memory,
plus RAG retrieval for context.

Requirements:
- python 3.9+
- google-generativeai configured for ADC or API_KEY (same as embedding.py)
- retriever.hybrid_search(query, top_k, alpha) available
- sqlite3 standard lib
"""

import os
import sqlite3
import time
from typing import List, Tuple, Dict, Optional
import json

import google.generativeai as genai  # uses same config as embedding.py

# Configure genai: try ADC, fallback to env key
try:
    genai.configure()  # ADC
except Exception:
    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if api_key:
        genai.configure(api_key=api_key)
    else:
        raise RuntimeError("No Gemini credentials found. Run gcloud auth application-default login or set GOOGLE_API_KEY / GEMINI_API_KEY")

# Import your retriever function (adapt path as needed).
# It must expose hybrid_search(query, top_k=..., alpha=...) -> list of (text, score) or dicts.
from retriever import hybrid_search

# ---- Config ----
DB = "chat.db"
MAX_RECENT_MESSAGES = 6    # number of last messages to keep in short-term context
RETRIEVAL_K = 5
ALPHA = 0.6                # weight for FAISS in hybrid search
LLM_MODEL = "models/text-bison-001"  # or whichever model alias you use
AUTO_MEMORIZE = True       # whether to attempt to extract memories automatically
MEMORY_EXTRACT_PROMPT = """
Extract up to 5 concise, factual, personal, or long-term statements from the assistant response that would be useful to remember about the user.
Return JSON list of short strings. If none, return an empty list: []
Example output:
["User likes Italian food", "User works at ACME Corp"]
"""

# ---- DB helpers ----

def init_db(path: str = DB):
    conn = sqlite3.connect(path)
    cur = conn.cursor()
    cur.execute("""
    CREATE TABLE IF NOT EXISTS messages (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      role TEXT NOT NULL,  -- 'user' or 'assistant' or 'system'
      text TEXT NOT NULL,
      ts REAL NOT NULL
    )
    """)
    cur.execute("""
    CREATE TABLE IF NOT EXISTS memories (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      text TEXT NOT NULL UNIQUE,
      created_at REAL NOT NULL
    )
    """)
    conn.commit()
    return conn

# ---- Conversation helpers ----

def add_message(conn: sqlite3.Connection, role: str, text: str):
    cur = conn.cursor()
    cur.execute("INSERT INTO messages(role, text, ts) VALUES (?, ?, ?)", (role, text, time.time()))
    conn.commit()
    return cur.lastrowid

def get_recent_messages(conn: sqlite3.Connection, limit: int = MAX_RECENT_MESSAGES) -> List[Tuple[str,str,float]]:
    cur = conn.cursor()
    cur.execute("SELECT role, text, ts FROM messages ORDER BY id DESC LIMIT ?", (limit,))
    rows = cur.fetchall()
    # return in chronological order
    return list(reversed(rows))

def store_memories(conn: sqlite3.Connection, items: List[str]):
    cur = conn.cursor()
    now = time.time()
    for item in items:
        item = item.strip()
        if not item:
            continue
        try:
            cur.execute("INSERT INTO memories(text, created_at) VALUES (?, ?)", (item, now))
        except sqlite3.IntegrityError:
            # duplicate memory, ignore
            pass
    conn.commit()

def get_memories(conn: sqlite3.Connection, top_n: int = 10) -> List[str]:
    cur = conn.cursor()
    cur.execute("SELECT text FROM memories ORDER BY created_at DESC LIMIT ?", (top_n,))
    return [r[0] for r in cur.fetchall()]

# ---- RAG prompt construction ----

def build_prompt(question: str, retrieved: List[Tuple[str, float]], recent_msgs: List[Tuple[str,str,float]], memories: List[str]) -> str:
    """
    Compose a prompt for the LLM.
    Order:
      1) System instruction
      2) Memories (if any)
      3) Retrieved passages (source, score)
      4) Recent conversation (user/assistant)
      5) New question
    """
    system = ("You are a helpful assistant. Use ONLY the provided memories and retrieved passages to answer. "
              "If the answer is not in the provided context, say 'I don't know.' Be concise and include a SOURCES line at the end listing which passages or memories you used.\n\n")

    mem_section = ""
    if memories:
        mem_section = "MEMORIES (long-term facts):\n" + "\n".join(f"- {m}" for m in memories[:10]) + "\n\n"

    retr_section = ""
    if retrieved:
        retr_section = "RETRIEVED PASSAGES:\n"
        for i, (txt, score) in enumerate(retrieved):
            retr_section += f"[P{i}] score={score:.4f}\n{txt}\n\n"
    conv_section = ""
    if recent_msgs:
        conv_section = "RECENT CONVERSATION:\n"
        for role, text, ts in recent_msgs:
            conv_section += f"{role.upper()}: {text}\n"
        conv_section += "\n"

    prompt = f"{system}{mem_section}{retr_section}{conv_section}User question: {question}\n\nRespond now.\n\nAnswer format:\n- One-sentence direct answer.\n- Short explanation if needed (1-2 sentences).\n- SOURCES: comma-separated list of used passage ids (e.g. P0, P2) and/or memories.\n"
    return prompt

# ---- LLM call helpers ----

def call_llm(prompt: str, max_output_tokens: int = 512, temperature: float = 0.2) -> str:
    """
    Call Gemini via google.generativeai. Adjust API call if your SDK differs.
    """
    # Try common genai patterns. If your installed package differs, adapt here.
    try:
        resp = genai.generate(model=LLM_MODEL, prompt=prompt, max_output_tokens=max_output_tokens, temperature=temperature)
        # the SDK might return a string or an object; try extracting text
        if isinstance(resp, str):
            return resp
        if isinstance(resp, dict):
            # defensive extraction
            for k in ("text", "output", "content", "response"):
                if k in resp:
                    return str(resp[k])
            # last resort
            return json.dumps(resp)
        # else, try str()
        return str(resp)
    except Exception as e:
        # fallback to simpler API surface
        try:
            resp = genai.responses.create(model=LLM_MODEL, input=prompt, max_output_tokens=max_output_tokens, temperature=temperature)
            # try to extract
            if hasattr(resp, "output") and isinstance(resp.output, list) and len(resp.output) > 0:
                out = resp.output[0].content if hasattr(resp.output[0], "content") else str(resp.output[0])
                return out
            return str(resp)
        except Exception as e2:
            raise RuntimeError(f"LLM call failed: {e} // fallback failed: {e2}")

def extract_memories_from_reply(reply: str) -> List[str]:
    """
    Ask the LLM to extract short facts from the assistant reply that are worth remembering.
    This is optional and conservative: we only take the returned items.
    """
    prompt = f"{MEMORY_EXTRACT_PROMPT}\n\nAssistant reply:\n{reply}\n\nReturn JSON list of short facts."
    try:
        resp = genai.generate(model=LLM_MODEL, prompt=prompt, max_output_tokens=256, temperature=0.0)
        raw = resp if isinstance(resp, str) else str(resp)
    except Exception:
        try:
            resp = genai.responses.create(model=LLM_MODEL, input=prompt, max_output_tokens=256, temperature=0.0)
            raw = resp.output[0].content if hasattr(resp, "output") and resp.output else str(resp)
        except Exception:
            return []

    # Extract JSON list from raw text
    import re, json
    m = re.search(r"(\[.*\])", raw, re.S)
    if not m:
        return []
    try:
        lst = json.loads(m.group(1))
        if isinstance(lst, list):
            # sanitize items
            return [str(x).strip() for x in lst if str(x).strip()]
    except Exception:
        return []
    return []

# ---- High-level chat flow ----

def handle_user_message(user_text: str, auto_memorize: bool = AUTO_MEMORIZE) -> Dict:
    conn = init_db(DB)
    # store user message
    add_message(conn, "user", user_text)

    # get recent messages for context
    recent = get_recent_messages(conn, MAX_RECENT_MESSAGES)

    # get long-term memories
    memories = get_memories(conn, top_n=10)

    # retrieve passages relevant to the query
    retrieved = hybrid_search(user_text, top_k=RETRIEVAL_K, alpha=ALPHA)  # returns list of tuples (text, score)
    # ensure format uniform: list of (text, score)
    # if retriever returns dicts adapt accordingly
    if retrieved and isinstance(retrieved[0], dict):
        retrieved = [(r.get("text") or r.get("preview") or r.get("path") or "", r.get("score", 0.0)) for r in retrieved]

    # build prompt
    prompt = build_prompt(user_text, retrieved, recent, memories)

    # call LLM
    answer = call_llm(prompt)

    # store assistant reply
    add_message(conn, "assistant", answer)

    # optionally extract memories
    new_memories = []
    if auto_memorize:
        try:
            new_memories = extract_memories_from_reply(answer)
            if new_memories:
                store_memories(conn, new_memories)
        except Exception:
            pass

    conn.close()
    return {
        "answer": answer,
        "retrieved": retrieved,
        "memories_added": new_memories
    }

# ---- CLI testing loop ----

def repl():
    print("Starting chat. Type 'quit' to exit.")
    init_db(DB)
    while True:
        q = input("\nYou: ").strip()
        if not q:
            continue
        if q.lower() in ("quit", "exit"):
            break
        out = handle_user_message(q)
        print("\nAssistant:", out["answer"])
        if out["memories_added"]:
            print("\n[Memories added:]", out["memories_added"])

if __name__ == "__main__":
    repl()
