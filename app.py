"""
app.py

Streamlit UI for chat_memory.py
- Shows chat messages
- Displays retrieved passages
- Displays memories
"""

import streamlit as st
from chat_memory import handle_user_message, init_db, get_memories
import sqlite3

DB = "chat.db"

# --- Page config ---
st.set_page_config(page_title="RAG + Memory Chat", page_icon="💬", layout="wide")

st.title("💬 RAG Chat with Memory")

# Initialize DB
init_db(DB)

# Session state
if "chat" not in st.session_state:
    st.session_state.chat = []  # [(role, text)]
if "last_answer" not in st.session_state:
    st.session_state.last_answer = None
if "retrieved" not in st.session_state:
    st.session_state.retrieved = []

# Sidebar for memories
st.sidebar.header("🧠 Memories")
mems = get_memories(sqlite3.connect(DB), top_n=20)
if not mems:
    st.sidebar.info("No memories yet.")
else:
    for m in mems:
        st.sidebar.write(f"- {m}")

# Chat input
user_text = st.chat_input("Type your message...")

if user_text:
    st.session_state.chat.append(("user", user_text))

    # Call backend
    out = handle_user_message(user_text)
    answer = out["answer"]
    st.session_state.chat.append(("assistant", answer))
    st.session_state.last_answer = answer
    st.session_state.retrieved = out["retrieved"]

# Display chat
for role, msg in st.session_state.chat:
    if role == "user":
        st.chat_message("user").write(msg)
    else:
        st.chat_message("assistant").write(msg)

# Retrieved context
if st.session_state.retrieved:
    with st.expander("📚 Retrieved Context", expanded=False):
        for i, (txt, score) in enumerate(st.session_state.retrieved):
            st.markdown(f"**P{i} (score={score:.3f})**")
            st.write(txt)
            st.markdown("---")
