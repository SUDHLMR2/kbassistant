"""Streamlit UI for the Employee Knowledge Assistant.

Run:  streamlit run app.py
"""

import os

import streamlit as st
from openai import APIConnectionError, AuthenticationError, RateLimitError

from src import config
from src.chain import KnowledgeAssistant
from src.ingest import build_index

st.set_page_config(page_title="Nimbus Knowledge Assistant", page_icon="📚", layout="wide")


@st.cache_resource(show_spinner="Loading models and index...")
def load_assistant() -> KnowledgeAssistant:
    return KnowledgeAssistant()


def render_sources(msg: dict) -> None:
    if msg.get("sources"):
        st.markdown("**Sources:** " + ", ".join(f"`{s}`" for s in msg["sources"]))
    if msg.get("contexts"):
        with st.expander("🔍 Retrieved context (after reranking)"):
            if msg.get("standalone") and msg["standalone"] != msg.get("question"):
                st.caption(f"Interpreted question: *{msg['standalone']}*")
            for i, c in enumerate(msg["contexts"], 1):
                st.markdown(f"**{i}. {c['source']}** — rerank score `{c['score']}`")
                st.text(c["text"][:600] + ("..." if len(c["text"]) > 600 else ""))


# ---------- Sidebar ----------
with st.sidebar:
    st.title("📚 Nimbus Knowledge Assistant")
    st.caption("Ask about HR, leave, IT, travel, benefits and conduct policies.")

    if st.button("🗑️ Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    if st.button("🔄 Rebuild document index", use_container_width=True):
        try:
            with st.spinner("Re-indexing documents..."):
                n = build_index()
            load_assistant.clear()
            st.success(f"Indexed {n} chunks.")
        except Exception as e:
            st.error(f"Indexing failed: {e}")

    st.divider()
    st.markdown("**Pipeline**")
    st.caption(
        f"FAISS (k={config.VECTOR_K}) + BM25 (k={config.BM25_K}) → RRF fusion → "
        f"Cross-encoder rerank (top {config.RERANK_TOP_N}) → {config.OPENAI_MODEL}"
    )
    st.markdown("**Try asking**")
    st.caption("• How many days of annual leave do I get?\n\n• What about carry-forward?\n\n"
               "• What is the hotel limit for international travel?\n\n• Who is the CEO's favourite band?")

# ---------- Startup checks ----------
if not os.getenv("OPENAI_API_KEY"):
    st.error("OPENAI_API_KEY is missing. Copy `.env.example` to `.env`, add your key, and restart.")
    st.stop()

try:
    assistant = load_assistant()
except FileNotFoundError as e:
    st.warning(f"{e} — or click **Rebuild document index** in the sidebar.")
    st.stop()
except Exception as e:
    st.error(f"Failed to start the assistant: {e}")
    st.stop()

# ---------- Chat ----------
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            render_sources(msg)

if question := st.chat_input("Ask a question about company policies..."):
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching documents..."):
                resp = assistant.answer(question, history)
            msg = {
                "role": "assistant", "content": resp.answer, "sources": resp.sources,
                "contexts": resp.contexts, "standalone": resp.standalone_question, "question": question,
            }
            st.markdown(resp.answer)
            render_sources(msg)
            st.session_state.messages.append(msg)
        except AuthenticationError:
            st.error("Invalid OpenAI API key. Check your `.env` file.")
        except RateLimitError:
            st.error("OpenAI rate limit or quota exceeded. Wait a moment or check your billing.")
        except APIConnectionError:
            st.error("Could not reach OpenAI. Check your internet connection.")
        except Exception as e:
            st.error(f"Something went wrong: {e}")
