import csv
import os
from datetime import datetime
import chromadb
import streamlit as st
from sentence_transformers import SentenceTransformer

from ingest_pdf import (
    BASE_DIR,
    CHROMA_DIR,
    COLLECTION_NAME,
    EMBED_MODEL_NAME,
    ingest_handbook_pdf,
)
from pdf_chatbot import answer_question

CHAT_LOG_CSV = os.path.join(BASE_DIR, "chat_log.csv")
LOG_FIELDS = ["timestamp", "question", "answer", "source_pages"]

st.set_page_config(
    page_title="Sankalp Scholars Academy — Handbook Chatbot",
    page_icon="📘",
    layout="centered",
)


@st.cache_resource
def load_embedding_model() -> SentenceTransformer:
    """Load the local SentenceTransformer embedding model once across Streamlit reruns."""
    return SentenceTransformer(EMBED_MODEL_NAME)


@st.cache_resource
def load_chroma_collection():
    """Load (or ingest on first run) the persistent 'handbook_pdf' ChromaDB collection."""
    if not os.path.exists(CHROMA_DIR):
        ingest_handbook_pdf()
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    col = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    if col.count() == 0:
        ingest_handbook_pdf()
        col = client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
    return col


def append_to_chat_log(question: str, answer: str, source_pages: list[int]) -> None:
    """Append every question and answer pair to chat_log.csv."""
    file_exists = os.path.exists(CHAT_LOG_CSV)
    pages_str = ", ".join(str(p) for p in source_pages) if source_pages else "None"
    with open(CHAT_LOG_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if not file_exists:
            writer.writeheader()
        writer.writerow({
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "question": question,
            "answer": answer.replace("\n", " "),
            "source_pages": pages_str,
        })


# Load cached resources once
embedder = load_embedding_model()
collection = load_chroma_collection()

# Initialize chat history in st.session_state
if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("📘 Handbook Knowledge Base")
    st.write(f"**Collection:** `{COLLECTION_NAME}`")
    st.write(f"**Indexed Chunks:** {collection.count()}")
    st.write(f"**Embedding Model:** `{EMBED_MODEL_NAME}`")
    st.divider()
    st.subheader("Suggested Hard Questions")
    st.caption("1. If a student joins on 15 June 2026 and withdraws after 20 days, what refund percentage applies and how is it paid?")
    st.caption("2. How many private 1-on-1 mentor slots can I book per week during January 2027 revision?")
    st.caption("3. Does the academy offer bus transport or hostel rooms for outstation students?")
    st.divider()
    if st.button("Clear Chat Display", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

st.title("📘 Sankalp Scholars Academy — Handbook Chatbot")
st.caption("Ask questions grounded strictly in `class_handbook.pdf`. Every Q&A is automatically logged to `chat_log.csv`.")

# Render existing chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            pages = msg.get("source_pages", [])
            if pages:
                st.caption(f"Source page(s): {', '.join(f'Page {p}' for p in pages)}")
            else:
                st.caption("Source page(s): None (Not in the handbook)")

# Accept new user questions via st.chat_input
prompt = st.chat_input("Ask a question about fees, timings, attendance, tests, holidays, refunds, or doubt classes...")

if prompt:
    # Show and store user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Retrieve from ChromaDB + generate grounded answer
    with st.chat_message("assistant"):
        with st.spinner("Searching handbook PDF..."):
            try:
                result = answer_question(
                    prompt,
                    embedder=embedder,
                    collection=collection,
                    k=3,
                    pause_sec=0.0,
                )
                ans_text = result["answer"]
                src_pages = result["source_pages"]
            except Exception as exc:
                ans_text = f"Error: {exc}"
                src_pages = []

        st.markdown(ans_text)
        if src_pages:
            st.caption(f"Source page(s): {', '.join(f'Page {p}' for p in src_pages)}")
        else:
            st.caption("Source page(s): None (Not in the handbook)")

    # Save to session_state and append to chat_log.csv
    st.session_state.messages.append({
        "role": "assistant",
        "content": ans_text,
        "source_pages": src_pages,
    })
    append_to_chat_log(prompt, ans_text, src_pages)
