"""
Assessment M18-A1 | Section D - Deliverable 2B: Corrected & Debugged Version
Fixes applied:
  1. Sentence-aware chunking with 1-sentence overlap instead of mid-sentence character slicing.
  2. Safe retrieval clamping k = min(2, index.ntotal) and filtering out FAISS -1 sentinel indices.
  3. Strict grounding prompt instructing the LLM to answer ONLY from context or say "I don't know".
  4. Input sanitization: strips whitespace, handles case-insensitive 'quit', and rejects blank input.
  5. Uses script-relative file path so refund_policy.txt loads reliably from any working directory.
"""

import os
import re
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
POLICY_FILE = os.path.join(BASE_DIR, "refund_policy.txt")


def chunk_by_sentences(text: str, max_words: int = 50, overlap_sentences: int = 1) -> list[str]:
    """Split text into sentence-aligned chunks so no chunk cuts mid-sentence."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    if not sentences:
        return []

    chunks = []
    i = 0
    while i < len(sentences):
        current = []
        word_count = 0
        j = i
        while j < len(sentences):
            s_words = len(sentences[j].split())
            if current and (word_count + s_words) > max_words:
                break
            current.append(sentences[j])
            word_count += s_words
            j += 1

        chunks.append(" ".join(current))
        if j >= len(sentences):
            break
        i = max(i + 1, j - overlap_sentences)
    return chunks


def build_grounded_prompt(query: str, retrieved_chunks: list[str]) -> str:
    """Build a structured RAG prompt with strict context-only grounding rules."""
    context_blocks = "\n\n".join(
        f"[Context {idx}]\n{chunk}" for idx, chunk in enumerate(retrieved_chunks, start=1)
    )
    return (
        "System Role: You are a customer support assistant for SwiftBite Food Delivery.\n\n"
        f"Retrieved Policy Context:\n{context_blocks}\n\n"
        f"User Question: {query}\n\n"
        "Strict Instruction: Answer the question using ONLY the retrieved policy context above. "
        "If the answer is not explicitly stated in the context, reply exactly: 'I don\'t know'."
    )


def main():
    if not os.path.exists(POLICY_FILE):
        raise FileNotFoundError(f"Policy file not found: {POLICY_FILE}")

    with open(POLICY_FILE, "r", encoding="utf-8") as f:
        policy_text = f.read().strip()

    chunks = chunk_by_sentences(policy_text, max_words=50, overlap_sentences=1)
    if not chunks:
        raise ValueError("Policy file is empty; cannot build FAISS index.")

    model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = np.asarray(model.encode(chunks), dtype="float32")

    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)

    print(f"Loaded {len(chunks)} sentence-aligned chunks into FAISS IndexFlatL2.")

    while True:
        raw_input = input("\nAsk a refund policy question (type 'quit' to exit): ")
        query = raw_input.strip()

        if query.lower() == "quit":
            print("Exiting cleanly. Goodbye!")
            break

        if not query:
            print("[Error] Empty input detected. Please enter a question or type 'quit'.")
            continue

        # Safely handle indices with fewer than k chunks and skip -1 padding
        safe_k = min(2, index.ntotal)
        q_emb = np.asarray(model.encode([query]), dtype="float32")
        distances, indices = index.search(q_emb, safe_k)
        retrieved = [
            (chunks[int(idx)], float(dist))
            for idx, dist in zip(indices[0], distances[0])
            if idx != -1
        ]

        retrieved_texts = [item[0] for item in retrieved]
        prompt = build_grounded_prompt(query, retrieved_texts)

        print("\n--- Retrieved Chunks ---")
        for rank, (chunk_text, dist) in enumerate(retrieved, start=1):
            print(f"[Chunk {rank} | L2 Dist={dist:.4f}] {chunk_text}")

        print("\n--- Assembled Grounded RAG Prompt ---")
        print(prompt)

        print("\n--- Simulated Placeholder Answer ---")
        print(
            "[Simulated Answer] Based strictly on the retrieved policy context, eligible refunds "
            "require photo proof within 2 hours of delivery and are credited instantly to Wallet "
            "or in 5 to 7 business days to bank/UPI."
        )


if __name__ == "__main__":
    main()
