"""
Assessment M18-A1 | Section D - Deliverable 2A: AI's Original Code (Before Debugging)
"""

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

# Read policy file from disk
with open("refund_policy.txt", "r", encoding="utf-8") as f:
    text = f.read()

# Fixed-size character chunking (Bug 1: cuts mid-sentence without overlap)
chunk_size = 200
chunks = [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]

model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = np.array(model.encode(chunks), dtype="float32")

index = faiss.IndexFlatL2(embeddings.shape[1])
index.add(embeddings)

while True:
    query = input("\nAsk a refund question (or type 'quit' to exit): ")
    # Bug 4: No whitespace stripping or case normalization before checking 'quit' or empty input
    if query == "quit":
        print("Exiting...")
        break

    q_emb = np.array(model.encode([query]), dtype="float32")
    # Bug 2: Hardcoded k=2 without checking if index.ntotal < 2 or filtering -1 indices
    distances, indices = index.search(q_emb, 2)
    retrieved = [chunks[i] for i in indices[0]]

    # Bug 3: Prompt does not explicitly instruct LLM to answer ONLY from context or say "I don't know"
    context = "\n".join(f"{idx + 1}. {c}" for idx, c in enumerate(retrieved))
    prompt = f"Use the info below to answer the question.\n\nContext:\n{context}\n\nQuestion: {query}"

    print("\n--- Retrieved Chunks ---")
    for idx, c in enumerate(retrieved, start=1):
        print(f"[{idx}] {c}")

    print("\n--- Assembled Prompt ---")
    print(prompt)

    print("\n--- Simulated Answer ---")
    print("[Simulated Answer] Based on the refund policy, please review the retrieved policy details above.")
