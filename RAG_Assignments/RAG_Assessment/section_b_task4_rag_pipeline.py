"""
Assessment M18-A1 | Section B - Task 4
RAG-Powered Food Delivery Policy Q&A Pipeline
"""

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

POLICY_TEXT = """SwiftBite Food Delivery Platform — Official Customer Policy Document

1. Delivery Windows and Service Standards
SwiftBite partners with verified local restaurants to deliver fresh meals across metropolitan zones from 7:00 AM to 11:45 PM daily. Standard orders within a 5 kilometre radius have an estimated delivery window of 30 to 45 minutes, while long-distance orders between 5 and 10 kilometres carry an estimated window of 45 to 65 minutes. During heavy monsoon rain, public festivals, or peak dinner hours between 8:00 PM and 9:30 PM, estimated delivery windows may be extended by up to 20 minutes and are clearly displayed at checkout before payment confirmation. If a confirmed order arrives more than 30 minutes past the promised delivery window without a weather advisory, customers automatically receive a Rs 75 delay credit in their SwiftBite wallet usable on the next order.

2. Order Cancellation Rules
Customers may cancel an order free of charge within 60 seconds of placing it, provided the partner restaurant has not yet started food preparation. Once the kitchen accepts the order and marks it as preparing, a cancellation fee equal to 50 percent of the food subtotal applies to compensate the restaurant for ingredients already used. After a delivery partner has picked up the order from the restaurant, cancellations are non-refundable and 100 percent of the order total is charged. If a restaurant cancels an order due to item unavailability or kitchen closure, SwiftBite issues a 100 percent instant refund plus a complimentary Rs 50 inconvenience coupon.

3. Refund Rules for Missing, Wrong, or Damaged Items
Customers who receive a missing item, wrong dish, spilled packaging, or stale food must report the problem through the Help tab within 2 hours of delivery completion and attach at least one clear photograph of the order and printed bill. For verified missing items, SwiftBite refunds 100 percent of the missing item's price along with proportional GST and packaging charges. For wrong items or severely damaged meals, customers may choose either a full refund of the affected item or a free priority redelivery if the restaurant is still open. Approved refunds are credited instantaneously to SwiftBite Wallet or within 5 to 7 business days back to the original UPI, debit card, or credit card account. Accounts exhibiting repeated fraudulent refund claims may undergo manual review before payout approval."""


def chunk_text_words(text: str, chunk_size: int = 100, overlap: int = 20) -> list[str]:
    """Split text into overlapping chunks of ~chunk_size words with overlap words."""
    words = text.split()
    stride = chunk_size - overlap
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunks.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        start += stride
    return chunks


# 1. Chunk the policy document (100 words, 20-word overlap)
chunks = chunk_text_words(POLICY_TEXT, chunk_size=100, overlap=20)

# 2. Embed chunks with sentence-transformers and build FAISS IndexFlatL2
embedder = SentenceTransformer("all-MiniLM-L6-v2")
chunk_embeddings = np.asarray(embedder.encode(chunks), dtype="float32")

index = faiss.IndexFlatL2(chunk_embeddings.shape[1])
index.add(chunk_embeddings)


def retrieve(query: str, k: int = 3) -> list[str]:
    """Return top-k most relevant chunk strings for a user query using FAISS IndexFlatL2."""
    safe_k = min(k, index.ntotal)
    q_vec = np.asarray(embedder.encode([query]), dtype="float32")
    _, indices = index.search(q_vec, safe_k)
    return [chunks[int(idx)] for idx in indices[0] if idx != -1]


def build_rag_prompt(query: str, retrieved_chunks: list[str]) -> str:
    """
    Assemble the structured RAG prompt in the required order:
      1. System role instruction
      2. Numbered retrieved context blocks
      3. User question
      4. Explicit grounding instruction ('I don't know' if not present)
    """
    numbered_blocks = "\n\n".join(
        f"[Context {i}]\n{chunk}" for i, chunk in enumerate(retrieved_chunks, start=1)
    )
    prompt = (
        "System Role: You are a helpful and accurate customer support specialist for SwiftBite Food Delivery.\n\n"
        f"Retrieved Policy Context:\n{numbered_blocks}\n\n"
        f"User Question: {query}\n\n"
        "Instruction: Answer the user question using ONLY the provided context above. "
        "Do not use outside knowledge. If the answer is not present in the provided context, "
        "reply exactly: 'I don\'t know'."
    )
    return prompt


def main():
    print("=" * 70)
    print("SECTION B - TASK 4: RAG-POWERED FOOD DELIVERY POLICY Q&A PIPELINE")
    print("=" * 70)
    print(f"Policy word count: {len(POLICY_TEXT.split())} words")
    print(f"Total chunks (100-word size, 20-word overlap): {len(chunks)}")
    print(f"FAISS IndexFlatL2 vectors stored: {index.ntotal}")

    question = "What is the refund policy for missing items?"
    top_chunks = retrieve(question, k=3)
    final_prompt = build_rag_prompt(question, top_chunks)

    print(f"\n--- Hardcoded Question ---\n{question}")
    print("\n--- Retrieved Top-3 Chunks ---")
    for i, ch in enumerate(top_chunks, start=1):
        print(f"\n[Chunk {i}]\n{ch}")

    print("\n--- Assembled Final RAG Prompt ---")
    print(final_prompt)

    simulated_answer = (
        "For verified missing items reported within 2 hours of delivery with a clear photo of the order "
        "and printed bill, SwiftBite refunds 100% of the missing item's price along with proportional GST "
        "and packaging charges, credited instantly to SwiftBite Wallet or within 5 to 7 business days to "
        "the original payment method."
    )
    print("\n--- Simulated Placeholder Answer ---")
    print(simulated_answer)


if __name__ == "__main__":
    main()
