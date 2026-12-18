"""
Assessment M18-A1 | Section B - Task 3
Semantic Search Over Restaurant FAQs using sentence-transformers + FAISS IndexFlatL2
"""

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

FAQS = [
    "Delivery Time: Standard food orders arrive within 30 to 45 minutes depending on distance and restaurant preparation time.",
    "Order Cancellation: Customers can cancel an order free of charge within 60 seconds of placing it before the kitchen begins cooking.",
    "Refund Policy: Full or partial refunds are issued to the original payment method within 5 to 7 business days for verified missing, wrong, or spoiled items.",
    "Item Substitution: If a restaurant runs out of an ordered dish, support will call you to approve a replacement of equal value or remove the item from your bill.",
    "Contact Support: Reach our 24/7 help desk via in-app live chat, email at support@swiftbite.in, or call our toll-free helpline 1800-202-4455.",
    "Promo Codes & Discounts: Only one coupon code can be applied per checkout, and minimum cart value rules apply before taxes and delivery charges.",
    "Late Delivery Compensation: If your meal arrives more than 30 minutes past the promised delivery window, an automatic Rs 75 voucher is credited to your wallet.",
]

print("=" * 70)
print("SECTION B - TASK 3: SEMANTIC SEARCH OVER RESTAURANT FAQs")
print("=" * 70)

# 1. Generate embeddings using SentenceTransformer('all-MiniLM-L6-v2')
model = SentenceTransformer("all-MiniLM-L6-v2")
faq_embeddings = np.asarray(model.encode(FAQS), dtype="float32")

# 2. Build FAISS IndexFlatL2 index and confirm size matches number of FAQs
dimension = faq_embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(faq_embeddings)

assert index.ntotal == len(FAQS), f"Index size {index.ntotal} != FAQ count {len(FAQS)}"
print(f"Loaded {len(FAQS)} FAQs | Embedding shape: {faq_embeddings.shape} | FAISS IndexFlatL2 size: {index.ntotal}")


def search_faq(query: str, k: int = 2) -> list[tuple[str, float]]:
    """Encode query, search FAISS IndexFlatL2, and return top-k (faq_text, l2_distance) pairs."""
    safe_k = min(k, index.ntotal)
    query_vec = np.asarray(model.encode([query]), dtype="float32")
    distances, indices = index.search(query_vec, safe_k)

    results = []
    for dist, idx in zip(distances[0], indices[0]):
        if idx != -1:
            results.append((FAQS[int(idx)], float(dist)))
    return results


def main():
    # Queries intentionally phrased with different words than the stored FAQ labels
    test_queries = [
        "How do I get my money back if my meal was spoiled?",
        "What happens if the cafe runs out of the dish I chose and needs to swap it?",
        "How can I talk to a human agent about an issue?",
    ]

    for q_idx, query in enumerate(test_queries, start=1):
        print(f"\n--- Query {q_idx}: '{query}' ---")
        matches = search_faq(query, k=2)
        for rank, (faq_text, dist) in enumerate(matches, start=1):
            print(f"  Rank {rank} (L2 Distance = {dist:.4f}): {faq_text}")


if __name__ == "__main__":
    main()
