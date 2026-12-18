"""
Assessment M18-A1 | Section C - Mini Capstone Project
Food Delivery Help Desk Chatbot (RAG-Powered Console App)
"""

import os
from datetime import datetime
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_FILE = os.path.join(BASE_DIR, "session_log.txt")

POLICY_DOCUMENT = """SwiftBite Food Delivery Platform — Comprehensive Help Desk Policy Manual

Section 1: Delivery Windows, Tracking, and Delay Credits
SwiftBite delivers meals across Ahmedabad, Surat, Vadodara, and Gandhinagar between 7:00 AM and 11:45 PM every day of the week. Standard deliveries located within 5 kilometres of the partner restaurant carry an estimated arrival window of 30 to 45 minutes from order confirmation. Extended-zone orders between 5 kilometres and 10 kilometres carry an estimated delivery window of 45 to 65 minutes. Live GPS tracking becomes active as soon as a delivery partner accepts the pickup assignment. During heavy monsoon rainfall, public holidays, or peak dinner rush between 8:00 PM and 9:30 PM, estimated arrival times may extend by up to 20 minutes and are shown upfront on the checkout screen before payment. If an order arrives more than 30 minutes later than the confirmed delivery window without an active weather alert, SwiftBite automatically credits a Rs 75 delay voucher to the customer's wallet valid for 30 days. Customers opting for contactless doorstep delivery must specify clear drop-off instructions; once the delivery partner uploads a timestamped drop-off photo at the correct address, responsibility for the parcel transfers to the recipient.

Section 2: Order Cancellation and Modification Rules
Customers may cancel any order completely free of charge within 60 seconds of placing it, provided the restaurant has not yet begun preparing the food. After 60 seconds, once the kitchen confirms preparation has started, cancelling the order incurs a cancellation charge of 50 percent of the food subtotal to compensate the merchant for wasted ingredients. Once a delivery partner has collected the sealed parcel from the restaurant counter, cancellations are strictly non-refundable and 100 percent of the order total is retained. Delivery address edits are allowed only within 3 minutes of checkout and only if the new address lies within 1 kilometre of the original pin; larger address changes require cancelling and placing a new order. If a restaurant cancels an order due to sudden stockout or kitchen outage, SwiftBite processes an immediate 100 percent refund and adds a complimentary Rs 50 apology coupon to the customer's account.

Section 3: Refund Eligibility, Verification, and Timelines
Refunds are eligible for verified missing items, wrong dishes delivered, leaking or severely damaged packaging, foreign objects, or visibly spoiled food. Customers must submit a support ticket through the in-app Help section within 2 hours of delivery completion and attach at least one clear photograph showing the delivered items alongside the printed restaurant bill. For verified missing items, SwiftBite refunds 100 percent of the missing item's menu price plus proportional GST and packaging fees. For wrong or spoiled items, customers may choose between a full refund of the affected item or a complimentary priority redelivery if the restaurant remains open. Taste preferences such as spice level or portion expectations do not qualify for monetary refunds unless the dish contradicts the menu description. Approved refunds reflect instantly in SwiftBite Wallet or take 5 to 7 business days to appear in the original UPI, net-banking, debit card, or credit card statement. Repeated high-frequency refund claims from the same account trigger manual fraud verification before disbursement.

Section 4: Item Substitutions, Packaging, and Customer Support Channels
If a restaurant runs out of an ordered item after order acceptance, our support desk contacts the customer by phone to offer either a same-value substitution or an immediate removal and refund of that item. All partner restaurants are required to use tamper-evident seals on delivery bags; if a seal arrives broken, customers should refuse acceptance or photograph the bag immediately for priority review. Support agents are available 24/7 through in-app live chat, email at support@swiftbite.in, and our toll-free helpline 1800-202-4455."""

COMPLAINT_CATEGORIES = ("Late Delivery", "Wrong Item", "Missing Item", "Poor Quality")

EXAMPLE_BANK = [
    {
        "input": "My order arrived 55 minutes late and missed the promised delivery window.",
        "output": "Late Delivery",
    },
    {
        "input": "I ordered paneer butter masala and naan, but received chicken curry instead.",
        "output": "Wrong Item",
    },
    {
        "input": "The chocolate brownie and mango lassi I paid for were missing from the sealed bag.",
        "output": "Missing Item",
    },
    {
        "input": "The pizza arrived completely cold, soggy, and smelled stale upon opening.",
        "output": "Poor Quality",
    },
    {
        "input": "Driver got stuck for over an hour and delivered my lunch well past 2 PM.",
        "output": "Late Delivery",
    },
    {
        "input": "The restaurant swapped my veg noodles with fried rice without calling me.",
        "output": "Wrong Item",
    },
]


def chunk_policy(text: str, chunk_size: int = 100, overlap: int = 20) -> list[str]:
    """Split policy document into overlapping word chunks."""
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


def build_rag_prompt(question: str, retrieved_chunks: list[str]) -> str:
    """Build structured RAG prompt with system role, numbered context, question, and grounding rule."""
    context_str = "\n\n".join(
        f"[Context {idx}]\n{chunk}" for idx, chunk in enumerate(retrieved_chunks, start=1)
    )
    return (
        "System Role: You are a polite, accurate food delivery help desk agent for SwiftBite.\n\n"
        f"Retrieved Policy Context:\n{context_str}\n\n"
        f"User Question: {question}\n\n"
        "Instruction: Answer ONLY using the policy context provided above. "
        "Keep the response concise (under 80 words). If the answer is not in the context, "
        "respond with 'I don\'t know'."
    )


def build_few_shot_classification_prompt(complaint_text: str) -> str:
    """Build a few-shot classification prompt using EXAMPLE_BANK."""
    lines = [
        "Classify the food delivery complaint into exactly one category:",
        f"Categories: {', '.join(COMPLAINT_CATEGORIES)}",
        "",
    ]
    for ex in EXAMPLE_BANK:
        lines.append(f"Input: {ex['input']}")
        lines.append(f"Output: {ex['output']}")
        lines.append("")
    lines.append(f"Input: {complaint_text}")
    lines.append("Output:")
    return "\n".join(lines)


def log_interaction(mode: str, query_text: str, output_text: str, log_path: str = LOG_FILE) -> None:
    """Append timestamp, mode (RAG / Classify), query text, and output to plain-text session log."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    clean_query = query_text.replace("\n", " ").strip()
    clean_output = output_text.replace("\n", " | ").strip()
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(f"[{timestamp}] MODE={mode} | QUERY={clean_query} | OUTPUT={clean_output}\n")


class HelpDeskApp:
    def __init__(self):
        print("Initializing SwiftBite Help Desk Chatbot...")
        print(f"Loading policy manual ({len(POLICY_DOCUMENT.split())} words)...")
        self.chunks = chunk_policy(POLICY_DOCUMENT, chunk_size=100, overlap=20)
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")

        # Build FAISS index for RAG policy chunks
        chunk_embs = np.asarray(self.embedder.encode(self.chunks), dtype="float32")
        self.policy_index = faiss.IndexFlatL2(chunk_embs.shape[1])
        self.policy_index.add(chunk_embs)

        # Build FAISS index over EXAMPLE_BANK for closest-example complaint classification
        bank_texts = [ex["input"] for ex in EXAMPLE_BANK]
        bank_embs = np.asarray(self.embedder.encode(bank_texts), dtype="float32")
        self.example_index = faiss.IndexFlatL2(bank_embs.shape[1])
        self.example_index.add(bank_embs)

        self.rag_count = 0
        self.classify_count = 0
        print(f"Ready! Indexed {self.policy_index.ntotal} policy chunks and {len(EXAMPLE_BANK)} complaint examples.\n")

    def retrieve_policy_chunks(self, question: str, k: int = 3) -> list[str]:
        safe_k = min(k, self.policy_index.ntotal)
        q_vec = np.asarray(self.embedder.encode([question]), dtype="float32")
        _, indices = self.policy_index.search(q_vec, safe_k)
        return [self.chunks[int(i)] for i in indices[0] if i != -1]

    def handle_rag_question(self) -> None:
        question = input("\nEnter your policy question: ").strip()
        if not question:
            print("[Error] Question cannot be empty. Please type a valid policy question.")
            return

        top_chunks = self.retrieve_policy_chunks(question, k=3)
        rag_prompt = build_rag_prompt(question, top_chunks)

        print("\n--- Retrieved Top-3 Policy Chunks ---")
        for idx, ch in enumerate(top_chunks, start=1):
            print(f"[Chunk {idx}] {ch}\n")

        print("--- Complete Assembled RAG Prompt ---")
        print(rag_prompt)

        self.rag_count += 1
        log_output = f"Retrieved {len(top_chunks)} chunks; Top chunk preview: {top_chunks[0][:100]}..."
        log_interaction("RAG", question, log_output)
        print(f"\n[Logged to {os.path.basename(LOG_FILE)}]")

    def handle_complaint_classification(self) -> None:
        complaint = input("\nEnter the customer complaint text: ").strip()
        if not complaint:
            print("[Error] Complaint text cannot be blank. Please enter a customer complaint.")
            return

        few_shot_prompt = build_few_shot_classification_prompt(complaint)

        # Find closest matching example in EXAMPLE_BANK via semantic similarity
        c_vec = np.asarray(self.embedder.encode([complaint]), dtype="float32")
        distances, indices = self.example_index.search(c_vec, 1)
        best_idx = int(indices[0][0])
        best_dist = float(distances[0][0])
        closest_example = EXAMPLE_BANK[best_idx]
        predicted_category = closest_example["output"]

        print("\n--- Few-Shot Classification Prompt ---")
        print(few_shot_prompt)
        print("\n--- Classification Result ---")
        print(f"Predicted Category:      {predicted_category}")
        print(f"Closest Bank Example:    \"{closest_example['input']}\" -> {closest_example['output']} (L2 dist={best_dist:.4f})")

        self.classify_count += 1
        log_output = f"Predicted={predicted_category} | ClosestExample={closest_example['input'][:70]}"
        log_interaction("Classify", complaint, log_output)
        print(f"\n[Logged to {os.path.basename(LOG_FILE)}]")

    def run(self) -> None:
        print("=" * 70)
        print("SECTION C - SWIFTBITE FOOD DELIVERY HELP DESK CHATBOT")
        print("=" * 70)

        while True:
            print("\nMenu Options:")
            print("  1. Ask a policy question via RAG")
            print("  2. Classify a complaint using few-shot prompting")
            print("  3. Exit")

            choice = input("Select an option (1, 2, or 3): ").strip()
            if choice == "1":
                self.handle_rag_question()
            elif choice == "2":
                self.handle_complaint_classification()
            elif choice == "3":
                print("\n" + "=" * 50)
                print("SESSION SUMMARY")
                print("=" * 50)
                print(f"Total Policy Questions Asked (RAG):   {self.rag_count}")
                print(f"Total Complaints Classified:          {self.classify_count}")
                print(f"Session Log Saved To:                 {LOG_FILE}")
                print("Goodbye!")
                break
            else:
                print("[Error] Invalid option. Please enter 1, 2, or 3.")


if __name__ == "__main__":
    app = HelpDeskApp()
    app.run()
