# Module 17–18 Assessment (M18-A1) — Section A: Concept Application

---

## Section A — Scenario 1 (S1): Clear vs. Unclear Prompts in a Food Delivery Support Chatbot

**What distinguishes a clear prompt from an unclear one:**
An unclear prompt states a broad goal (e.g., *"Help customers with refund issues"*) while leaving policy rules, required verification steps, tone, and output structure implicit. Because LLMs generate probabilistically, ambiguity forces the model to guess how strict to be, causing inconsistent decisions. A clear prompt eliminates ambiguity by explicitly defining the agent's role, step-by-step decision criteria, required preconditions (such as verifying order status), edge-case handling, and a fixed output format.

**Two specific prompt changes and justifications:**
1. **Add explicit, ordered decision rules (policy guardrails):** Specify exact conditions such as *"Check order_status first. Approve a refund only if status is 'Delivered' and a missing/wrong item is reported within 2 hours, OR if status is 'Cancelled by Restaurant'. If order_status is 'In Transit', decline the refund and provide live ETA instead. If order_status is missing, ask for the order ID."*
   - *Why it matters:* Explicit conditional logic removes guesswork, ensuring two identical refund requests produce the same policy-compliant outcome every time.
2. **Enforce a structured output schema (e.g., JSON or labeled fields):** Require fields like `Decision (Approve / Deny / Need Info)`, `Verification Check`, and `Customer Reply (max 80 words)`.
   - *Why it matters:* Separating internal verification from the customer-facing reply forces the model to verify order status before deciding and allows downstream backend systems to validate or log decisions reliably.

---

## Section A — Scenario 2 (S2): Zero-Shot vs. Few-Shot Prompting for Complaint Classification

**Comparison of Zero-Shot vs. Few-Shot Prompting:**
- **Zero-Shot Prompting:** Provides only the task instruction and the four category names (`Late Delivery`, `Wrong Item`, `Missing Item`, `Poor Quality`) with no labelled examples. It uses minimal tokens and is fast to iterate, but struggles with nuanced or overlapping complaints (for instance, *"cold pizza delivered after 90 minutes"* could be labelled `Late Delivery` or `Poor Quality`).
- **Few-Shot Prompting:** Includes a curated handful of labelled `Input -> Output` pairs inside the prompt before the new complaint. It teaches the LLM the platform's exact boundary rules, phrasing style, and tie-breaking conventions, significantly improving consistency and accuracy.

**Recommended Approach:**
Given 200 labelled examples and a limited context window, **few-shot prompting (with 4 to 8 carefully selected examples)** is the best choice. We do not need all 200 examples in the prompt; selecting 1–2 representative (and borderline) examples per category captures the platform's classification boundaries while staying well within the token limit.

**Factors determining how many examples to include:**
1. **Context window budget and cost/latency:** More examples consume input tokens, increase latency, and reduce space left for the user message and output.
2. **Number of classes and class balance:** At least one example per class (minimum 4 here) is needed so the model is not biased toward over-represented labels.
3. **Boundary ambiguity & edge cases:** If categories frequently overlap (e.g., `Wrong Item` vs. `Missing Item`), adding 1–2 borderline examples per tricky pair helps more than adding redundant easy examples.
4. **Diminishing returns:** Beyond ~4–12 diverse examples, accuracy usually plateaus while token overhead keeps rising.

---

## Section A — Scenario 3 (S3): Chain-of-Thought (CoT) Prompting for Delivery Route Planning

**How Chain-of-Thought (CoT) improves output quality:**
Multi-stop routing combines arithmetic (adding travel times and traffic delays), constraint satisfaction (priority orders first), and trade-off comparisons. Direct prompting pushes the LLM to output a final sequence in one pass, which frequently leads to skipped constraints or arithmetic errors. CoT prompting instructs the model to break the problem down sequentially—listing priorities, computing effective travel durations with traffic delays, comparing candidate orders, and then selecting the optimal sequence. Writing intermediate reasoning tokens acts as a working scratchpad, dramatically improving accuracy and giving operations staff a transparent, auditable explanation.

**Restructured CoT Prompt Example:**
```text
You are a delivery operations route planner. Determine the optimal stop sequence for the 5 orders below.

Orders: [List of 5 addresses, traffic delays in minutes, and priority levels (High/Medium/Low)]

Think step by step before giving your final route:
Step 1: Group the 5 orders by priority level (High priorities must be served first unless a severe traffic bottleneck makes an adjacent stop strictly faster).
Step 2: Calculate the estimated travel time + traffic delay between consecutive candidate stops.
Step 3: Compare the top two feasible sequences and compute total delivery time for each.
Step 4: State the Final Recommended Sequence clearly as a numbered list with total estimated time.
```

**One Limitation of CoT Prompting:**
CoT increases output token usage, latency, and API cost—and importantly, an LLM can still produce **plausible-looking but mathematically flawed reasoning** (or hallucinated travel times) because it is not a deterministic optimization solver like a graph shortest-path or TSP algorithm.

---

## Section A — Scenario 4 (S4): RAG vs. Fine-Tuning for a Quarterly-Updated Policy Handbook

**Justification for choosing RAG over Fine-Tuning:**
1. **Effortless handling of frequent (quarterly) updates:** With RAG, updating the 150-page handbook every quarter only requires re-chunking and re-indexing the changed sections in the vector database—taking minutes at near-zero cost. Fine-tuning would require regenerating training datasets, retraining weights every quarter, and risking stale "ghost facts" remaining memorized from older quarters.
2. **Groundedness, citations, and lower hallucination risk:** Payout rules, SLA terms, and dispute policies demand exact numbers and verifiable sources. RAG retrieves verbatim handbook passages at query time, enabling exact section/page citations and explicit refusals (*"Not in the handbook"*) when a rule is absent. Fine-tuned models compress knowledge into weights and frequently blend or hallucinate numbers.
3. **Lower infrastructure and maintenance cost:** RAG works out of the box with existing foundation models without GPU fine-tuning runs or versioned model hosting.

**One Scenario Where Fine-Tuning Would Be Better:**
Fine-tuning is the better choice when you need to teach a model a **consistent domain-specific style, specialized output format, or compact task behavior** that does not depend on rapidly changing facts—for example, training a small open-source model to translate informal Hinglish delivery-partner chats into strict internal ticketing JSON schemas with low latency and minimal prompt tokens.

---

## Section A — Scenario 5 (S5): Chunk Size and Chunk Overlap in PDF Menu Search

**Role of Chunk Size and Chunk Overlap:**
- **Chunk Size** controls how much text (in words, characters, or tokens) is stored in each searchable unit. Too small, and related facts (like a dish name and its price) get separated; too large, and each chunk mixes many unrelated dishes, diluting the embedding vector and hurting search precision.
- **Chunk Overlap** repeats a trailing window of text from the end of one chunk at the start of the next chunk. Overlap acts as a safety bridge so facts or sentences straddling a chunk boundary remain intact in at least one chunk.

**Recommended Adjustments to Fix the Retrieval Issues:**
1. **Increase chunk size moderately and split on structural/sentence boundaries:** Use paragraph- or menu-item-aware splitting (recursive character/sentence splitting) with a larger target chunk size (e.g., ~150–250 words or grouping each dish title + description + price together) so chunks never break mid-sentence.
2. **Increase chunk overlap (e.g., 15%–25% of chunk size, such as 30–50 words):** Ensuring consecutive chunks share overlapping lines guarantees that a dish name and a price written in the following paragraph appear together inside the same chunk.

**One Trade-Off Introduced:**
Increasing chunk size and overlap creates **more total stored vectors/tokens and higher redundancy**: vector index storage grows, retrieval returns longer (sometimes duplicated) context blocks into the LLM prompt, which increases prompt token cost and latency, and overly large chunks can slightly reduce fine-grained retrieval precision when multiple dishes share one chunk.

---

## Section A — Scenario 6 (S6): FAISS vs. ChromaDB and Managing Outdated Records

**Comparison of FAISS and ChromaDB:**
- **FAISS (Facebook AI Similarity Search):** A lightweight, ultra-fast C++/Python similarity search library optimized for raw vector math (L2, inner product, IVF/HNSW). It does not include native document storage, rich metadata filtering, or full database CRUD management out of the box—you must maintain ID-to-document mappings and persistence separately.
- **ChromaDB:** A developer-friendly embedded/client-server vector database built on top of vector indexing plus SQLite/persistence. It natively stores raw documents, embeddings, and structured metadata together, supporting metadata filtering (`where={...}`), `upsert()`, and direct `delete()` by ID or metadata filter.

**When Each Is the Better Fit:**
- **FAISS is better** for high-throughput, low-latency search over static or batch-rebuilt large embedding matrices (e.g., millions of product embeddings where an existing database already stores metadata).
- **ChromaDB is better** for rapidly evolving RAG applications that need persistent storage, per-document metadata filtering (e.g., `status="open"`, `city="Ahmedabad"`), and simple record additions/deletions without writing custom glue code.

**Does Switching to ChromaDB Alone Solve the Outdated-Record Problem?**
**No.** Merely migrating from FAISS to ChromaDB will not remove outdated resolved complaints automatically. ChromaDB makes deletions and metadata filtering (`where={"status": "open"}`) much easier to implement than raw FAISS, but stale vectors will still be retrieved unless the application actively updates or deletes them.

**Additional Step Required Regardless of Vector Store:**
You must implement a **data synchronization / lifecycle management pipeline** tied to the complaint database: whenever a complaint's status changes to `resolved` (via an event hook, webhook, or scheduled sync job), either **delete its vector ID** from the index (or rebuild/mark-delete in FAISS) or **update its status metadata** and enforce a retrieval filter (`status != "resolved"`) on every query.
