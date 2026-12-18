import csv
import os
import time
import numpy as np
import chromadb
from google import genai
from google.genai import types
from sentence_transformers import SentenceTransformer

from ingest_pdf import (
    BASE_DIR,
    CHROMA_DIR,
    COLLECTION_NAME,
    EMBED_MODEL_NAME,
    ingest_handbook_pdf,
)

QUESTIONS_CSV = os.path.join(BASE_DIR, "chatbot_questions.csv")
OUTPUTS_CSV = os.path.join(BASE_DIR, "chatbot_outputs.csv")
MODEL_NAME = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
REFUSAL_TEXT = "Not in the handbook."

_EMBEDDER = None
_COLLECTION = None
_GENAI_CLIENT = None


def get_embedder() -> SentenceTransformer:
    global _EMBEDDER
    if _EMBEDDER is None:
        _EMBEDDER = SentenceTransformer(EMBED_MODEL_NAME)
    return _EMBEDDER


def get_collection():
    global _COLLECTION
    if _COLLECTION is None:
        if not os.path.exists(CHROMA_DIR):
            ingest_handbook_pdf()
        client = chromadb.PersistentClient(path=CHROMA_DIR)
        _COLLECTION = client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        if _COLLECTION.count() == 0:
            ingest_handbook_pdf()
            _COLLECTION = client.get_or_create_collection(
                name=COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"},
            )
    return _COLLECTION


def get_genai_client():
    global _GENAI_CLIENT
    if _GENAI_CLIENT is None:
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "GEMINI_API_KEY environment variable is not set. "
                "Set it with: set GEMINI_API_KEY=your_key (Windows) or export GEMINI_API_KEY=your_key (Linux/Mac)."
            )
        _GENAI_CLIENT = genai.Client(api_key=api_key)
    return _GENAI_CLIENT


def answer_question(
    question: str,
    embedder: SentenceTransformer | None = None,
    collection=None,
    k: int = 3,
    pause_sec: float = 1.5,
) -> dict:
    """
    Retrieve the top 3 chunks from ChromaDB collection 'handbook_pdf', build a strict
    context-only prompt (replying exactly 'Not in the handbook.' if unsupported),
    call Gemini free tier at temperature=0, and return answer + source page numbers.
    """
    emb = embedder if embedder is not None else get_embedder()
    col = collection if collection is not None else get_collection()
    client = get_genai_client()

    q_vec = np.asarray(emb.encode([question], normalize_embeddings=True), dtype="float32").tolist()
    n_res = min(k, max(1, col.count()))
    res = col.query(query_embeddings=q_vec, n_results=n_res)

    docs = res["documents"][0] if res["documents"] else []
    metas = res["metadatas"][0] if res["metadatas"] else []
    dists = res["distances"][0] if res["distances"] else []

    context_blocks = []
    source_pages = []
    retrieved_chunks = []

    for idx, (doc, meta, dist) in enumerate(zip(docs, metas, dists), start=1):
        page_num = int(meta.get("page", 0))
        if page_num and page_num not in source_pages:
            source_pages.append(page_num)
        context_blocks.append(f"[Chunk {idx} | Page {page_num}]\n{doc}")
        retrieved_chunks.append({
            "page": page_num,
            "distance": round(float(dist), 4),
            "text": doc,
        })

    source_pages.sort()
    context_str = "\n\n".join(context_blocks)

    prompt = f"""You are a strict handbook assistant for Sankalp Scholars Academy.
Answer the user's question using ONLY the retrieved handbook excerpts below.

STRICT RULES:
1. If the exact answer is clearly stated in the excerpts, give a concise, accurate answer in 1-2 sentences.
2. If the excerpts do NOT contain the answer, you MUST reply with this EXACT text and nothing else:
Not in the handbook.
3. Do NOT guess, assume, or use outside knowledge.

Retrieved Handbook Excerpts:
{context_str}

Question: {question}
Answer:"""

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0),
    )
    if pause_sec > 0:
        time.sleep(pause_sec)

    answer_text = (response.text or REFUSAL_TEXT).strip()
    is_refusal = (answer_text.strip().lower().rstrip(".") == "not in the handbook")

    return {
        "question": question,
        "answer": answer_text,
        "source_pages": [] if is_refusal else source_pages,
        "retrieved_pages": source_pages,
        "is_refusal": is_refusal,
        "chunks": retrieved_chunks,
    }


def evaluate_chatbot() -> None:
    """
    Task 4: Run all 10 questions from chatbot_questions.csv through answer_question(),
    save question, answer, source_pages, and correct flag to chatbot_outputs.csv,
    and print scores for both answerable (7) and unanswerable (3) groups.
    """
    with open(QUESTIONS_CSV, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    answerable_total = 0
    answerable_correct = 0
    unanswerable_total = 0
    unanswerable_correct = 0

    output_rows = []
    print("=== Evaluating 10 Chatbot Questions ===")

    for idx, row in enumerate(rows, start=1):
        q = row["question"].strip()
        exp_kw = row["expected_keyword"].strip()
        in_handbook = str(row["in_handbook"]).strip().lower() == "true"

        res = answer_question(q, pause_sec=2.0)
        ans = res["answer"]
        pages_str = ", ".join(str(p) for p in res["source_pages"]) if res["source_pages"] else "None"

        if in_handbook:
            answerable_total += 1
            is_correct = exp_kw.lower() in ans.lower() and not res["is_refusal"]
            if is_correct:
                answerable_correct += 1
        else:
            unanswerable_total += 1
            # Count a refusal as correct for unanswerable questions
            is_correct = res["is_refusal"] or ("not in the handbook" in ans.lower())
            if is_correct:
                unanswerable_correct += 1

        output_rows.append({
            "question_id": row["question_id"],
            "in_handbook": in_handbook,
            "expected_keyword": exp_kw if in_handbook else REFUSAL_TEXT,
            "question": q,
            "answer": ans.replace("\n", " "),
            "source_pages": pages_str,
            "correct": is_correct,
        })

        grp = "ANSWERABLE  " if in_handbook else "UNANSWERABLE"
        print(f"[{idx:02d}/10] ({grp}) ok={str(is_correct):5s} | pages=[{pages_str}] | A: {ans[:90]}")

    with open(OUTPUTS_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["question_id", "in_handbook", "expected_keyword", "question", "answer", "source_pages", "correct"],
        )
        writer.writeheader()
        writer.writerows(output_rows)

    total_correct = answerable_correct + unanswerable_correct
    total_all = answerable_total + unanswerable_total

    print("\n=== Chatbot Evaluation Scores ===")
    print(f"Answerable (in PDF):       {answerable_correct}/{answerable_total}")
    print(f"Unanswerable (refusals):   {unanswerable_correct}/{unanswerable_total}")
    print(f"Overall Score:             {total_correct}/{total_all}")
    print(f"Saved results to {OUTPUTS_CSV}")


if __name__ == "__main__":
    evaluate_chatbot()
