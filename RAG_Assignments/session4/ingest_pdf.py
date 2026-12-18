import os
import re
import numpy as np
import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PDF_PATH = os.path.join(BASE_DIR, "class_handbook.pdf")
CHROMA_DIR = os.path.join(BASE_DIR, "handbook_pdf_chroma")
COLLECTION_NAME = "handbook_pdf"
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"

CHUNK_SIZE = 100
OVERLAP = 20


def chunk_page_words(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = OVERLAP) -> list[str]:
    """Split a single page's text into word-based chunks with stride = chunk_size - overlap."""
    words = text.split()
    if not words:
        return []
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


def ingest_handbook_pdf(
    pdf_path: str = PDF_PATH,
    chroma_dir: str = CHROMA_DIR,
    collection_name: str = COLLECTION_NAME,
) -> tuple[int, int]:
    """
    Extract text from each non-empty page of class_handbook.pdf, chunk at 100 words
    with 20-word overlap, embed with all-MiniLM-L6-v2, and store in persistent ChromaDB
    collection 'handbook_pdf' with 1-indexed page number metadata.
    Returns (total_pages_with_text, total_chunks).
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    reader = PdfReader(pdf_path)
    total_pages = len(reader.pages)
    non_empty_pages = 0

    chunk_ids = []
    chunk_texts = []
    chunk_metadatas = []
    chunk_counter = 1

    for page_idx, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        cleaned = re.sub(r"\s+", " ", raw_text).strip()
        if not cleaned:
            # Skip empty pages cleanly
            continue

        non_empty_pages += 1
        page_chunks = chunk_page_words(cleaned, chunk_size=CHUNK_SIZE, overlap=OVERLAP)
        for ch_text in page_chunks:
            chunk_ids.append(f"p{page_idx}_chunk_{chunk_counter:03d}")
            chunk_texts.append(ch_text)
            chunk_metadatas.append({"page": page_idx, "source": os.path.basename(pdf_path)})
            chunk_counter += 1

    if not chunk_texts:
        raise ValueError("No extractable text found in any page of the PDF.")

    embedder = SentenceTransformer(EMBED_MODEL_NAME)
    embeddings = embedder.encode(chunk_texts, normalize_embeddings=True)
    embeddings_f32 = np.asarray(embeddings, dtype="float32")

    client = chromadb.PersistentClient(path=chroma_dir)
    # Recreate cleanly or upsert so repeated runs never leave stale chunks
    try:
        client.delete_collection(name=collection_name)
    except Exception:
        pass
    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    collection.upsert(
        ids=chunk_ids,
        documents=chunk_texts,
        embeddings=embeddings_f32.tolist(),
        metadatas=chunk_metadatas,
    )

    print(f"PDF file: {pdf_path}")
    print(f"Total PDF pages: {total_pages} (non-empty pages ingested: {non_empty_pages})")
    print(f"Total chunks stored in ChromaDB '{collection_name}': {collection.count()}")
    print(f"Persistent ChromaDB path: {chroma_dir}")
    return non_empty_pages, collection.count()


if __name__ == "__main__":
    ingest_handbook_pdf()
