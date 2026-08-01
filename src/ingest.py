"""
ingest.py
Reads all .txt files from data/sample_docs, splits them into paragraph-level
chunks, embeds each chunk using a sentence-transformer model, and saves:
  - data/chunks.json      -> list of {id, doc, text}
  - data/embeddings.npy   -> numpy array of chunk embeddings

Run this once before using retrieve.py, rerank.py, evaluate.py, or app.py.
"""

import os
import json
import numpy as np
from sentence_transformers import SentenceTransformer

DOCS_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "sample_docs")
CHUNKS_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "chunks.json")
EMBEDDINGS_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "embeddings.npy")

EMBED_MODEL_NAME = "all-MiniLM-L6-v2"  # small, fast, good baseline embedding model


def load_and_chunk_documents():
    """Splits each .txt file into paragraph-level chunks (blank-line separated)."""
    chunks = []
    chunk_id = 0
    for filename in sorted(os.listdir(DOCS_DIR)):
        if not filename.endswith(".txt"):
            continue
        filepath = os.path.join(DOCS_DIR, filename)
        with open(filepath, "r", encoding="utf-8") as f:
            content = f.read()

        paragraphs = [p.strip() for p in content.split("\n\n") if p.strip()]
        for para in paragraphs:
            chunks.append({
                "id": chunk_id,
                "doc": filename,
                "text": para
            })
            chunk_id += 1
    return chunks


def build_index():
    print("Loading and chunking documents...")
    chunks = load_and_chunk_documents()
    print(f"Created {len(chunks)} chunks from {len(set(c['doc'] for c in chunks))} documents.")

    print(f"Loading embedding model: {EMBED_MODEL_NAME} (first run downloads the model)...")
    model = SentenceTransformer(EMBED_MODEL_NAME)

    texts = [c["text"] for c in chunks]
    print("Embedding chunks...")
    embeddings = model.encode(texts, show_progress_bar=True, normalize_embeddings=True)

    os.makedirs(os.path.dirname(CHUNKS_PATH), exist_ok=True)
    with open(CHUNKS_PATH, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2)

    np.save(EMBEDDINGS_PATH, embeddings)

    print(f"Saved {len(chunks)} chunks -> {CHUNKS_PATH}")
    print(f"Saved embeddings of shape {embeddings.shape} -> {EMBEDDINGS_PATH}")


if __name__ == "__main__":
    build_index()
