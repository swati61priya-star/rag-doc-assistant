"""
retrieve.py
Baseline retrieval: embeds a query and ranks all chunks by cosine similarity
to the query embedding. This is the "before" stage in our metrics comparison.
"""

import os
import json
import numpy as np
from sentence_transformers import SentenceTransformer

CHUNKS_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "chunks.json")
EMBEDDINGS_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "embeddings.npy")

EMBED_MODEL_NAME = "all-MiniLM-L6-v2"

_model = None
_chunks = None
_embeddings = None


def _load_resources():
    """Lazy-load model, chunks, and embeddings once (module-level cache)."""
    global _model, _chunks, _embeddings
    if _model is None:
        _model = SentenceTransformer(EMBED_MODEL_NAME)
    if _chunks is None:
        with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
            _chunks = json.load(f)
    if _embeddings is None:
        _embeddings = np.load(EMBEDDINGS_PATH)
    return _model, _chunks, _embeddings


def retrieve_baseline(query: str, top_k: int = 10):
    """
    Returns the top_k chunks ranked purely by embedding cosine similarity.
    Output: list of dicts [{id, doc, text, score}], best first.
    """
    model, chunks, embeddings = _load_resources()

    query_embedding = model.encode([query], normalize_embeddings=True)[0]

    # embeddings are already normalized, so dot product == cosine similarity
    scores = embeddings @ query_embedding

    top_indices = np.argsort(-scores)[:top_k]

    results = []
    for idx in top_indices:
        chunk = chunks[idx]
        results.append({
            "id": chunk["id"],
            "doc": chunk["doc"],
            "text": chunk["text"],
            "score": float(scores[idx])
        })
    return results


if __name__ == "__main__":
    test_query = "How does a leader get elected in a distributed system?"
    results = retrieve_baseline(test_query, top_k=5)
    print(f"Query: {test_query}\n")
    for r in results:
        print(f"[{r['score']:.4f}] ({r['doc']}) {r['text'][:100]}...")
