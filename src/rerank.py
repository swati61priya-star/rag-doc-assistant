"""
rerank.py
Takes the baseline retrieval's candidate list (a wider net, e.g. top 20) and
re-scores each (query, chunk) pair using a cross-encoder model, which reads
the query and chunk together instead of comparing separate embeddings.
Cross-encoders are slower but far more accurate at judging true relevance,
which is why we only run them on a small candidate shortlist, not the whole
corpus. This is the "after" stage in our metrics comparison.
"""

import statistics
from sentence_transformers import CrossEncoder
from src.retrieve import retrieve_baseline

RERANK_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

_reranker = None


def _load_reranker():
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder(RERANK_MODEL_NAME)
    return _reranker


def _margin_confidence(score: float, mean: float, std: float) -> float:
    """
    Converts a raw cross-encoder score into a 0-1 'confidence' that reflects
    how much this score stands out relative to the rest of ITS OWN candidate
    pool for this query - not against some fixed absolute number.

    Why: this cross-encoder's raw scores are not a calibrated probability,
    and their absolute scale shifts depending on chunk length / query style.
    A fixed threshold on the raw score (or a plain sigmoid of it) breaks
    silently when that scale shifts. Comparing each score to the mean/std
    of its own pool self-calibrates per query:
      - On-topic query -> the correct chunk usually scores well above the
        rest of the pool -> high margin -> high confidence.
      - Off-topic query -> nothing in the corpus is truly relevant, so all
        candidates score similarly (flat) -> low margin -> low confidence.
    A z-score of 0 (score == pool mean) maps to 0.5; +1 std maps to ~0.73;
    +2 std maps to ~0.88.
    """
    if std < 1e-6:  # avoid divide-by-zero when scores are nearly identical
        return 0.5
    z = (score - mean) / std
    return 1 / (1 + 2.718281828 ** (-z))


def retrieve_reranked(query: str, top_k: int = 10, candidate_pool: int = 20):
    """
    1. Get a wide candidate pool from baseline embedding retrieval.
    2. Score each candidate with a cross-encoder for query-chunk relevance.
    3. Return the top_k candidates sorted by cross-encoder score, each carrying
       both the raw rerank_score (used for ranking/sorting - unchanged behavior,
       so evaluate.py's metrics are unaffected) and a 'confidence' field (0-1,
       computed relative to this query's own candidate pool - see
       _margin_confidence - used by the app to decide whether to answer or
       say "I don't know").
    """
    candidates = retrieve_baseline(query, top_k=candidate_pool)

    reranker = _load_reranker()
    pairs = [[query, c["text"]] for c in candidates]
    raw_scores = [float(s) for s in reranker.predict(pairs)]

    pool_mean = statistics.mean(raw_scores)
    pool_std = statistics.pstdev(raw_scores)

    for c, s in zip(candidates, raw_scores):
        c["rerank_score"] = s
        c["confidence"] = _margin_confidence(s, pool_mean, pool_std)

    reranked = sorted(candidates, key=lambda c: c["rerank_score"], reverse=True)
    return reranked[:top_k]


if __name__ == "__main__":
    test_query = "How does a leader get elected in a distributed system?"
    results = retrieve_reranked(test_query, top_k=5)
    print(f"Query: {test_query}\n")
    for r in results:
        print(f"[rerank={r['rerank_score']:.4f} | base={r['score']:.4f}] ({r['doc']}) {r['text'][:100]}...")
