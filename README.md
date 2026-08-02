# RAG Document Assistant — Hybrid Retrieval + Cross-Encoder Reranking
🔗 **[Live Demo](https://rag-doc-assistant48.streamlit.app)** — try it yourself, no setup needed
A Retrieval-Augmented Generation (RAG) system that answers questions over a document corpus,
built to measure and prove a real improvement in retrieval quality — not just wire an LLM to a vector store.

## The problem

Plain embedding-based retrieval (compare query embedding to chunk embeddings via cosine similarity)
is fast but often ranks semantically *similar-sounding* chunks above the *actually correct* one,
especially when a query is phrased differently from the source text. This directly hurts the quality
of anything downstream (LLM-generated answers, search results, etc.), since a language model can only
answer as well as the context it's given.

## The approach

1. **Baseline retrieval** — embed the query and all document chunks with `all-MiniLM-L6-v2`, rank by cosine similarity.
2. **Cross-encoder reranking** — take the baseline's top 20 candidates and re-score each `(query, chunk)` pair
   with `cross-encoder/ms-marco-MiniLM-L-6-v2`, which reads both texts together instead of comparing separate
   embeddings. This is slower per-pair, which is why it only runs on a short candidate list, not the whole corpus.
3. **Evaluation** — a hand-labeled set of 15 test queries (with ground-truth relevant chunks) measures whether
   reranking actually improves retrieval, using standard IR metrics: Recall@5, Recall@10, and MRR (Mean Reciprocal Rank).

## Results

Evaluated on 15 hand-labeled test queries against a 3-document corpus (Python, ML fundamentals, Distributed Systems):

| Metric     | Baseline (embeddings only) | + Cross-Encoder Reranking | Improvement |
|------------|----------------------------|----------------------------|-------------|
| Recall@5   | 1.000 | 1.000 | +0.000 |
| Recall@10  | 1.000 | 1.000 | +0.000 |
| MRR        | 0.922 | 0.967 | **+0.044** |

![Metrics comparison](results/metrics_comparison.png)

**Interpretation:** Recall@5 and Recall@10 are already at the ceiling (1.000) for both methods on this corpus size,
meaning the correct chunk always appeared somewhere in the top 10 even without reranking — there's no room left
for reranking to improve there. The signal that matters is **MRR**, which measures how close to rank #1 the correct
chunk lands. Baseline embedding search occasionally ranked the correct chunk 2nd or 3rd on paraphrased queries;
cross-encoder reranking corrected this and pushed it to rank #1 more consistently. In other words: reranking didn't
change *whether* the right answer was findable, it changed *how often it was the very first result* — which is
what actually matters for a user who only reads the top answer.

_(Run `python -m src.evaluate` locally to reproduce these numbers or regenerate them on your own corpus.)_

## Architecture

```
Query
  │
  ▼
Embedding model (all-MiniLM-L6-v2)
  │
  ▼
Cosine similarity search over all chunks  ──►  Baseline top-20 candidates
  │
  ▼
Cross-encoder reranker (ms-marco-MiniLM-L-6-v2)
  │
  ▼
Reranked top-5  ──►  (optional) Claude generates a grounded answer
```

## Tech stack

- **Embeddings:** sentence-transformers (`all-MiniLM-L6-v2`)
- **Reranking:** cross-encoder (`ms-marco-MiniLM-L-6-v2`)
- **Generation (optional):** Claude API (Anthropic)
- **UI:** Streamlit
- **Evaluation:** custom Recall@k / MRR harness against a hand-labeled query set

## Running locally

```bash
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # Mac/Linux

pip install -r requirements.txt

python -m src.ingest            # build the chunk + embedding index
python -m src.evaluate          # print & plot baseline vs reranked metrics
streamlit run app.py            # launch the interactive demo
```

To enable LLM-generated answers grounded in retrieved context, set an environment variable:
```bash
set ANTHROPIC_API_KEY=your_key_here      # Windows
export ANTHROPIC_API_KEY=your_key_here   # Mac/Linux
```

## What I'd improve with more time

- Swap the brute-force numpy similarity search for FAISS or a proper vector DB (Qdrant/Weaviate) to scale past a few thousand chunks.
- Expand the evaluation set beyond 15 queries and add inter-annotator agreement checks on relevance labels.
- Add a second baseline (BM25 keyword search) to compare sparse vs. dense vs. hybrid retrieval.
- Cache cross-encoder scores for repeated queries to cut latency in the demo app.

## Live demo

_(link added after deployment — see deployment section)_
