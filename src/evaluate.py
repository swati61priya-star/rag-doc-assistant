"""
evaluate.py
Compares baseline embedding retrieval against cross-encoder reranked retrieval
using a hand-labeled evaluation set (data/eval_set.json).

Metrics computed:
  - Recall@5  : fraction of queries where a relevant chunk appears in top 5
  - Recall@10 : fraction of queries where a relevant chunk appears in top 10
  - MRR       : Mean Reciprocal Rank of the first relevant chunk found

A chunk is considered "relevant" to a query if it comes from the labeled
relevant_doc AND contains the labeled must_contain phrase (case-insensitive).
This keeps ground truth robust even if chunk boundaries change.

Results are printed, saved to results/metrics.json, and plotted to
results/metrics_comparison.png
"""

import os
import json
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.retrieve import retrieve_baseline
from src.rerank import retrieve_reranked

EVAL_SET_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "eval_set.json")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")


def is_relevant(chunk, eval_item):
    return (
        chunk["doc"] == eval_item["relevant_doc"]
        and eval_item["must_contain"].lower() in chunk["text"].lower()
    )


def compute_metrics(ranked_results_per_query, eval_set):
    """ranked_results_per_query: list of ranked chunk lists, one per query."""
    recall_at_5 = []
    recall_at_10 = []
    reciprocal_ranks = []

    for ranked, eval_item in zip(ranked_results_per_query, eval_set):
        found_rank = None
        for rank, chunk in enumerate(ranked, start=1):
            if is_relevant(chunk, eval_item):
                found_rank = rank
                break

        recall_at_5.append(1 if found_rank is not None and found_rank <= 5 else 0)
        recall_at_10.append(1 if found_rank is not None and found_rank <= 10 else 0)
        reciprocal_ranks.append(1.0 / found_rank if found_rank is not None else 0.0)

    n = len(eval_set)
    return {
        "recall@5": sum(recall_at_5) / n,
        "recall@10": sum(recall_at_10) / n,
        "mrr": sum(reciprocal_ranks) / n,
    }


def run_evaluation():
    with open(EVAL_SET_PATH, "r", encoding="utf-8") as f:
        eval_set = json.load(f)

    print(f"Running evaluation on {len(eval_set)} labeled queries...\n")

    baseline_results = []
    reranked_results = []

    for i, item in enumerate(eval_set, start=1):
        query = item["query"]
        print(f"[{i}/{len(eval_set)}] {query}")
        baseline_results.append(retrieve_baseline(query, top_k=10))
        reranked_results.append(retrieve_reranked(query, top_k=10, candidate_pool=20))

    baseline_metrics = compute_metrics(baseline_results, eval_set)
    reranked_metrics = compute_metrics(reranked_results, eval_set)

    print("\n===== RESULTS =====")
    print(f"{'Metric':<12}{'Baseline':<12}{'Reranked':<12}{'Improvement'}")
    for key in ["recall@5", "recall@10", "mrr"]:
        base_val = baseline_metrics[key]
        rerank_val = reranked_metrics[key]
        improvement = rerank_val - base_val
        print(f"{key:<12}{base_val:<12.3f}{rerank_val:<12.3f}{improvement:+.3f}")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"baseline": baseline_metrics, "reranked": reranked_metrics}, f, indent=2)

    plot_metrics(baseline_metrics, reranked_metrics)
    print(f"\nSaved results/metrics.json and results/metrics_comparison.png")


def plot_metrics(baseline_metrics, reranked_metrics):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = ["Recall@5", "Recall@10", "MRR"]
    baseline_vals = [baseline_metrics["recall@5"], baseline_metrics["recall@10"], baseline_metrics["mrr"]]
    reranked_vals = [reranked_metrics["recall@5"], reranked_metrics["recall@10"], reranked_metrics["mrr"]]

    x = range(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar([i - width / 2 for i in x], baseline_vals, width, label="Baseline (embeddings only)")
    ax.bar([i + width / 2 for i in x], reranked_vals, width, label="With cross-encoder reranking")

    ax.set_ylabel("Score")
    ax.set_title("Retrieval Quality: Baseline vs Reranked")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05)
    ax.legend()

    for i, v in enumerate(baseline_vals):
        ax.text(i - width / 2, v + 0.02, f"{v:.2f}", ha="center")
    for i, v in enumerate(reranked_vals):
        ax.text(i + width / 2, v + 0.02, f"{v:.2f}", ha="center")

    plt.tight_layout()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    plt.savefig(os.path.join(RESULTS_DIR, "metrics_comparison.png"), dpi=150)


if __name__ == "__main__":
    run_evaluation()
