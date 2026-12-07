"""Shared binary, single-relevant-item retrieval, and latency metrics."""

from time import perf_counter

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score


def accuracy(y_true, y_pred):
    return float(accuracy_score(y_true, y_pred))


def precision(y_true, y_pred):
    return float(precision_score(y_true, y_pred, zero_division=0))


def recall(y_true, y_pred):
    return float(recall_score(y_true, y_pred, zero_division=0))


def macro_f1(y_true, y_pred):
    return float(f1_score(y_true, y_pred, labels=(0, 1), average="macro", zero_division=0))


def roc_auc(y_true, y_score):
    return float(roc_auc_score(y_true, y_score))


def binary_metrics(y_true, y_score, threshold=0.5):
    predictions = np.asarray(y_score) >= threshold
    return {
        "accuracy": accuracy(y_true, predictions),
        "precision": precision(y_true, predictions),
        "recall": recall(y_true, predictions),
        "macro_f1": macro_f1(y_true, predictions),
        "roc_auc": roc_auc(y_true, y_score),
    }


def search_f1_threshold(y_true, y_score):
    """Tune macro-F1 on validation probabilities, preferring 0.5 on ties."""
    scores = np.asarray(y_score)
    grid = np.r_[np.linspace(0, 1, 201), np.nextafter(1.0, np.inf)]
    best_score, _, best_threshold = max(
        (macro_f1(y_true, scores >= threshold), -abs(threshold - .5), threshold)
        for threshold in grid
    )
    return float(best_threshold), best_score


def retrieval_metrics(rankings, relevant_ids):
    """Evaluate a list of ranked IDs per query with one relevant ID each."""
    ranks = []
    for ranking, relevant in zip(rankings, relevant_ids, strict=True):
        rank = next((i for i, item in enumerate(ranking[:5], 1) if item == relevant), np.inf)
        ranks.append(rank)
    if not ranks:
        raise ValueError("retrieval metrics require at least one query")
    ranks = np.asarray(ranks)
    return {
        "recall_at_1": float(np.mean(ranks <= 1)),
        "recall_at_3": float(np.mean(ranks <= 3)),
        "recall_at_5": float(np.mean(ranks <= 5)),
        "mrr_at_5": float(np.mean(1 / ranks)),
        "ndcg_at_5": float(np.mean(1 / np.log2(ranks + 1))),
    }


def faq_metrics(rows, rankings):
    """Evaluate labeled in-domain queries overall and by WP0 subset."""
    pairs = list(zip(rows, rankings, strict=True))
    groups = {"overall": pairs}
    for subset in ("standard", "colloquial", "typo"):
        groups[subset] = [(row, ranking) for row, ranking in pairs if row["subset"] == subset]
    return {
        name: {"count": len(group), **retrieval_metrics(
            (ranking for _, ranking in group), (row["faq_id"] for row, _ in group)
        )}
        for name, group in groups.items()
    }


def measure_latency_ms(fn, queries, warmup=10):
    """Measure sequential single-query calls after warmup; fn waits for its result."""
    queries = list(queries)
    if not queries or warmup < 0:
        raise ValueError("latency requires a nonempty query list and nonnegative warmup")
    for index in range(warmup):
        fn(queries[index % len(queries)])
    elapsed = []
    for query in queries:
        start = perf_counter()
        fn(query)
        elapsed.append((perf_counter() - start) * 1000)
    mean = float(np.mean(elapsed))
    return {
        "mean_ms": mean,
        "p50_ms": float(np.percentile(elapsed, 50)),
        "p95_ms": float(np.percentile(elapsed, 95)),
        "qps": 1000.0 / mean,
    }

