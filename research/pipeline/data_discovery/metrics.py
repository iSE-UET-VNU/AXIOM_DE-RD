"""Evaluation metrics (qrels are used here only, never as an input of retrieval)."""

from __future__ import annotations

import math

import numpy as np

from .config import SOURCES


def page_metrics(ranked: list[str], gold: dict[str, int], ks=(10, 20, 100)) -> dict[str, float]:
    """Recall@k and graded nDCG@k of one ranked page list."""
    out = {}
    for k in ks:
        top = ranked[:k]
        out[f"R@{k}"] = sum(1 for page in top if page in gold) / len(gold)
        dcg = sum(gold.get(page, 0) / np.log2(rank + 2) for rank, page in enumerate(top))
        ideal = sorted(gold.values(), reverse=True)[:k]
        out[f"nDCG@{k}"] = dcg / sum(grade / np.log2(rank + 2) for rank, grade in enumerate(ideal))
    return out


def by_source(per_query: dict[str, dict[str, float]], scale: float = 100.0, digits: int = 2) -> dict:
    """Mean of every metric over all questions and per source, as percentages."""
    out = {}
    for source in ("all",) + SOURCES:
        rows = [m for qid, m in per_query.items() if source == "all" or qid.startswith(source)]
        out[source] = {name: round(scale * float(np.mean([row[name] for row in rows])), digits) for name in rows[0]}
    return out


def prefix_metrics(k: np.ndarray, ranked: list[list[str]], gold: list[dict]) -> dict:
    """Metrics of passing the first k[i] pages of ranked[i] on (binary relevance)."""
    recalls, precisions, f1s, ndcgs = [], [], [], []
    for k_i, pages, gold_i in zip(k, ranked, gold):
        relevant = set(gold_i)
        prefix = pages[: int(k_i)]
        hits = len(relevant & set(prefix))
        recall = hits / len(relevant)
        precision = hits / int(k_i)
        recalls.append(recall)
        precisions.append(precision)
        f1s.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
        dcg = sum(1 / math.log2(i + 2) for i, page in enumerate(prefix) if page in relevant)
        ideal = sum(1 / math.log2(i + 2) for i in range(min(len(relevant), len(prefix))))
        ndcgs.append(dcg / ideal if ideal else 0.0)
    return {
        "mean_k": round(float(np.mean(k)), 2),
        "median_k": float(np.median(k)),
        "p90_k": round(float(np.percentile(k, 90)), 1),
        "prefix_recall": round(100 * float(np.mean(recalls)), 2),
        "prefix_precision": round(100 * float(np.mean(precisions)), 2),
        "prefix_f1": round(100 * float(np.mean(f1s)), 2),
        "prefix_ndcg": round(100 * float(np.mean(ndcgs)), 2),
    }
