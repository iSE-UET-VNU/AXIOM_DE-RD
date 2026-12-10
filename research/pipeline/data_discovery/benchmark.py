"""Benchmark inputs: questions, qrels and the excluded questions."""

from __future__ import annotations

import json

from research.pipeline.common.files import read_jsonl

from . import config


def load_queries() -> dict[str, str]:
    return {row["query_id"]: row["query"] for row in read_jsonl(config.QUERIES_FILE)}


def load_qrels() -> dict[str, dict[str, int]]:
    """query_id -> {page_id: grade}; grade 2 = fully relevant, 1 = partly relevant (OHR: 1)."""
    qrels: dict[str, dict[str, int]] = {}
    for row in read_jsonl(config.QRELS_FILE):
        qrels.setdefault(row["query_id"], {})[row["page_id"]] = int(row["relevance"])
    return qrels


def load_excluded() -> frozenset[str]:
    if not config.EXCLUDED_FILE.exists():
        return frozenset()
    return frozenset(json.loads(config.EXCLUDED_FILE.read_text(encoding="utf-8"))["qids"])

