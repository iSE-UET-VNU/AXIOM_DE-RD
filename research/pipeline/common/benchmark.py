"""Benchmark folder (documents.jsonl, queries.jsonl, qrels.jsonl, the PDFs) and the work folder of the parsing steps.

The work folder is data/work/ondemand_v2/<fingerprint>/ (light_prep/, kdl/, upload/), as in the reported runs; the
fingerprint of the 214-question benchmark is ef7f11811803.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from .env import REPO_ROOT
from .files import read_jsonl

DEFAULT_BENCHMARK = REPO_ROOT / "data/raw/0.1. BENCHMARK"
WORK_ROOT = REPO_ROOT / "data/work/ondemand_v2"


def fingerprint(benchmark: Path) -> str:
    """First 12 hex digits of sha256 over the names and bytes of documents, queries and qrels."""
    digest = hashlib.sha256()
    for name in ("documents.jsonl", "queries.jsonl", "qrels.jsonl"):
        digest.update(name.encode())
        digest.update((Path(benchmark) / name).read_bytes())
    return digest.hexdigest()[:12]


def work_dir(benchmark: Path, *parts: str) -> Path:
    path = WORK_ROOT / fingerprint(benchmark) / Path(*parts)
    path.mkdir(parents=True, exist_ok=True)
    return path


def documents(benchmark: Path) -> list[dict]:
    return read_jsonl(Path(benchmark) / "documents.jsonl")


def page_id(doc_id: str, page_index: int) -> str:
    return f"{doc_id}#page={page_index}"
