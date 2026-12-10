"""Visual retriever: EVIE-4.5B V2 (blank image squares skipped) ranks the adaptive-K prefix.

Every page of the prefix is scored; output = the prefix pages sorted by (-score, page id). Block 3 reads ranks 1-10;
while a part of its answer has no evidence page, these scores are updated (score_update.py). The reported run of
2026-12-05 used an early-stop rule instead (see research/pipeline/PROVENANCE.md).

Scores: a cached EVIE question x page matrix (scores.npy, or scores_2048_v2.npy in the older cache, + query_ids.json +
page_ids.json in the EVIE folder; it must hold every question and every prefix page). Scoring a new question or
page needs the EVIE page encoder on a GPU (branch `adaptive`: ondemand/adaptive/services/evie.py,
colab/evie_encode.sh); the 2048-D page vectors were not saved.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

MATRICES = ("scores.npy", "scores_2048_v2.npy")  # the first one present in the EVIE folder is read
FILES = ("query_ids.json", "page_ids.json")  # read from the EVIE folder too


def matrix_file(vector_dir: Path) -> Path:
    """The score matrix of the EVIE folder (the first of MATRICES present; the first one if none is)."""
    vector_dir = Path(vector_dir)
    return next((vector_dir / name for name in MATRICES if (vector_dir / name).exists()), vector_dir / MATRICES[0])


class MissingScore(SystemExit):
    pass


class Scores:
    def __init__(self, vector_dir: Path):
        vector_dir = Path(vector_dir)
        self.matrix = np.load(matrix_file(vector_dir), mmap_mode="r")
        query_ids = json.loads((vector_dir / "query_ids.json").read_text(encoding="utf-8"))
        page_ids = json.loads((vector_dir / "page_ids.json").read_text(encoding="utf-8"))
        self.row = {qid: i for i, qid in enumerate(query_ids)}
        self.column = {page: i for i, page in enumerate(page_ids)}

    def score(self, qid: str, page: str) -> float:
        if qid not in self.row or page not in self.column:
            raise MissingScore(
                f"no cached EVIE score for {qid} / {page}: new questions or pages need the EVIE page encoder "
                "(branch `adaptive`, ondemand/adaptive/services/evie.py)"
            )
        return float(self.matrix[self.row[qid], self.column[page]])


def rank(qid: str, prefix: list[str], scores: Scores) -> list[str]:
    """Every page of the prefix, best EVIE score first (ties: page id)."""
    scored = {page: scores.score(qid, page) for page in prefix}
    return sorted(scored, key=lambda page: (-scored[page], page))
