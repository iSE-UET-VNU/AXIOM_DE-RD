"""Accurate retrieval: EVIE-4.5B V2 (blank image squares skipped) over the adaptive-K prefix, window rule + stop:10.

Port of VisualBranch.stop_early / rank in ondemand/adaptive/branches/visual.py (branch `adaptive`, commit b2a79db).
That is the code of the run dd_handoff_214 (manifest: visual:evie:skip_blank+ppocrv5+stop:10, refine_k fixed:10).
  1. order: the prefix pages of the documents that own the first 10 prefix pages, then the other prefix pages, each
     group in light-retrieval order;
  2. score the pages one at a time; a page "enters" when fewer than 10 pages are scored or its score beats the current
     10th best; stop after 10 pages in a row that do not enter;
  3. output: the scored pages sorted by (-score, page id), first 10.
Scores: the cached 2048-D EVIE matrix of that run (scores_2048_v2.npy + query_ids.json + page_ids.json, in the EVIE
vector folder; 214 questions x 5,091 pages). Scoring a new question or page needs the EVIE page encoder on a GPU
(branch `adaptive`: ondemand/adaptive/services/evie.py, colab/evie_encode.sh); the 2048-D page vectors were not saved.
"""
import json
from pathlib import Path

import numpy as np

WINDOW, TOP, STOP = 10, 10, 10


class Scores:
    def __init__(self, vec_dir):
        vec_dir = Path(vec_dir)
        self.M = np.load(vec_dir / "scores_2048_v2.npy", mmap_mode="r")
        self.row = {q: i for i, q in enumerate(json.loads((vec_dir / "query_ids.json").read_text(encoding="utf-8")))}
        self.col = {p: i for i, p in enumerate(json.loads((vec_dir / "page_ids.json").read_text(encoding="utf-8")))}

    def score(self, qid, page):
        if qid not in self.row or page not in self.col:
            raise SystemExit(f"no cached 2048-D EVIE score for {qid} / {page}: new questions or pages need the EVIE page "
                             "encoder (branch `adaptive`, ondemand/adaptive/services/evie.py)")
        return float(self.M[self.row[qid], self.col[page]])


def doc(page):
    return page.split("#page=")[0]


def window_order(prefix):
    first = {doc(p) for p in prefix[:WINDOW]}
    return [p for p in prefix if doc(p) in first] + [p for p in prefix if doc(p) not in first]


def select(qid, prefix, scores):
    """-> (top 10 page ids, number of pages scored)"""
    scored, streak = {}, 0
    for page in window_order(prefix):
        best = sorted(scored.values(), reverse=True)
        s = scores.score(qid, page)
        streak = 0 if len(best) < TOP or s > best[TOP - 1] else streak + 1
        scored[page] = s
        if streak >= STOP:
            break
    return sorted(scored, key=lambda p: (-scored[p], p))[:TOP], len(scored)
