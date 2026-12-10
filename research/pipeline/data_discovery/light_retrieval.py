"""Stage 2 - light retrieval: every question -> up to 100 ranked pages inside its top-5 files.

Per question (each score max-normalised over the corpus):
  dense  = cosine(Qwen3-Embedding-8B page vector, Qwen3-Embedding-8B vector of the question)
  page   = max_norm(0.85 * dense + 0.15 * file_prior)  file_prior = best dense page of the page's file
  file   = minmax over files of the mean of the file's 3 best page scores
  final  = page + 0.2 * file
Only pages of the 5 best files are kept, ranked by final score, cut at 100 (OHR files are short: some lists < 100).
"""

from __future__ import annotations

import json
import time

import numpy as np

from . import api, config
from .config import FILE_PRIOR_WEIGHT, FILE_SCORE_WEIGHT, MAX_PAGES, TOP_FILES
from .light_preparation.prepare_data import Corpus, normalize_rows
from .metrics import by_source, page_metrics
from .scoring import max_norm, minmax

CHOSEN = "chosen: dense + file score + top-5 files"
ABLATION = "ablation: whole corpus (no top-5 file cut)"


def query_vectors(queries: dict[str, str], live: bool) -> tuple[dict[str, np.ndarray], str]:
    """qid -> normalised Qwen3-Embedding-8B vector of EMBED_QUERY_PREFIX + question; from cache/, else the API."""
    qids = sorted(queries)
    meta = json.loads(config.VECTOR_META_FILE.read_text()) if config.VECTOR_META_FILE.exists() else {}
    if config.QUERY_VECTORS_FILE.exists() and sorted(meta.get("qids", [])) == qids:
        cached = np.load(config.QUERY_VECTORS_FILE)
        row_of = {qid: i for i, qid in enumerate(meta["qids"])}
        vectors, source = np.stack([cached[row_of[qid]] for qid in qids]), "cache"
    elif live:
        vectors, source = api.embed([config.EMBED_QUERY_PREFIX + queries[qid] for qid in qids]), "api"
    else:
        raise FileNotFoundError("query vectors missing; rerun with --live")
    vectors = normalize_rows(vectors)
    return {qid: vectors[i] for i, qid in enumerate(qids)}, source


def score_query(corpus: Corpus, query_vector: np.ndarray, top_files: int | None = TOP_FILES):
    """-> (indices of the ranked pages, final score of every page, files ordered by file score)."""
    page_file = corpus.page_file
    n_files = len(corpus.files)
    dense = max_norm(corpus.vectors @ query_vector).astype(np.float64)  # blending below in float64

    best_dense_of_file = np.zeros(n_files)
    np.maximum.at(best_dense_of_file, page_file, dense)
    file_prior = max_norm(best_dense_of_file)[page_file]

    scores = max_norm((1 - FILE_PRIOR_WEIGHT) * dense + FILE_PRIOR_WEIGHT * file_prior)

    top3_mean = np.array(
        [np.sort(scores[page_file == f])[::-1][:3].mean() if (page_file == f).any() else 0.0 for f in range(n_files)]
    )
    file_score = minmax(top3_mean)
    scores = scores + FILE_SCORE_WEIGHT * file_score[page_file]
    file_order = np.argsort(-file_score, kind="stable")
    if top_files:
        candidates = np.flatnonzero(np.isin(page_file, file_order[:top_files]))
    else:
        candidates = np.arange(len(scores))
    order = candidates[np.argsort(-scores[candidates], kind="stable")][:MAX_PAGES]
    return order, scores, file_order


def _ablation_metrics(corpus: Corpus, questions: dict[str, str], vectors: dict, qrels: dict) -> dict:
    """Same formula over the whole corpus, without the top-5 file cut (reference row only)."""
    per_query = {}
    for qid in questions:
        order, _, _ = score_query(corpus, vectors[qid], top_files=None)
        per_query[qid] = page_metrics([corpus.page_ids[i] for i in order], qrels[qid])
    return {ABLATION: by_source(per_query)}


def run(corpus: Corpus, questions: dict[str, str], vectors: dict, qrels: dict, ablations: bool = True):
    """questions: qid -> question, in output order -> (one ranked list per question, metrics, timing)."""
    rows = []
    per_query = {}
    started = time.perf_counter()
    for qid in questions:
        order, scores, file_order = score_query(corpus, vectors[qid])
        ranked = [corpus.page_ids[i] for i in order]
        files = [corpus.files[f] for f in file_order[:TOP_FILES]]
        rows.append(
            {
                "qid": qid,
                "selected_files": files,
                "n_candidates": len(ranked),
                "ranked_pages": ranked,
                "scores": [round(float(scores[i]), 6) for i in order],
            }
        )
        query_metrics = page_metrics(ranked, qrels[qid])
        gold_files = {page.split("#", 1)[0] for page in qrels[qid]}
        query_metrics["file_recall@5"] = len(gold_files & set(files)) / len(gold_files)
        per_query[qid] = query_metrics
    wall = time.perf_counter() - started

    metrics = {CHOSEN: by_source(per_query)}
    if ablations:
        metrics.update(_ablation_metrics(corpus, questions, vectors, qrels))
    timing = {
        "retrieval_wall_s_all_questions": round(wall, 3),
        "retrieval_ms_per_query": round(1000 * wall / len(questions), 2),
        "mean_candidates": round(float(np.mean([row["n_candidates"] for row in rows])), 2),
        "lists_shorter_than_100": sum(row["n_candidates"] < MAX_PAGES for row in rows),
    }
    return rows, metrics, timing
