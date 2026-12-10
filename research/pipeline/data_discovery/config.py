"""Paths, models and fixed parameters of the data discovery stage."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

# ----------------------------------------------------------------------------- files in this folder
BUNDLE = Path(__file__).resolve().parent
INPUTS = BUNDLE / "inputs"
CACHE = BUNDLE / "cache"
OUTPUTS = BUNDLE / "outputs"

QUERIES_FILE = INPUTS / "queries.jsonl"
QRELS_FILE = INPUTS / "qrels.jsonl"
EXCLUDED_FILE = INPUTS / "excluded_questions.json"
EXPECTED_FILE = BUNDLE / "expected.json"  # optional reference numbers checked at the end of a run

QUERY_VECTORS_FILE = CACHE / "query_vectors_qwen3-embedding-8b.npy"
VECTOR_META_FILE = CACHE / "vectors_meta.json"  # page order of the page vectors, qid order of the query vectors
LOCAL_PAGE_VECTORS_FILE = CACHE / "page_vectors_qwen3-embedding-8b.npy"  # written by --live re-embedding (git-ignored)
EMBED_CACHE = CACHE / "embedding_api"


# ----------------------------------------------------------------------------- corpus files (not in git)
def _data_root() -> Path:
    """Checkout that holds data/work/: env DD_REPO, else the first parent folder of this one that has data/work/."""
    if os.environ.get("DD_REPO"):
        return Path(os.environ["DD_REPO"])
    return next((p for p in BUNDLE.parents if (p / "data/work").is_dir()), BUNDLE.parent)


CORPUS_FINGERPRINT = "ef7f11811803"
_WORK = _data_root() / "data/work"
DEFAULT_PAGES_FILE = Path(
    os.environ.get(
        "DD_PAGES",
        _WORK
        / "adaptive_routers_handoff/adaptive_routers_handoff/data/work/ondemand_v2"
        / CORPUS_FINGERPRINT
        / "light_prep/pages_ppocrv5.jsonl",
    )
)
DEFAULT_PAGE_VECTORS_FILE = Path(
    os.environ.get(
        "DD_PAGE_VECTORS",
        _WORK
        / "Cached-Ondemand-Eval/data/work/ondemand_v2"
        / CORPUS_FINGERPRINT
        / "light_v2/dense_qwen8b_ppocr_pages.npy",
    )
)

SOURCES = ("vidore_physics", "vidore_industrial", "ohrbench")
N_BENCHMARK_QUESTIONS = 220  # before inputs/excluded_questions.json

# ----------------------------------------------------------------------------- models
EMBED_MODEL = "qwen/qwen3-embedding-8b"
EMBED_DIM = 4096
EMBED_QUERY_PREFIX = "Instruct: Given a question, retrieve document pages that answer the question\nQuery: "
PAGE_TOKEN_LIMIT = 6000  # cl100k tokens of page text embedded per page

# ----------------------------------------------------------------------------- light retrieval
FILE_PRIOR_WEIGHT = 0.15  # page = max_norm((1 - w) * dense + w * best dense page of the file)
FILE_SCORE_WEIGHT = 0.2  # final = page + w * file score
TOP_FILES = 5
MAX_PAGES = 100

# ----------------------------------------------------------------------------- adaptive retrieval
K_CAP = 100
MEAN_K_BUDGET = 60.0  # calibration keeps mean K below this
CALIBRATION_SCALES = np.round(np.arange(0.6, 1.5001, 0.05), 2)
CALIBRATION_MARGINS = np.arange(-20, 60.01, 5)
XGB_PARAMS = {
    "n_estimators": 193,
    "max_depth": 2,
    "learning_rate": 0.03,
    "min_child_weight": 5,
    "subsample": 0.85,
    "colsample_bytree": 0.85,
    "reg_lambda": 5.0,
    "objective": "reg:squarederror",
    "eval_metric": "rmse",
    "tree_method": "hist",
    "n_jobs": 4,
    "verbosity": 0,
}
