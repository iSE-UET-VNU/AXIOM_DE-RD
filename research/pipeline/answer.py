"""Blocks 2 and 3 for every question: accurate retrieval -> adaptive QA -> final answer.

  accurate  EVIE ranking of the adaptive-K prefix (accurate_retrieval.visual_retriever)
  round 1   images of ranks 1-20 -> Qwen4-35B-A3B {parts [{part, quote, answer, pages}], answer, related} -> judge
            (adaptive_decision.answer_generation; VISION_READER, VISION_WINDOW)
  rounds    while a part has no evidence page, up to MAX_ROUNDS reader calls: the EVIE scores (in [0, 1]) of the pages
            read move toward 1 or 0 by their label (+ evidence, = related, - unused; accurate_retrieval.score_update)
            and the next round reads the best scores of the same window size; same prompt; stop when every part has
            evidence or the window does not change (adaptive_decision.decision)
  final     the answer of the last round that has one -> judge
  report    labels of round 1 and of the final answers, per route, per round and per source (report.py)
With --reader text the reader (READER, Qwen3-32B) reads 10 pages a round as text instead: the KDL text of every page
read, its light text (block 1) when KDL has none (data.py). --window sets the pages per round.
Writes results/<tag>/.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from research.pipeline.common.benchmark import DEFAULT_BENCHMARK
from research.pipeline.common.env import REPO_ROOT
from research.pipeline.common.files import read_jsonl, sha256_file, write_json, write_jsonl

from . import report
from .accurate_retrieval import config as accurate_config
from .accurate_retrieval import score_update, visual_retriever
from .adaptive_decision import config as decision_config
from .adaptive_decision import decision, llm
from .adaptive_decision.page_images import PageImages
from .data import Inputs, load_inputs
from .data_discovery import config as discovery_config

RESULTS = Path(__file__).resolve().parent / "results"

# Inputs: name -> default path (each has a --name override)
INPUTS = {
    "discovery": discovery_config.OUTPUTS / "data_discovery_output.jsonl",
    "queries": discovery_config.QUERIES_FILE,
    "qrels": discovery_config.QRELS_FILE,
    "pages": discovery_config.DEFAULT_PAGES_FILE,  # light page text of block 1 (same file as discovery --pages)
    "kdl": REPO_ROOT / decision_config.DEFAULT_KDL,
    "evie_vectors": REPO_ROOT / accurate_config.DEFAULT_EVIE_VECTORS,
    "benchmark": DEFAULT_BENCHMARK,  # documents.jsonl + PDFs: page images of the vision reader only
}
READERS = ("text", "vision")
DEFAULT_READER = "vision"


def _shown(path: Path) -> Path:
    return path.relative_to(REPO_ROOT) if path.is_relative_to(REPO_ROOT) else path


def add_input_arguments(parser: argparse.ArgumentParser) -> None:
    for name, default in INPUTS.items():
        parser.add_argument(f"--{name.replace('_', '-')}", dest=name, help=f"path override (default {_shown(default)})")


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--tag", default="reference", help="results/<tag>/ output folder")
    parser.add_argument("--online", action="store_true", help="call the LLM APIs for anything not cached (paid)")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--limit", type=int, help="first N questions only (smoke test)")
    parser.add_argument(
        "--reader",
        choices=READERS,
        default=DEFAULT_READER,
        help="vision: Qwen4-35B-A3B on the page images (default; needs --benchmark); text: Qwen3-32B on the page text",
    )
    parser.add_argument(
        "--window",
        type=int,
        help=f"pages the reader reads per round (default {decision_config.VISION_WINDOW} for vision, "
        f"{decision.WINDOW} for text)",
    )
    add_input_arguments(parser)
    parser.add_argument(
        "--export-bundle",
        action="store_true",
        help="maintainer: rewrite adaptive_decision/cache_bundle/ with exactly the LLM replies of this run",
    )


def window_for(reader: str) -> int:
    """Pages per round when --window is not given."""
    return decision_config.VISION_WINDOW if reader == "vision" else decision.WINDOW


def input_paths(args: argparse.Namespace) -> dict[str, Path]:
    return {name: Path(getattr(args, name) or default) for name, default in INPUTS.items()}


def check(args: argparse.Namespace) -> None:
    """Input files present? Sizes and hashes."""
    for name, path in input_paths(args).items():
        if not path.exists():
            print(f"MISSING {name}: {path}")
            continue
        if name == "evie_vectors":  # question x page EVIE scores (ranking and score update)
            files = [visual_retriever.matrix_file(path)] + [path / file for file in visual_retriever.FILES]
        elif name == "benchmark":  # the PDFs are only rendered (vision reader): documents.jsonl and a count
            files = [path / "documents.jsonl"]
            print(f"ok {name}: {_shown(path)}  {len(list(path.rglob('*.pdf')))} PDFs")
        else:
            files = sorted(x for x in path.rglob("*") if x.is_file()) if path.is_dir() else [path]
        for file in files:
            if not file.exists():
                print(f"MISSING {name}: {file}")
                continue
            print(f"ok {name}: {_shown(file)}  {file.stat().st_size:,} B  sha256 {sha256_file(file)[:16]}")
    bundle = decision_config.LLM_BUNDLE
    print(("ok " if bundle.exists() else "MISSING ") + str(_shown(bundle)))
    kdl = input_paths(args)["kdl"]
    if kdl.exists():
        rows = read_jsonl(kdl)
        empty = sum(not str(row.get("text") or "").strip() for row in rows)
        print(f"KDL text: {len(rows):,} pages, {empty:,} empty (read with their light text)")


def _recall(gold: set[str], pages: list[str]) -> float:
    return len(gold & set(pages)) / len(gold)


def accurate_stage(inputs: Inputs, scores: visual_retriever.Scores) -> tuple[dict[str, list[str]], list[dict], dict]:
    """-> (qid -> EVIE ranking of the prefix, accurate.jsonl rows, summary). Qrels only for the recalls; R@10 of the
    light ranking (block 1's order of the prefix) is reported for comparison.

    R@K: recall of the whole prefix, the most that the windows of the later rounds can reach."""
    ranking = {}
    rows = []
    for qid, question in inputs.questions.items():
        ranking[qid] = visual_retriever.rank(qid, question.candidate_pages, scores)
        gold = set(inputs.gold[qid])
        rows.append(
            {
                "qid": qid,
                "k": question.k,
                "pages_scored": len(ranking[qid]),
                "ranking": ranking[qid],
                "recall_10": _recall(gold, ranking[qid][: accurate_config.TOP]),
                "recall_10_light": _recall(gold, question.candidate_pages[: accurate_config.TOP]),
                "recall_k": _recall(gold, ranking[qid]),
            }
        )
    summary = {
        "mean_k": round(float(np.mean([row["k"] for row in rows])), 2),
        "mean_pages_scored": round(float(np.mean([row["pages_scored"] for row in rows])), 2),
        "R@10": round(float(100 * np.mean([row["recall_10"] for row in rows])), 2),
        "R@10_light": round(float(100 * np.mean([row["recall_10_light"] for row in rows])), 2),
        "R@K": round(float(100 * np.mean([row["recall_k"] for row in rows])), 2),
    }
    return ranking, rows, summary


def run(args: argparse.Namespace) -> None:
    paths = input_paths(args)
    out = RESULTS / args.tag
    inputs = load_inputs(paths, args.limit)
    reader = getattr(args, "reader", DEFAULT_READER)  # `run.py all` has no --reader
    if reader == "vision":
        inputs.images = PageImages(paths["benchmark"])
    cache = llm.Cache(online=args.online)

    # block 2: accurate retrieval
    scores = visual_retriever.Scores(paths["evie_vectors"])
    ranking, accurate_rows, accurate_summary = accurate_stage(inputs, scores)
    write_jsonl(out / "accurate.jsonl", accurate_rows)

    # block 3: adaptive QA (round 1 on ranks 1-window; then, while a part has no evidence page, the scores of the pages
    # read move by their label and the reader reads the `window` best scores)
    window = getattr(args, "window", None) or window_for(reader)  # `run.py all` has no --window
    results = decision.adaptive_qa(inputs, ranking, cache, args.workers, score_update.ScoreUpdate(scores), window)
    write_jsonl(out / "answers.jsonl", [{"qid": qid, **result} for qid, result in results.items()])

    rows = report.question_rows(inputs, results)
    write_jsonl(out / "rows.jsonl", rows)
    live_cost = sum(round_result["cost"] for result in results.values() for round_result in result["rounds"])
    summary = report.summarize(rows, accurate_summary, live_cost, reader, window)
    write_json(out / "summary.json", summary, ensure_ascii=True)
    text = report.render(summary)
    (out / "report.md").write_text(text, encoding="utf-8")
    print(text, end="")

    if args.export_bundle:
        print(f"bundle: {cache.export()} LLM replies")
