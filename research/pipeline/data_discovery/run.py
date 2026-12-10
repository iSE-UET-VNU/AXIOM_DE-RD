"""Block 1 - data discovery: light preparation -> light retrieval -> adaptive selection.

Run through research/pipeline/run.py (subcommand `discovery`). Writes outputs/ (see README.md) and prints a per-stage
summary with timings.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

from research.pipeline.common.files import write_json, write_jsonl

from . import adaptive_selection, benchmark, config, light_retrieval
from .light_preparation import prepare_data

CHECK_TOLERANCE = 0.011


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--live", action="store_true", help="allow API calls for cache misses (embeddings)")
    parser.add_argument("--no-ablations", action="store_true", help="skip the ablation rows of metrics.json")
    parser.add_argument(
        "--pages", type=Path, default=config.DEFAULT_PAGES_FILE, help="pages_ppocrv5.jsonl (5,091 pages)"
    )
    parser.add_argument(
        "--page-vectors", type=Path, default=config.DEFAULT_PAGE_VECTORS_FILE, help="dense_qwen8b_ppocr_pages.npy"
    )


def handoff_rows(questions: dict[str, str], light: list[dict], adaptive: list[dict]) -> list[dict]:
    """outputs/data_discovery_output.jsonl: what accurate retrieval reads, one row per question."""
    k_by_qid = {row["qid"]: row for row in adaptive}
    rows = []
    for light_row in light:
        qid = light_row["qid"]
        k_row = k_by_qid[qid]
        rows.append(
            {
                "qid": qid,
                "source": qid.split("::")[0],
                "query": questions[qid],
                "selected_files": light_row["selected_files"],
                "k": k_row["k"],
                "k_final_model": k_row["k_final_model"],
                "selected_pages": light_row["ranked_pages"][: k_row["k"]],
                "top100": [{"page_id": p, "score": s} for p, s in zip(light_row["ranked_pages"], light_row["scores"])],
            }
        )
    return rows


def reproduction_check(light_all: dict, adaptive_all: dict) -> tuple[dict, str]:
    """Compare with expected.json (written by hand after a reference run), if there is one."""
    if not config.EXPECTED_FILE.exists():
        return {}, "no expected.json"
    expected = json.loads(config.EXPECTED_FILE.read_text(encoding="utf-8"))
    got = {f"light_retrieval {k}": light_all[k] for k in expected["light_retrieval"]}
    got.update({f"adaptive {k}": adaptive_all[k] for k in expected["adaptive"]})
    wanted = {f"light_retrieval {k}": v for k, v in expected["light_retrieval"].items()}
    wanted.update({f"adaptive {k}": v for k, v in expected["adaptive"].items()})
    rows = {
        name: {"got": got[name], "expected": wanted[name], "ok": abs(got[name] - wanted[name]) <= CHECK_TOLERANCE}
        for name in wanted
    }
    different = [name for name, row in rows.items() if not row["ok"]]
    if different:
        return rows, "DIFFERENT: " + ", ".join(different)
    return rows, f"OK, all {len(rows)} numbers match"


def print_summary(timings: dict, light_metrics: dict, adaptive_metrics: dict, check_message: str, run_name: str):
    print("\n== 1. light preparation")
    print("  ", timings["1_light_preparation"])
    print("== 2. light retrieval (chosen)")
    for source, values in light_metrics[light_retrieval.CHOSEN].items():
        print(f"   {source:17s}", " ".join(f"{k}={v}" for k, v in values.items()))
    print("  ", timings["2_light_retrieval"])
    print("== 3. adaptive retrieval (nested OOF)")
    for source, values in adaptive_metrics[adaptive_selection.ADAPTIVE].items():
        print(f"   {source:17s}", " ".join(f"{k}={v}" for k, v in values.items()))
    print("  ", timings["3_adaptive_retrieval"])
    print(f"\nreproduction check ({run_name}): {check_message}")
    print("total wall", timings["total_wall_s"], "s | outputs in", config.OUTPUTS)


def run(args: argparse.Namespace) -> None:
    excluded = benchmark.load_excluded()
    timings = {
        "environment": {
            "python": platform.python_version(),
            "machine": platform.machine(),
            "mode": "live" if args.live else "replay",
        }
    }
    all_started = time.perf_counter()

    # ---------------- stage 1: light preparation (corpus)
    started = time.perf_counter()
    corpus = prepare_data.prepare_data(args.pages, args.page_vectors, args.live)
    timings["1_light_preparation"] = {**corpus.timing, "wall_s": round(time.perf_counter() - started, 3)}

    all_queries = benchmark.load_queries()
    questions = {qid: all_queries[qid] for qid in sorted(all_queries) if qid not in excluded}
    qrels = {qid: gold for qid, gold in benchmark.load_qrels().items() if qid not in excluded}
    n_questions = config.N_BENCHMARK_QUESTIONS - len(excluded)
    if len(questions) != n_questions or set(qrels) != set(questions):
        raise ValueError(f"expected {n_questions} questions, each with qrels")

    # ---------------- stage 2: light retrieval (question vectors, then scoring)
    started = time.perf_counter()
    vectors, vector_source = light_retrieval.query_vectors(all_queries, args.live)
    vectors_s = time.perf_counter() - started
    light, light_metrics, light_timing = light_retrieval.run(
        corpus, questions, vectors, qrels, ablations=not args.no_ablations
    )
    timings["2_light_retrieval"] = {
        f"query_vectors_{vector_source}_s": round(vectors_s, 3),
        **light_timing,
        "wall_s_including_ablations": round(time.perf_counter() - started, 3),
    }
    write_jsonl(config.OUTPUTS / "light_retrieval_top100.jsonl", light)

    # ---------------- stage 3: adaptive retrieval
    started = time.perf_counter()
    adaptive, adaptive_metrics, adaptive_timing, final_model, deployment = adaptive_selection.run(light, qrels)
    timings["3_adaptive_retrieval"] = {**adaptive_timing, "wall_s": round(time.perf_counter() - started, 3)}
    write_jsonl(config.OUTPUTS / "adaptive_k.jsonl", adaptive)
    final_model.save_model(str(config.OUTPUTS / "adaptive_model.json"))
    write_json(config.OUTPUTS / "adaptive_calibration.json", deployment)
    timings["total_wall_s"] = round(time.perf_counter() - all_started, 2)

    # ---------------- handoff file for accurate retrieval
    write_jsonl(config.OUTPUTS / "data_discovery_output.jsonl", handoff_rows(questions, light, adaptive))

    # ---------------- metrics, timings, reproduction check
    check_rows, check_message = reproduction_check(
        light_metrics[light_retrieval.CHOSEN]["all"],
        adaptive_metrics[adaptive_selection.ADAPTIVE]["all"],
    )
    metrics = {
        "light_retrieval": light_metrics,
        "adaptive_retrieval": adaptive_metrics,
        "questions": {"n": len(questions), "excluded": sorted(excluded)},
        "reproduction_check": check_rows,
    }
    write_json(config.OUTPUTS / "metrics.json", metrics)
    write_json(config.OUTPUTS / "timings.json", timings)
    run_name = f"{len(questions)} questions"
    print_summary(timings, light_metrics, adaptive_metrics, check_message, run_name)
