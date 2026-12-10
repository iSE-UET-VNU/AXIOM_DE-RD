"""Parsing: KDL-Frontier-Parser-nano page text of every benchmark PDF -> kdl_pages.jsonl (input of block 3).

The parser is the repo's product code, src/ingestion/parsing/ (provider kdl_pdf_inspector: KDL layout, native PDF
text from pdf-inspector for text regions, KDL recognition for the rest; or kdl: KDL for everything). It calls a vLLM
OpenAI-compatible server that serves KDLAI/KDL-Frontier-Parser-nano (--endpoint, --model; see
src/ingestion/parsing/kdl_frontier_engine.py for the vllm serve command). Needs Python 3.11+ and the repo package
dependencies (pip install -e ".[pdf-inspector]").

Writes to data/work/ondemand_v2/<fingerprint>/kdl/ by default:
  kdl_pages.jsonl     one row per manifest page: page_id, doc_id, source, page_index, page_number, text, kdl_status
  kdl_doc_meta.jsonl  one row per document: page count, latency, label counts, routing facts
  kdl_done.json       finished documents (a rerun skips them), kdl_failed.jsonl, raw/ (KDL raw outputs), timings.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import urllib.request
from pathlib import Path
from time import perf_counter

from research.pipeline.common.benchmark import (
    DEFAULT_BENCHMARK,
    documents,
    fingerprint,
    page_id,
    work_dir,
)
from research.pipeline.common.files import read_jsonl
from research.pipeline.common.timings import Timings

PROVIDERS = ("kdl_pdf_inspector", "kdl")
META_KEYS = (
    "page_count",
    "latency_seconds",
    "label_counts",
    "kdl_usage",
    "pdf_type",
    "native_text_regions",
    "kdl_text_fallback_regions",
    "text_routing_fallback_reasons",
    "inference_mode",
)
# Fixed settings of the reported parse (the CLI sets endpoint, model, scheduler and the worker counts)
KDL_SETTINGS = {
    "dpi": 144,
    "continuous_page_queue": True,
    "request_timeout_seconds": 3600,
    "max_retries": 2,
    "layout_max_output_tokens": 6000,
    "text_max_output_tokens": 2048,
    "table_max_output_tokens": 5500,
    "picture_max_output_tokens": 4096,
    "formula_max_output_tokens": 128,
    "save_raw_outputs": True,
}


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK, help="folder with documents.jsonl + PDFs")
    parser.add_argument("--out", type=Path, help="output folder (default data/work/ondemand_v2/<fingerprint>/kdl)")
    parser.add_argument("--provider", choices=PROVIDERS, default="kdl_pdf_inspector")
    parser.add_argument("--limit-docs", type=int, default=0, help="first N documents only (smoke test)")
    parser.add_argument("--endpoint", default=os.environ.get("VLLM_API_BASE", "http://127.0.0.1:8000/v1"))
    parser.add_argument("--model", default=os.environ.get("VLLM_MODEL_NAME", "kdl-frontier-parser-nano"))
    parser.add_argument(
        "--scheduler", choices=("parsebench_document", "global_two_phase"), default="parsebench_document"
    )
    parser.add_argument("--max-workers", type=int, default=16)
    parser.add_argument("--render-processes", type=int, default=8)
    parser.add_argument("--bbox-max-workers", type=int, default=32)
    parser.add_argument("--request-workers", type=int, default=8)
    parser.add_argument("--request-batch-size", type=int, default=1)
    parser.add_argument("--max-model-sequences", type=int, default=32)
    parser.add_argument("--retries", type=int, default=1, help="extra rounds for the documents that failed")


def make_provider(name: str, config: dict):
    from src.ingestion.parsing.kdl import KDLConfig, KDLProvider

    kdl_config = KDLConfig.from_mapping(config)
    if name == "kdl":
        return KDLProvider(kdl_config)
    from src.ingestion.parsing.kdl_pdf_inspector import KdlPdfInspectorProvider

    return KdlPdfInspectorProvider(kdl_config)


def check_server(endpoint: str) -> None:
    """Stop unless the vLLM server answers: without it the parser returns empty pages, recorded as done."""
    try:
        with urllib.request.urlopen(endpoint.rstrip("/") + "/models", timeout=10):
            pass
    except OSError as error:
        raise SystemExit(f"KDL server not reachable at {endpoint} ({error}); start vllm serve first") from error


def safe_id(doc_id: str) -> str:
    return doc_id.replace("::", "__").replace("/", "_")


def load_checkpoint(out: Path) -> set[str]:
    """Finished documents; rows of unfinished documents are dropped from the output files."""
    done_path = out / "kdl_done.json"
    done = set(json.loads(done_path.read_text())["documents"]) if done_path.exists() else set()
    for name in ("kdl_pages.jsonl", "kdl_doc_meta.jsonl"):
        path = out / name
        if path.exists():
            kept = [r for r in read_jsonl(path) if r["doc_id"] in done]
            path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8")
    return done


def run(args: argparse.Namespace) -> None:
    from src.models import DataObject

    bench = args.benchmark
    docs = documents(bench)
    if args.limit_docs:
        docs = docs[: args.limit_docs]
    out = args.out or work_dir(bench, "kdl")
    out.mkdir(parents=True, exist_ok=True)
    raw_dir = out / "raw"
    bundle = fingerprint(bench)
    timings = Timings(
        out / "timings.jsonl",
        stage_group="kdl",
        bundle=bundle,
        provider=args.provider,
        gpu=os.environ.get("KDL_GPU_NAME", "unknown"),
    )
    done = load_checkpoint(out)
    ids = {d["doc_id"] for d in docs}
    todo = [d for d in docs if d["doc_id"] not in done]
    print(f"{len(docs)} documents, {len(done & ids)} already done, {len(todo)} to parse", flush=True)
    if not todo:
        return
    check_server(args.endpoint)

    provider = make_provider(
        args.provider,
        {
            **KDL_SETTINGS,
            "endpoint_url": args.endpoint,
            "model": args.model,
            "max_pages": max(1024, max(d["metadata"]["page_count"] for d in docs)),
            "scheduler": args.scheduler,
            "max_workers": args.max_workers,
            "render_processes": args.render_processes,
            "bbox_max_workers": args.bbox_max_workers,
            "request_workers": args.request_workers,
            "request_batch_size": args.request_batch_size,
            "max_model_sequences": args.max_model_sequences,
            "output_dir": str(raw_dir),
        },
    )

    lock = threading.Lock()
    state = {"finished": len(done & ids), "pages": 0}

    def record_success(doc: dict, parsed) -> None:
        expected = doc["metadata"]["page_count"]
        result = json.loads((raw_dir / safe_id(doc["doc_id"]) / "result.json").read_text(encoding="utf-8"))
        text_of = {int(p["page_number"]) - 1: p.get("content") or "" for p in result.get("markdown_pages") or []}
        rows = [
            {
                "page_id": page_id(doc["doc_id"], p),
                "doc_id": doc["doc_id"],
                "source": doc["source"],
                "page_index": p,
                "page_number": p + 1,
                "text": text_of.get(p, ""),
                "kdl_status": "ok" if text_of.get(p, "").strip() else "empty",
                "provider": args.provider,
            }
            for p in range(expected)
        ]
        meta = {k: parsed.metadata.get(k) for k in META_KEYS}
        meta.update(
            doc_id=doc["doc_id"],
            source=doc["source"],
            expected_pages=expected,
            pages_with_text=sum(r["kdl_status"] == "ok" for r in rows),
            pages_beyond_manifest=sorted(p for p in text_of if p >= expected),
            provider=args.provider,
        )
        with lock:
            with (out / "kdl_pages.jsonl").open("a", encoding="utf-8") as f:
                f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
            with (out / "kdl_doc_meta.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(meta, ensure_ascii=False) + "\n")
            done.add(doc["doc_id"])
            tmp = out / "kdl_done.json.tmp"
            tmp.write_text(json.dumps({"documents": sorted(done), "bundle": bundle}), encoding="utf-8")
            tmp.replace(out / "kdl_done.json")
            state["finished"] += 1
            state["pages"] += expected
            timings.record(
                "kdl_doc",
                "page",
                expected,
                float(meta["latency_seconds"] or 0.0),
                doc_id=doc["doc_id"],
                pages_with_text=meta["pages_with_text"],
            )
            print(
                f"DOC {state['finished']}/{len(docs)} ok {doc['doc_id']} pages={expected} "
                f"with_text={meta['pages_with_text']} latency={meta['latency_seconds']}s",
                flush=True,
            )

    def parse(batch: list[dict]) -> list[tuple[dict, Exception]]:
        failures = []
        pairs = [
            (
                bench / d["path"],
                DataObject(object_id=safe_id(d["doc_id"]), uri=str(bench / d["path"]), metadata={"format": "pdf"}),
            )
            for d in batch
        ]

        def on_complete(index: int, outcome) -> None:
            doc = batch[index]
            if isinstance(outcome, Exception):
                failures.append((doc, outcome))
                print(f"DOC fail {doc['doc_id']}: {type(outcome).__name__}: {str(outcome)[:200]}", flush=True)
            else:
                record_success(doc, outcome)

        provider.parse_files_with_errors(pairs, on_document_complete=on_complete)
        return failures

    started = perf_counter()
    failures = parse(todo)
    for attempt in range(args.retries):
        if not failures:
            break
        print(f"retrying {len(failures)} failed documents ({attempt + 1}/{args.retries})", flush=True)
        failures = parse([d for d, _ in failures])
    timings.record("kdl_corpus_wall", "corpus", state["pages"], perf_counter() - started, docs=len(todo))
    (out / "kdl_failed.jsonl").write_text(
        "".join(
            json.dumps(
                {"doc_id": d["doc_id"], "source": d["source"], "error": f"{type(e).__name__}: {e}"},
                ensure_ascii=False,
            )
            + "\n"
            for d, e in failures
        ),
        encoding="utf-8",
    )
    print(
        f"finished {state['finished']}/{len(docs)} documents in {perf_counter() - started:.0f}s; "
        f"{len(failures)} failed",
        flush=True,
    )
    if failures:
        raise SystemExit(2)
