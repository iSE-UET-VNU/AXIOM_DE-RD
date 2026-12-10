"""AXIOM pipeline: 1 data discovery -> 2 accurate retrieval -> 3 adaptive decision.

From the repo root:
  python research/pipeline/run.py pages extract            # block 1 prepare data: pdf-inspector page text
  python research/pipeline/run.py pages export-ocr         #   pages that need OCR -> zip for PP-OCRv5 (outside the repo)
  python research/pipeline/run.py pages merge-ocr --results <zip>   #   PP-OCRv5 text -> pages_ocr_ppocr.jsonl
  python research/pipeline/run.py kdl                      # block 3 parsing: KDL page text (vLLM server, Python 3.11+)
  python research/pipeline/run.py discovery [--live]       # block 1 -> data_discovery/outputs/
  python research/pipeline/run.py check                    # inputs of blocks 2 and 3 present? sizes and sha256
  python research/pipeline/run.py answer [--online]        # blocks 2 and 3 -> results/<tag>/
  python research/pipeline/run.py feedback-check [--online]  # round 1 only: which update of the scores finds the gold?
  python research/pipeline/run.py all [--online]           # block 1, then blocks 2 and 3 (--online also means --live)
Without --live / --online every model call is replayed from the caches; a missing entry stops the run.
See README.md.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.pipeline import answer, feedback_check
from research.pipeline.adaptive_decision.parsing import kdl_pages
from research.pipeline.common.benchmark import DEFAULT_BENCHMARK
from research.pipeline.data_discovery import run as discovery
from research.pipeline.data_discovery.light_preparation import page_text


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    pages = commands.add_parser("pages", help="block 1 prepare data: page text of the benchmark PDFs")
    pages.add_argument("step", choices=("extract", "export-ocr", "merge-ocr"))
    pages.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK, help="folder with documents.jsonl + PDFs")
    pages.add_argument("--limit-docs", type=int, default=0, help="extract: first N documents only (smoke test)")
    pages.add_argument("--results", type=Path, help="merge-ocr: PP-OCRv5 results zip")
    kdl_pages.add_arguments(commands.add_parser("kdl", help="block 3 parsing: KDL page text of the benchmark PDFs"))
    discovery.add_arguments(commands.add_parser("discovery", help="block 1: data discovery"))
    answer.add_input_arguments(commands.add_parser("check", help="inputs of blocks 2 and 3"))
    answer.add_arguments(commands.add_parser("answer", help="blocks 2 and 3: accurate retrieval + adaptive decision"))
    answer.add_arguments(
        commands.add_parser("feedback-check", help="round 1 only: key gold that each score update brings in")
    )
    everything = commands.add_parser("all", help="block 1, then blocks 2 and 3")
    discovery.add_arguments(everything)
    everything.add_argument("--tag", default="reference")
    everything.add_argument("--online", action="store_true", help="live calls in every block (paid)")
    everything.add_argument("--limit", type=int, help="first N questions only in blocks 2 and 3 (smoke test)")
    everything.add_argument("--export-bundle", action="store_true", help=argparse.SUPPRESS)
    for name in answer.INPUTS:
        if name != "pages":  # from discovery.add_arguments: the same file as block 1
            everything.set_defaults(**{name: None})
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "pages":
        if args.step == "extract":
            page_text.extract(args.benchmark, args.limit_docs)
        elif args.step == "export-ocr":
            page_text.export_ocr_pages(args.benchmark)
        elif args.results is None:
            raise SystemExit("merge-ocr needs --results <PP-OCRv5 results zip>")
        else:
            page_text.merge_ocr(args.benchmark, args.results)
    elif args.command == "kdl":
        kdl_pages.run(args)
    elif args.command == "discovery":
        discovery.run(args)
    elif args.command == "check":
        answer.check(args)
    elif args.command == "answer":
        answer.run(args)
    elif args.command == "feedback-check":
        feedback_check.run(args)
    else:
        args.live = args.live or args.online
        discovery.run(args)
        answer.run(args)


if __name__ == "__main__":
    main()
