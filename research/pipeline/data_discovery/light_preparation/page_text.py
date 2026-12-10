"""Prepare data: one text per page of the benchmark PDFs (pdf-inspector, then PP-OCRv5 where the text layer is poor).

Three steps, all writing to data/work/ondemand_v2/<fingerprint>/ (common/benchmark.py):

  extract     pdf-inspector text of every page (one region = the whole page) -> light_prep/pages_pdf_inspector.jsonl
  export-ocr  the pages that need OCR, one PDF per page + pages.jsonl -> upload/light_ocr_bundle.zip, the input of the
              PP-OCRv5 run (PP-OCRv5 doc model, done outside this repo; its code is not in git). A page needs OCR when
              it has no text, only "[Image: ...]" placeholders, a pdf-inspector OCR flag, or placeholders with fewer
              than 200 characters of real text (881 of the 5,091 benchmark pages).
  merge-ocr   the PP-OCRv5 results zip (light_ocr_ppocrv5_doc.jsonl, optional light_ocr_boxes_ppocrv5_doc.jsonl):
              real pdf-inspector text (placeholders removed) + PP-OCRv5 text -> light_prep/pages_ocr_ppocr.jsonl

The reported runs read pages_ppocrv5.jsonl (data_discovery/README.md), made on the same benchmark (fingerprint
ef7f11811803): 881 OCRed pages, all of them with PP-OCRv5 text (provenance/original_run_timings.json). That run also
ran Tesseract on those pages first; PP-OCRv5 replaced all of its text, so it is not used any more.

Needs pdf-inspector (>=0.2.6,<0.3) and PyMuPDF.
"""

from __future__ import annotations

import json
import re
import statistics
import zipfile
from importlib import import_module
from pathlib import Path
from time import perf_counter

from research.pipeline.common.benchmark import documents, page_id, work_dir
from research.pipeline.common.files import read_jsonl, write_jsonl
from research.pipeline.common.timings import Timings

from ..text import IMAGE_PLACEHOLDER, real_text

SPARSE_CHARS = 200  # placeholders + fewer real characters than this -> OCR
OCR_ENGINE = "ppocrv5_doc"

INSPECTOR_FILE = "pages_pdf_inspector.jsonl"
MERGED_FILE = "pages_ocr_ppocr.jsonl"
_IMAGE_ONLY = re.compile(r"^(\[Image:[^\]]*\]\s*)+$")


def is_uninformative(text: str) -> bool:
    stripped = text.strip()
    return not stripped or bool(_IMAGE_ONLY.fullmatch(stripped))


def mostly_image(text: str) -> bool:
    return bool(IMAGE_PLACEHOLDER.search(text)) and len(real_text(text)) < SPARSE_CHARS


def wants_ocr(row: dict) -> bool:
    return is_uninformative(row["text"]) or row["needs_ocr"] or mostly_image(row["text"])


def weak_text(row: dict, min_confidence: float) -> bool:
    """The page has no usable text even after OCR: block 3 reads it with KDL.

    OCRed page (merged row): its OCR found no word, or its mean line confidence (0-100) is below min_confidence.
    Other page: it needed OCR and got none (pdf-inspector row, or no PP-OCRv5 result)."""
    if row.get("ocr_applied"):
        return not row.get("ocr_word_count") or float(row.get("ocr_mean_confidence") or 0.0) < min_confidence
    return wants_ocr({"text": str(row.get("text") or ""), "needs_ocr": bool(row.get("needs_ocr"))})


# ----------------------------------------------------------------------------- extract
def inspect_pdf(path: Path) -> tuple[list[dict], str]:
    """pdf-inspector text of every page -> ([{page_index, text, needs_ocr}], pdf_type)."""
    import fitz

    api = import_module("pdf_inspector")
    classification = api.classify_pdf(str(path))
    with fitz.open(str(path)) as pdf:
        dims = [(float(p.rect.width), float(p.rect.height)) for p in pdf]
    count = min(int(classification.page_count), len(dims))
    if count <= 0:
        return [], str(classification.pdf_type)
    requests = [(i, [[0.0, 0.0, w, h]]) for i, (w, h) in enumerate(dims[:count])]
    results = api.extract_text_in_regions(str(path), requests)
    if len(results) != len(requests):
        raise ValueError("pdf-inspector returned a different number of pages than requested")
    needing = {int(p) for p in classification.pages_needing_ocr}
    pages = []
    for i, result in enumerate(results):
        region = result.regions[0] if result.regions else None
        pages.append(
            {
                "page_index": i,
                "text": str(region.text or "").strip() if region else "",
                "needs_ocr": bool(region.needs_ocr) if region else i in needing,
            }
        )
    return pages, str(classification.pdf_type)


def page_row(doc: dict, page_index: int, text: str, **fields) -> dict:
    row = {
        "page_id": page_id(doc["doc_id"], page_index),
        "doc_id": doc["doc_id"],
        "source": doc["source"],
        "source_path": doc["metadata"].get("source_path", ""),
        "relative_path": doc["path"],
        "page_index": page_index,
        "page_number": page_index + 1,
        "text": text,
        "visual_only": is_uninformative(text),
        "needs_ocr": False,
        "parse_status": "ok",
        "parse_error": None,
        "pdf_type": None,
        "text_source": "empty" if is_uninformative(text) else "pdf_inspector",
        "ocr_applied": False,
        "ocr_word_count": 0,
        "ocr_mean_confidence": 0.0,
        "ocr_render_seconds": 0.0,
        "ocr_seconds": 0.0,
        "ocr_error": None,
    }
    row.update(fields)
    return row


def inspect_all(benchmark: Path, timings: Timings, limit_docs: int = 0) -> list[dict]:
    """pdf-inspector rows of every page; a PDF that fails gives empty rows with parse_status "error"."""
    rows = []
    docs = documents(benchmark)
    for doc in docs[:limit_docs] if limit_docs else docs:
        started = perf_counter()
        expected = doc["metadata"]["page_count"]
        try:
            pages, pdf_type = inspect_pdf(benchmark / doc["path"])
        except Exception as error:  # noqa: BLE001 - a PDF that fails gives empty rows, the run goes on
            failed = f"{type(error).__name__}: {error}"
            rows.extend(page_row(doc, p, "", parse_status="error", parse_error=failed) for p in range(expected))
            timings.record(
                "pdf_inspector_parse", "page", expected, perf_counter() - started, doc_id=doc["doc_id"], failed=True
            )
            continue
        if len(pages) != expected:
            raise ValueError(f"{doc['doc_id']}: parsed {len(pages)} pages, manifest says {expected}")
        rows.extend(
            page_row(doc, p["page_index"], p["text"], needs_ocr=p["needs_ocr"], pdf_type=pdf_type) for p in pages
        )
        timings.record("pdf_inspector_parse", "page", len(pages), perf_counter() - started, doc_id=doc["doc_id"])
    return rows


def extract(benchmark: Path, limit_docs: int = 0) -> Path:
    """pdf-inspector text of every page -> light_prep/pages_pdf_inspector.jsonl."""
    out = work_dir(benchmark, "light_prep")
    rows = inspect_all(benchmark, Timings(out / "timings.jsonl", stage_group="light_prep"), limit_docs)
    write_jsonl(out / INSPECTOR_FILE, rows)
    print(f"{len(rows)} pages, {sum(map(wants_ocr, rows))} need OCR -> {out / INSPECTOR_FILE}")
    return out / INSPECTOR_FILE


# ----------------------------------------------------------------------------- export-ocr
def export_ocr_pages(benchmark: Path) -> Path:
    """Pages that need OCR, one PDF each, + pages.jsonl -> upload/light_ocr_bundle.zip (input of the PP-OCRv5 run)."""
    import fitz

    rows = [r for r in read_jsonl(work_dir(benchmark, "light_prep") / INSPECTOR_FILE) if wants_ocr(r)]
    path_of = {d["doc_id"]: benchmark / d["path"] for d in documents(benchmark)}
    out = work_dir(benchmark, "upload") / "light_ocr_bundle.zip"
    out.unlink(missing_ok=True)
    manifest = []
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for r in rows:
            name = f"pages/{r['doc_id'].replace('::', '__')}__p{r['page_index']}.pdf"
            with fitz.open(path_of[r["doc_id"]]) as src, fitz.open() as one:
                one.insert_pdf(src, from_page=r["page_index"], to_page=r["page_index"])
                zf.writestr(name, one.tobytes())
            manifest.append(
                {
                    "unit": r["page_id"],
                    "doc_id": r["doc_id"],
                    "source": r["source"],
                    "page_index": r["page_index"],
                    "file": name,
                }
            )
        zf.writestr("pages.jsonl", "".join(json.dumps(m, ensure_ascii=False) + "\n" for m in manifest))
    print(f"{len(manifest)} pages -> {out}")
    return out


# ----------------------------------------------------------------------------- merge-ocr
def read_ocr_results(path: Path) -> tuple[dict, dict]:
    """PP-OCRv5 results zip -> (unit -> {text, seconds, error}, unit -> recognised lines with a score)."""
    with zipfile.ZipFile(path) as zf:
        names = set(zf.namelist())
        lines = zf.open(f"light_ocr_{OCR_ENGINE}.jsonl").read().decode().splitlines()
        texts = {r["unit"]: r for r in map(json.loads, lines)}
        boxes = {}
        source = f"light_ocr_boxes_{OCR_ENGINE}.jsonl"
        if source in names:
            boxes = {r["unit"]: r["lines"] for r in map(json.loads, zf.open(source).read().decode().splitlines())}
    return texts, boxes


def merge_ocr(benchmark: Path, results: Path) -> Path:
    """pdf-inspector text + PP-OCRv5 text on the pages that need OCR -> light_prep/pages_ocr_ppocr.jsonl."""
    out = work_dir(benchmark, "light_prep")
    texts, boxes = read_ocr_results(results)
    rows, replaced, emptied, missing = [], 0, 0, 0
    for row in read_jsonl(out / INSPECTOR_FILE):
        row = dict(row)
        new = texts.get(row["page_id"]) if wants_ocr(row) else None
        missing += wants_ocr(row) and new is None
        if new is not None:
            kept = real_text(row["text"])
            text = (kept + "\n" + new["text"]).strip()
            lines = boxes.get(row["page_id"], [])
            confidence = round(100 * statistics.mean([line["score"] for line in lines]), 2) if lines else 0.0
            row.update(
                text=text,
                visual_only=not text.strip(),
                text_source=("pdf_inspector+" if kept else "") + OCR_ENGINE,
                ocr_applied=True,
                ocr_word_count=len(new["text"].split()),
                ocr_mean_confidence=confidence,
                ocr_seconds=new["seconds"],
                ocr_render_seconds=0.0,
                ocr_error=new.get("error"),
            )
            replaced += 1
            emptied += not text.strip()
        rows.append(row)
    write_jsonl(out / MERGED_FILE, rows)
    print(f"{replaced} pages with {OCR_ENGINE} text, {emptied} of them empty -> {out / MERGED_FILE}")
    if missing:
        print(f"WARNING: {missing} pages need OCR but have no {OCR_ENGINE} result; they keep the pdf-inspector text")
    return out / MERGED_FILE
