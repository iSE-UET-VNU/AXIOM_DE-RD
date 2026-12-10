"""Page images for the vision reader (answer.py --reader vision): a benchmark PDF page rendered to JPEG.

A page id is "<doc_id>#page=<zero-based index>" (common/benchmark.py); the PDF is the document's `path` in
<benchmark>/documents.jsonl. The image's longest side is PAGE_IMAGE_LONG_SIDE pixels. Rendered once, then read from
cache/page_images/<long side>/<doc file>/<page>.jpg (git-ignored), so every run sends the same bytes.
"""

from __future__ import annotations

import threading
from pathlib import Path

from research.pipeline.common.benchmark import documents

from .config import PAGE_IMAGE_LONG_SIDE, PAGE_IMAGE_QUALITY, PAGE_IMAGES

_RENDER_LOCK = threading.Lock()  # PyMuPDF is not thread-safe; the reader calls run in threads


def split_page_id(page: str) -> tuple[str, int]:
    doc_id, _, number = page.rpartition("#page=")
    if not doc_id or not number.isdigit():
        raise ValueError(f"not a page id: {page!r}")
    return doc_id, int(number)


class PageImages:
    def __init__(self, benchmark: Path, folder: Path = PAGE_IMAGES, long_side: int = PAGE_IMAGE_LONG_SIDE):
        self.benchmark = Path(benchmark)
        self.pdf = {doc["doc_id"]: self.benchmark / doc["path"] for doc in documents(self.benchmark)}
        self.folder = Path(folder) / str(long_side)
        self.long_side = long_side

    def path(self, page: str) -> Path | None:
        """JPEG of the page, rendered on first use; None for a page outside the benchmark PDFs."""
        doc_id, index = split_page_id(page)
        pdf = self.pdf.get(doc_id)
        if pdf is None:
            return None
        out = self.folder / pdf.stem / f"{index}.jpg"
        if out.exists():
            return out
        with _RENDER_LOCK:
            if not out.exists():
                out.parent.mkdir(parents=True, exist_ok=True)
                tmp = out.with_suffix(".tmp")
                tmp.write_bytes(self.render(pdf, index))
                tmp.replace(out)
        return out

    def render(self, pdf: Path, index: int) -> bytes:
        import fitz

        with fitz.open(str(pdf)) as document:
            page = document[index]
            zoom = self.long_side / max(page.rect.width, page.rect.height)
            pixmap = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
            return pixmap.tobytes("jpeg", jpg_quality=PAGE_IMAGE_QUALITY)
