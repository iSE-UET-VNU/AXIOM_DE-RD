"""Light preparation of the corpus: page text and page vectors.

- Page text: pages_ppocrv5.jsonl (pdf-inspector text, PP-OCRv5 for scanned pages), made beforehand by page_text.py
  (run.py pages ...) and read here. real_text() removes the "[Image: ...]" placeholders.
- Page vectors: Qwen3-Embedding-8B, one vector per page (page text clipped to 6,000 cl100k tokens), 5,091 x 4096,
  rows in cache/vectors_meta.json page_ids order. --live re-embeds the pages only when no vector file is found.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from research.pipeline.common.files import read_jsonl

from .. import api, config
from ..text import real_text


@dataclass
class Corpus:
    page_ids: list[str]
    texts: list[str]
    files: list[str]
    page_file: np.ndarray  # index into files, per page
    vectors: np.ndarray  # L2-normalised, rows aligned with page_ids
    timing: dict


def normalize_rows(vectors: np.ndarray) -> np.ndarray:
    return vectors / (np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-9)


def _embed_pages(texts: list[str]) -> np.ndarray:
    import tiktoken

    encoding = tiktoken.get_encoding("cl100k_base")
    clipped = [encoding.decode(encoding.encode(text)[: config.PAGE_TOKEN_LIMIT]) for text in texts]
    non_empty = [i for i, text in enumerate(clipped) if text.strip()]
    vectors = np.zeros((len(texts), config.EMBED_DIM), np.float32)  # empty pages keep a zero vector
    vectors[non_empty] = api.embed([clipped[i] for i in non_empty])
    np.save(config.LOCAL_PAGE_VECTORS_FILE, vectors)
    return vectors


def prepare_data(pages_file: Path, page_vectors_file: Path, live: bool = False) -> Corpus:
    started = time.perf_counter()
    if not pages_file.exists():
        raise FileNotFoundError(f"page text not found: {pages_file} (pass --pages or set DD_PAGES; see README)")
    rows = read_jsonl(pages_file)
    page_ids = [row["page_id"] for row in rows]
    meta = json.loads(config.VECTOR_META_FILE.read_text())
    if page_ids != meta["page_ids"]:
        raise ValueError("page file is not the 5,091-page corpus of this bundle (order or ids differ)")
    texts = [real_text(str(row.get("text") or "")) for row in rows]
    page_docs = [page_id.split("#", 1)[0] for page_id in page_ids]
    files = sorted(set(page_docs))
    file_index = {doc: i for i, doc in enumerate(files)}
    loaded = time.perf_counter()

    found = next((p for p in (config.LOCAL_PAGE_VECTORS_FILE, page_vectors_file) if p.exists()), None)
    if found is not None:
        vectors = np.load(found)  # rows follow vectors_meta.json page_ids, checked above
        if vectors.shape != (len(page_ids), config.EMBED_DIM):
            raise ValueError(f"unexpected page-vector shape {vectors.shape}")
        vector_source = "cache"
    elif live:
        vectors = _embed_pages(texts)
        vector_source = "api"
    else:
        raise FileNotFoundError(
            f"page vectors not found: {page_vectors_file} (pass --page-vectors / DD_PAGE_VECTORS, "
            "or --live to re-embed the corpus with Qwen3-Embedding-8B)"
        )
    vectors = normalize_rows(vectors)
    timing = {
        "load_pages_s": round(loaded - started, 3),
        f"page_vectors_{vector_source}_s": round(time.perf_counter() - loaded, 3),
    }
    page_file = np.array([file_index[doc] for doc in page_docs])
    return Corpus(page_ids, texts, files, page_file, vectors, timing)
