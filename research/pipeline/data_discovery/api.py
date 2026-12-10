"""OpenRouter embedding calls of data discovery (Qwen3-Embedding-8B), cached on disk.

Embedding cache: cache/embedding_api/<sha256(model + "\\n" + text)>.json.
"""

from __future__ import annotations

import hashlib
import json
import time

import numpy as np

from research.pipeline.common import openrouter

from . import config


def _post_with_retries(path: str, body: dict, key: str, retries: int, timeout: float) -> dict:
    last_error = ""
    for attempt in range(retries):
        if attempt:
            time.sleep(min(2**attempt, 30))
        try:
            status, payload = openrouter.post(path, body, key, timeout)
        except Exception as exc:  # noqa: BLE001  network / JSON error
            last_error = str(exc)
            continue
        if status == 200 and not payload.get("error"):
            return payload
        last_error = str(payload.get("error") or payload)[:300]
    raise RuntimeError(last_error)


def embed(texts: list[str], batch: int = 32) -> np.ndarray:
    """Qwen3-Embedding-8B vectors (float32), cached per text."""
    config.EMBED_CACHE.mkdir(parents=True, exist_ok=True)

    def cache_file(text):
        return config.EMBED_CACHE / (hashlib.sha256((config.EMBED_MODEL + "\n" + text).encode()).hexdigest() + ".json")

    vectors = [None] * len(texts)
    missing = []
    for i, text in enumerate(texts):
        if cache_file(text).exists():
            vectors[i] = json.loads(cache_file(text).read_text())
        else:
            missing.append(i)
    if missing:
        key = openrouter.api_key((config.BUNDLE,))
    for start in range(0, len(missing), batch):
        idx = missing[start : start + batch]
        body = {"model": config.EMBED_MODEL, "input": [texts[i] for i in idx]}
        data = _post_with_retries("embeddings", body, key, retries=4, timeout=180)["data"]
        for i, item in zip(idx, sorted(data, key=lambda d: d["index"])):
            vectors[i] = item["embedding"]
            cache_file(texts[i]).write_text(json.dumps(item["embedding"]))
    return np.asarray(vectors, dtype=np.float32)
