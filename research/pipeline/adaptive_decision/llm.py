"""LLM calls through OpenRouter with a pinned provider, the reply cache and the reply parsers.

Cache keys (same scheme as research/query_preparation/e2e_qa.py, so earlier runs are reused):
  reader: sha256(f"{model}|{provider}|{reasoning}|{max_tokens}\\n{prompt}")  (reasoning = Python repr of the dict);
          vision reader: the same with "|json" after max_tokens (JSON mode), the prompt with "<image sha256=...>" for
          each page image
  judge:  sha256(f"{model}|{provider}\\n{prompt}")
Lookup order: cache/llm/<kind>/<key>.json (written by online runs), then cache_bundle/llm_cache.jsonl.gz (every call of
the reference run). Offline mode never calls the API: a missing entry stops the run, naming the stage, question and
kind. Failed calls are never cached.
"""

from __future__ import annotations

import gzip
import json
import re
from pathlib import Path
from time import perf_counter, sleep
from typing import Callable

from research.pipeline.common import openrouter
from research.pipeline.common.files import sha256_text

from .config import JUDGE, LABELS, LLM_ATTEMPTS, LLM_BUNDLE, LLM_CACHE, LLM_TIMEOUT_S, READER, VISION_READER


class NotCached(SystemExit):
    pass


def call(
    model, prompt, max_tokens, provider, reasoning=None, seed=None, json_mode=False, timeout=LLM_TIMEOUT_S
) -> dict:
    """One chat completion, up to 4 attempts (also retried on empty content) -> reply fields, or {"error": ...}.
    prompt: a string, or a list of message content parts (text and images)."""
    key = openrouter.api_key()  # outside the retry loop: a missing key stops the run
    started = perf_counter()
    body = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}],
        "usage": {"include": True},
        "provider": {"order": [provider], "allow_fallbacks": False},
    }
    if reasoning:
        body["reasoning"] = reasoning
    if seed is not None:
        body["seed"] = seed
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    last_error = None
    for attempt in range(LLM_ATTEMPTS):
        if attempt:
            sleep(2**attempt)
        try:
            status, payload = openrouter.post("chat/completions", body, key, timeout)
        except Exception as exc:  # noqa: BLE001  network / JSON errors: retry
            last_error = f"{type(exc).__name__}: {exc}"
            continue
        if status != 200 or payload.get("error"):
            last_error = str(payload.get("error") or payload)[:300]
            continue
        choice = (payload.get("choices") or [{}])[0]
        text = (choice.get("message") or {}).get("content") or ""
        if not text.strip():
            last_error = f"empty content (finish={choice.get('finish_reason')})"
            continue
        usage = payload.get("usage") or {}
        return {
            "text": text.strip(),
            "provider": payload.get("provider"),
            "finish_reason": choice.get("finish_reason"),
            "latency_seconds": perf_counter() - started,
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
            "cost_usd": usage.get("cost"),
        }
    return {"error": last_error, "latency_seconds": perf_counter() - started}


class Cache:
    def __init__(self, online: bool = False):
        self.online = online
        self.used = {}  # (kind, key) -> reply, every entry read or written in this run (for --export-bundle)
        self._bundle = {}  # loaded once here, before any worker thread starts
        if LLM_BUNDLE.exists():
            with gzip.open(LLM_BUNDLE, "rt", encoding="utf-8") as fh:
                for line in fh:
                    row = json.loads(line)
                    self._bundle[(row["kind"], row["key"])] = row["data"]

    def get(self, kind: str, key: str, make_call: Callable[[], dict], what: str) -> dict:
        path = LLM_CACHE / kind / f"{key}.json"
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
        else:
            data = self._bundle.get((kind, key))
        if data is not None and not data.get("error"):
            self.used[(kind, key)] = data
            return {**data, "cache": "hit"}
        if not self.online:
            raise NotCached(
                f"offline: no cached {kind} reply for {what}; rerun with --online (paid) or restore the bundle"
            )
        data = make_call()
        if not data.get("error"):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
            self.used[(kind, key)] = data
        return {**data, "cache": "live"}

    def export(self, path: Path = LLM_BUNDLE) -> int:
        """Rewrite the bundle with the entries of this run only."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(path, "wt", encoding="utf-8") as fh:
            for (kind, key), data in sorted(self.used.items()):
                fh.write(json.dumps({"kind": kind, "key": key, "data": data}, ensure_ascii=False) + "\n")
        return len(self.used)


def live_cost(reply: dict) -> float:
    """Cost paid in this run: 0 for a cache hit."""
    return float(reply.get("cost_usd") or 0) * (reply.get("cache") == "live")


def strip_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()


def _reasoning_key(settings: dict, prompt: str) -> str:
    """Cache key; "|json" after max_tokens only with json_mode, so the keys of the text reader do not change."""
    s = settings
    json_mode = "|json" if s.get("json_mode") else ""
    return sha256_text(f"{s['model']}|{s['provider']}|{s['reasoning']}|{s['max_tokens']}{json_mode}\n{prompt}")


def _reasoning_call(settings: dict, prompt: str) -> dict:
    s = settings
    return call(
        s["model"],
        prompt,
        s["max_tokens"],
        s["provider"],
        s["reasoning"],
        s["seed"],
        json_mode=s.get("json_mode", False),
        timeout=s.get("timeout_s", LLM_TIMEOUT_S),
    )


def read(cache: Cache, prompt: str, what: str) -> dict:
    return cache.get("answers", _reasoning_key(READER, prompt), lambda: _reasoning_call(READER, prompt), what)


def read_images(cache: Cache, content: list[dict], key_text: str, what: str) -> dict:
    """Vision reader: content holds the page images; key_text is the prompt with an image hash for each image."""
    key = _reasoning_key(VISION_READER, key_text)
    return cache.get("answers", key, lambda: _reasoning_call(VISION_READER, content), what)


def judge(cache: Cache, prompt: str, what: str) -> dict:
    key = sha256_text(f"{JUDGE['model']}|{JUDGE['provider']}\n{prompt}")
    return cache.get(
        "judgments",
        key,
        lambda: call(JUDGE["model"], prompt, JUDGE["max_tokens"], JUDGE["provider"], json_mode=True),
        what,
    )


def parse_judge(text: str) -> str:
    """Judge label; anything unreadable counts as Incorrect."""
    try:
        label = str(json.loads(re.sub(r"^```(?:json)?|```$", "", text.strip()))["judgment"]).strip()
    except Exception:  # noqa: BLE001
        match = re.search(r'"judgment"\s*:\s*"([^"]+)"', text)
        label = match.group(1).strip() if match else ""
    return label if label in LABELS else "Incorrect"


def _page_number(value) -> int | None:
    try:
        return int(str(value).strip().strip("[]"))
    except ValueError:
        return None


def _numbers(value) -> list[int]:
    values = value if isinstance(value, list) else [value] if value is not None else []
    return [n for n in map(_page_number, values) if n is not None]


def _json_object(text: str) -> dict | None:
    match = re.search(r"\{.*\}", text, flags=re.S)
    try:
        reply = json.loads(match.group(0)) if match else None
    except json.JSONDecodeError:
        return None
    return reply if isinstance(reply, dict) else None


def _text(value) -> str:
    if isinstance(value, list):
        return "; ".join(str(x) for x in value).strip()
    if isinstance(value, str):
        return value.strip()
    return "" if value is None else json.dumps(value, ensure_ascii=False)


def _items(value) -> list[dict]:
    values = value if isinstance(value, list) else [value]
    return [item for item in values if isinstance(item, dict)]


def parse_reader(text: str) -> dict:
    """Reader reply -> {status, answer, parts [{part, quote, answer, pages}], related} (document numbers as written;
    related without the numbers of any part; quote "" when the reply has none).

    status "parsed", or "unparsed" for a reply that is not a JSON object with an "answer" or "parts": its whole text is
    then the answer, with no part. An empty "answer" is the parts' answers joined."""
    text = strip_think(text)
    reply = _json_object(text)
    if reply is None or not ("answer" in reply or "parts" in reply):
        return {"status": "unparsed", "answer": text, "parts": [], "related": []}
    parts = [
        {
            "part": _text(item.get("part")),
            "quote": _text(item.get("quote")),
            "answer": _text(item.get("answer")),
            "pages": _numbers(item.get("pages")),
        }
        for item in _items(reply.get("parts"))
    ]
    used = {n for part in parts for n in part["pages"]}
    answer = _text(reply.get("answer")) or "; ".join(part["answer"] for part in parts if part["answer"])
    return {
        "status": "parsed",
        "answer": answer,
        "parts": parts,
        "related": [n for n in dict.fromkeys(_numbers(reply.get("related"))) if n not in used],
    }
