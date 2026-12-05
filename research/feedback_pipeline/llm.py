"""LLM calls through OpenRouter with a pinned provider, and the response cache.

Cache key (same scheme as research/query_preparation/e2e_qa.py, so old runs are reused):
  reader / verifier: sha256(f"{model}|{provider}|{reasoning}|{max_tokens}\\n{prompt}")   (reasoning = Python repr of the dict)
  judge:             sha256(f"{model}|{provider}\\n{prompt}")
Lookup order: cache/llm/<kind>/<key>.json (written by online runs), then the committed bundle
cache_bundle/llm_cache.jsonl.gz (every call of the reference run). Offline mode never calls the API: a missing entry
stops the run with the stage, question and kind. Failed calls are never cached.
"""
import gzip
import hashlib
import json
import os
import re
from pathlib import Path
from time import perf_counter, sleep

import requests

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
API_URL = "https://openrouter.ai/api/v1/chat/completions"
CACHE_DIR = HERE / "cache/llm"
BUNDLE = HERE / "cache_bundle/llm_cache.jsonl.gz"
LABELS = ("Correct", "Partially Correct", "Incorrect")

# pinned settings (temperature 0 everywhere; seed 0 for reader and verifier)
READER = {"model": "qwen/qwen3-32b", "provider": "DeepInfra", "reasoning": {"effort": "high"}, "max_tokens": 8192, "seed": 0}
VERIFIER = {"model": "deepseek/deepseek-v4-flash", "provider": "DeepInfra", "reasoning": {"effort": "high"}, "max_tokens": 8192, "seed": 0}
JUDGE = {"model": "openai/gpt-4o-mini", "provider": "OpenAI", "max_tokens": 900}


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def api_key():
    if os.environ.get("OPENROUTER_API_KEY"):
        return os.environ["OPENROUTER_API_KEY"]
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            k, sep, v = line.partition("=")
            if sep and k.strip() == "OPENROUTER_API_KEY" and v.strip().strip("'\""):
                return v.strip().strip("'\"")
    raise SystemExit("OPENROUTER_API_KEY is not set (environment or repo .env); needed only with --online")


def call(model, prompt, max_tokens, provider, reasoning=None, seed=None, json_mode=False):
    """One chat completion; temperature 0, the given provider only (no fallback). Returns text + usage, or an error."""
    started = perf_counter()
    body = {"model": model, "temperature": 0.0, "max_tokens": max_tokens, "messages": [{"role": "user", "content": prompt}],
            "usage": {"include": True}, "provider": {"order": [provider], "allow_fallbacks": False}}
    if reasoning:
        body["reasoning"] = reasoning
    if seed is not None:
        body["seed"] = seed
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    last = None
    for attempt in range(4):
        if attempt:
            sleep(2 ** attempt)
        try:
            resp = requests.post(API_URL, timeout=300, json=body,
                                 headers={"Authorization": f"Bearer {api_key()}", "Content-Type": "application/json"})
            payload = resp.json()
            if resp.status_code != 200 or payload.get("error"):
                last = str(payload.get("error") or payload)[:300]
                continue
            choice = (payload.get("choices") or [{}])[0]
            text = (choice.get("message") or {}).get("content") or ""
            if not text.strip():
                last = f"empty content (finish={choice.get('finish_reason')})"
                continue
            usage = payload.get("usage") or {}
            return {"text": text.strip(), "provider": payload.get("provider"), "finish_reason": choice.get("finish_reason"),
                    "latency_seconds": perf_counter() - started, "prompt_tokens": usage.get("prompt_tokens"),
                    "completion_tokens": usage.get("completion_tokens"),
                    "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                    "cost_usd": usage.get("cost")}
        except Exception as exc:  # network / JSON errors: retry
            last = f"{type(exc).__name__}: {exc}"
    return {"error": last, "latency_seconds": perf_counter() - started}


class Cache:
    def __init__(self, online=False, legacy_dir=None):
        self.online, self.legacy = online, Path(legacy_dir) if legacy_dir else None
        self.used = {}   # (kind, key) -> data, every entry read or written in this run (bundle export)
        self._bundle = {}   # loaded once here, before any worker thread starts
        if BUNDLE.exists():
            with gzip.open(BUNDLE, "rt", encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    self._bundle[(r["kind"], r["key"])] = r["data"]

    def bundle(self):
        return self._bundle

    def get(self, kind, key, fn, what):
        path = CACHE_DIR / kind / f"{key}.json"
        data = None
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
        elif (kind, key) in self.bundle():
            data = self.bundle()[(kind, key)]
        elif self.legacy and (self.legacy / kind / f"{key}.json").exists():   # maintainer only: import from the research cache
            data = json.loads((self.legacy / kind / f"{key}.json").read_text(encoding="utf-8"))
        if data is not None and not data.get("error"):
            self.used[(kind, key)] = data
            return {**data, "cache": "hit"}
        if not self.online:
            raise SystemExit(f"offline: no cached {kind} reply for {what}; rerun with --online (paid) or restore the bundle")
        data = fn()
        if not data.get("error"):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
            self.used[(kind, key)] = data
        return {**data, "cache": "live"}

    def export(self, path=BUNDLE):
        path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(path, "wt", encoding="utf-8") as f:
            for (kind, key), data in sorted(self.used.items()):
                f.write(json.dumps({"kind": kind, "key": key, "data": data}, ensure_ascii=False) + "\n")
        return len(self.used)


def cost(res):
    return float(res.get("cost_usd") or 0) * (res.get("cache") == "live")


def strip_think(text):
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()


def read(cache, prompt, what):
    s = READER
    key = sha(f"{s['model']}|{s['provider']}|{s['reasoning']}|{s['max_tokens']}\n{prompt}")
    return cache.get("answers", key, lambda: call(s["model"], prompt, s["max_tokens"], s["provider"], s["reasoning"], s["seed"]), what)


def verify(cache, prompt, what):
    s = VERIFIER
    key = sha(f"{s['model']}|{s['provider']}|{s['reasoning']}|{s['max_tokens']}\n{prompt}")
    return cache.get("verifier", key, lambda: call(s["model"], prompt, s["max_tokens"], s["provider"], s["reasoning"], s["seed"]), what)


def judge(cache, prompt, what):
    s = JUDGE
    key = sha(f"{s['model']}|{s['provider']}\n{prompt}")
    return cache.get("judgments", key, lambda: call(s["model"], prompt, s["max_tokens"], s["provider"], json_mode=True), what)


def parse_judge(text):
    try:
        label = str(json.loads(re.sub(r"^```(?:json)?|```$", "", text.strip()))["judgment"]).strip()
    except Exception:
        m = re.search(r'"judgment"\s*:\s*"([^"]+)"', text)
        label = m.group(1).strip() if m else ""
    return label if label in LABELS else "Incorrect"
