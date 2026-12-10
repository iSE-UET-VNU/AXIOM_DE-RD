"""Paths, pinned model settings and fixed parameters of the adaptive decision block."""

from __future__ import annotations

from pathlib import Path

HERE = Path(__file__).resolve().parent
PROMPTS = HERE / "prompts"

# KDL parse of the 5,091 pages (not in git), relative to the repo root.
DEFAULT_KDL = "data/work/Cached-Ondemand-Eval/data/work/ondemand_v2/ef7f11811803/kdl/kdl_pages.jsonl"

# LLM reply caches: cache/ is written by --online runs (git-ignored);
# cache_bundle/ holds every call of the reference run.
LLM_CACHE = HERE / "cache/llm"
LLM_BUNDLE = HERE / "cache_bundle/llm_cache.jsonl.gz"

# Pinned LLM settings: temperature 0 everywhere, seed 0 for the reader, no provider fallback.
READER = {
    "model": "qwen/qwen3-32b",
    "provider": "DeepInfra",
    "reasoning": {"effort": "high"},
    "max_tokens": 8192,
    "seed": 0,
}
# Vision reader (answer.py --reader vision): the same prompt, the page images of the window in place of their text.
# Qwen4-35B-A3B (MoE, 3B active, open weights, Apache-2.0) through Alibaba, the model's maker: $0.06 / $0.36 per M
# tokens (OpenRouter, 2026-12-09); seed, JSON and reasoning supported.
# max_tokens (reasoning + reply) = Alibaba's own limit for this model (131,072, OpenRouter endpoints, 2026-12-09), so
# the reply is never cut: with 8,192 (the text reader's value) 9 of 214 round-1 replies ran out in their reasoning.
# json_mode: response_format json_object (in the cache key), after 2 of 214 round-1 replies were not valid JSON (a stray
# quote, an extra brace). timeout_s: seconds to wait for a reply (the call waits for the whole reply); the default
# LLM_TIMEOUT_S = 300 is about 20k tokens at the ~66 tokens/s measured, below max_tokens.
VISION_READER = {
    "model": "qwen/qwen4-35b-a3b",
    "provider": "Alibaba",
    "reasoning": {"effort": "high"},
    "max_tokens": 131072,
    "seed": 0,
    "json_mode": True,
    "timeout_s": 900,
}
# Pages per round of the vision reader (the text reader keeps decision.WINDOW = 10). Round 1, 214 questions: Correct
# 133 (10 pages), 154 (20), 152 (30); chosen after looking at these questions: exploratory (PROVENANCE.md 2026-12-09).
VISION_WINDOW = 20
# Page images (page_images.py): JPEG, longest side in pixels (about 1,000-1,500 image tokens a page), quality 0-100.
PAGE_IMAGE_LONG_SIDE = 1280
PAGE_IMAGE_QUALITY = 85
PAGE_IMAGES = HERE / "cache/page_images"
# GPT-6 Luna is a reasoning model: it takes no temperature (OpenRouter drops it), and max_tokens covers its reasoning
# (about 120-250 tokens per judgment in a probe).
JUDGE = {"model": "openai/gpt-6-luna", "provider": "OpenAI", "max_tokens": 4000}
LABELS = ("Correct", "Partially Correct", "Incorrect")
LLM_ATTEMPTS = 4
LLM_TIMEOUT_S = 300

# Adaptive QA (decision.py)
# Reader calls per question at most. A guess, not chosen on data: report.py prints, per round, how many questions reach
# it and how many it completes, so that the cap can be lowered when the late rounds do not help.
MAX_ROUNDS = 5
# Characters of page text in the window of a round after the first: a new page that would pass it is skipped. About
# 15-20k tokens, so prompt + the 8,192-token reply stay within Qwen3-32B's native 32,768-token context.
ROUND_CHARS = 60_000
