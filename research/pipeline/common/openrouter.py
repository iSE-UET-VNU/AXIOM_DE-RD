"""OpenRouter HTTP access: the API key and one request. Retries are left to the callers, whose policies differ."""

from __future__ import annotations

from pathlib import Path

import requests

from research.pipeline.common.env import get_env

API_BASE = "https://openrouter.ai/api/v1"


class MissingApiKey(RuntimeError):
    pass


def api_key(extra_dirs: tuple[Path, ...] = ()) -> str:
    key = get_env("OPENROUTER_API_KEY", extra_dirs)
    if not key:
        raise MissingApiKey("OPENROUTER_API_KEY is not set (environment or .env); it is needed only for live API calls")
    return key


def post(path: str, body: dict, key: str, timeout: float) -> tuple[int, dict]:
    """One POST to `{API_BASE}/{path}` -> (HTTP status, JSON payload). Network and JSON errors are raised."""
    response = requests.post(
        f"{API_BASE}/{path}",
        json=body,
        timeout=timeout,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    return response.status_code, response.json()
