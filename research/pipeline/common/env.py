"""Repository root and environment variables (process environment first, then .env files)."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]


def _read_env_file(path: Path, name: str) -> str:
    for line in path.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.partition("=")
        if sep and key.strip() == name:
            return value.strip().strip("'\"")
    return ""


def get_env(name: str, extra_dirs: tuple[Path, ...] = ()) -> str:
    """Value of `name`: the process environment, else `.env` in each of `extra_dirs`, else `.env` at the repo root."""
    value = os.environ.get(name, "")
    if value:
        return value
    for folder in (*extra_dirs, REPO_ROOT):
        env_file = folder / ".env"
        if env_file.exists():
            value = _read_env_file(env_file, name)
            if value:
                return value
    return ""
