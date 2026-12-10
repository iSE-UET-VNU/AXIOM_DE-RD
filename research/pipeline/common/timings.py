"""Append-only timings.jsonl: one row per timed step."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path


class Timings:
    def __init__(self, path: Path, **context) -> None:
        self.path, self.context = Path(path), context
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, stage: str, unit: str, n: int, seconds: float, **extra) -> None:
        row = {
            "stage": stage,
            "unit": unit,
            "n": n,
            "seconds": round(seconds, 6),
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            **self.context,
            **extra,
        }
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
