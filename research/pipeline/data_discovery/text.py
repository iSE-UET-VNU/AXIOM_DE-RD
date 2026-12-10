"""Page text cleaning."""

from __future__ import annotations

import re

IMAGE_PLACEHOLDER = re.compile(r"\[Image:[^\]]*\]")


def real_text(text: str) -> str:
    """Page text without the "[Image: ...]" placeholders of the extractor."""
    return IMAGE_PLACEHOLDER.sub("", text).strip()
