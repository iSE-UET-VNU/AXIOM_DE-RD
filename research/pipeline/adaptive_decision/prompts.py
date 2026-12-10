"""Pinned prompts (prompts/*.txt) and the functions that fill them.

answer.txt  every round: the AXIOM QA prompt (ondemand/qa.py ANSWER_PROMPT on origin/adaptive) with a JSON reply in
            place of "Output the answer only." (2026-12-07); since 2026-12-09 parts first, each with a word-for-word
            quote, then the answer written from them: {parts [{part, quote, answer, pages}], answer, related}
judge.txt   GPT-6 Luna judge, 9-field JSON (= gpt4o_mini_structured on origin/adaptive)
Every LLM cache key is a hash of the exact prompt text: editing a file invalidates the cached replies.
"""

from __future__ import annotations

import base64
import hashlib
import re
from pathlib import Path

from research.pipeline.common.files import read_prompt

from .config import PROMPTS

ANSWER_PROMPT = read_prompt(PROMPTS / "answer.txt")
JUDGE_PROMPT = read_prompt(PROMPTS / "judge.txt")

_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
_FIELD = re.compile(r"\{(documents|query)\}")


def page_label(page: str) -> str:
    """Page id -> "<file>, page <n>" (n counted from 1), e.g. "vidore_physics::file_2d22#page=20" -> "file_2d22,
    page 21". An id without "#page=" is shown as it is."""
    name, _, number = page.rpartition("::")[2].partition("#page=")
    return f"{name}, page {int(number) + 1}" if number.isdigit() else name


def _fill(template: str, question: str, documents: list[tuple[str, str]]) -> str:
    """Documents (page id, text) numbered [1]..[n], each headed by its file and page. One pass over the template: the
    JSON example keeps its braces, and a "{query}" inside a page stays as it is."""
    values = {
        "documents": "\n\n".join(f"[{i + 1}] {page_label(page)}\n{text}" for i, (page, text) in enumerate(documents)),
        "query": question,
    }
    return _FIELD.sub(lambda match: values[match.group(1)], template)


def answer_prompt(question: str, documents: list[tuple[str, str]]) -> str:
    """Every round: the whole query; documents are (page id, text)."""
    return _fill(ANSWER_PROMPT, question, documents)


def answer_content(question: str, images: list[tuple[str, Path]]) -> tuple[list[dict], str]:
    """Vision reader, every round: the answer prompt with each page as its header line and its image, in place of its
    text -> (message content parts, the same prompt as text with "<image sha256=...>" for each image: the cache key and
    what prompt_chars counts)."""
    head, tail = ANSWER_PROMPT.split("{documents}")
    tail = tail.replace("{query}", question)
    content = [{"type": "text", "text": head}]
    shown = []
    for i, (page, path) in enumerate(images):
        data = path.read_bytes()
        header = f"[{i + 1}] {page_label(page)}"
        url = "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii")
        content += [{"type": "text", "text": header}, {"type": "image_url", "image_url": {"url": url}}]
        shown.append(f"{header}\n<image sha256={hashlib.sha256(data).hexdigest()}>")
    content.append({"type": "text", "text": tail})
    return content, head + "\n\n".join(shown) + tail


def format_gold(answers) -> str:
    """Reference answer(s) for the judge: one string, or "Any one of the following is fully correct: a | b"."""
    if isinstance(answers, str):
        items = [_BULLET.sub("", line).strip() for line in answers.splitlines()]
    else:
        items = [str(x).strip() for x in answers or []]
    items = list(dict.fromkeys(x for x in items if x))
    if len(items) <= 1:
        return items[0] if items else ""
    return "Any one of the following is fully correct: " + " | ".join(items)


def judge_prompt(question: str, answers, answer: str) -> str:
    # str.replace, not str.format: the judge prompt contains literal JSON braces.
    return JUDGE_PROMPT.replace("{query}", question).replace("{gold}", format_gold(answers)).replace("{answer}", answer)
