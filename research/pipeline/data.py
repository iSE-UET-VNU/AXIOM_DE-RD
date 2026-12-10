"""Inputs of blocks 2 and 3: per question the adaptive-K prefix, reference answers, qrels and the page text to read."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from research.pipeline.common.files import read_jsonl
from research.pipeline.data_discovery.text import real_text

from .adaptive_decision.page_images import PageImages


@dataclass
class Question:
    qid: str
    query: str
    answers: list | str  # reference answer(s), for the judge only
    k: int  # adaptive K of data discovery
    candidate_pages: list[str]  # the adaptive-K prefix of the light ranking


@dataclass
class Document:
    page: str
    text: str
    source: str  # "kdl", "light" (pdf-inspector / PP-OCRv5 text of block 1) when KDL has no text, or "image"
    image: Path | None = None  # the page's JPEG (vision reader only; text is then "")

    def readable(self) -> bool:
        return bool(self.text.strip()) or self.image is not None


@dataclass
class Inputs:
    questions: dict[str, Question]  # in data discovery order
    light_text: dict[str, str]  # page id -> light page text (placeholders removed)
    kdl_text: dict[str, str]  # page id -> KDL page text
    gold: dict[str, dict[str, int]]  # qid -> {page id: relevance > 0}; evaluation only
    images: PageImages | None = None  # set: the vision reader, which reads page images and no page text

    def document(self, page: str) -> Document:
        """The page's image when the reader reads images; else its KDL text, its light text when KDL has none."""
        if self.images is not None:
            return Document(page, "", "image", self.images.path(page))
        if self.kdl_text.get(page, "").strip():
            return Document(page, self.kdl_text[page], "kdl")
        return Document(page, self.light_text[page], "light")

    def documents(self, pages: list[str]) -> list[Document]:
        """The pages to read, in order; pages without text (or image) are left out."""
        return [doc for doc in map(self.document, pages) if doc.readable()]

    def key_gold(self, qid: str) -> set[str]:
        """Level-2 gold pages, or all gold pages when there is none (OHR qrels have one level)."""
        gold = self.gold[qid]
        if qid.startswith("ohrbench"):
            return set(gold)
        return {page for page, grade in gold.items() if grade == 2} or set(gold)


def load_inputs(paths: dict[str, Path], limit: int | None = None) -> Inputs:
    answers = {row["query_id"]: row["answers"] for row in read_jsonl(paths["queries"])}
    questions = {
        row["qid"]: Question(row["qid"], row["query"], answers[row["qid"]], row["k"], row["selected_pages"])
        for row in read_jsonl(paths["discovery"])
    }
    if limit:
        questions = dict(list(questions.items())[:limit])
    light_rows = read_jsonl(paths["pages"])
    light_text = {row["page_id"]: real_text(str(row.get("text") or "")) for row in light_rows}
    kdl_text = {row["page_id"]: row.get("text", "") or "" for row in read_jsonl(paths["kdl"])}
    gold: dict[str, dict[str, int]] = {}
    for row in read_jsonl(paths["qrels"]):
        if row["relevance"] > 0:
            gold.setdefault(row["query_id"], {})[row["page_id"]] = row["relevance"]
    return Inputs(questions, light_text, kdl_text, gold)
