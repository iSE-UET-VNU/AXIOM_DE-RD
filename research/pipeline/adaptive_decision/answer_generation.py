"""Reader calls (Qwen3-32B on the page text, or with --reader vision Qwen4-35B-A3B on the page images) on a window
of pages. Answers are judged by GPT-6 Luna against the reference answers
(evaluation only).

  read_question  every round: the whole query -> {answer, parts [{part, quote, answer, evidence}], related}
Document numbers in a reply become page ids (a number outside 1..n is dropped). Every result also has pages (the
window), documents (its pages with text or image, as numbered in the prompt), kdl_pages, prompt_chars, status (parsed,
unparsed or error), live cost and error.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from ..data import Inputs
from . import llm, prompts


def parallel(workers: int, function, items: list) -> dict:
    """item -> function(item), in parallel."""
    with ThreadPoolExecutor(workers) as pool:
        return dict(zip(items, pool.map(function, items)))


def _page_ids(numbers: list[int], numbered: list[str]) -> list[str]:
    return list(dict.fromkeys(numbered[n - 1] for n in numbers if 1 <= n <= len(numbered)))


def _call(cache: llm.Cache, inputs: Inputs, query: str, pages: list[str], what: str) -> tuple[dict, dict, list[str]]:
    """-> (result fields every call has, reply, page ids as numbered in the prompt). The text reader reads the pages'
    text, the vision reader (inputs.images set) their images."""
    documents = inputs.documents(pages)
    if inputs.images is not None:
        content, prompt = prompts.answer_content(query, [(doc.page, doc.image) for doc in documents])
        reply = llm.read_images(cache, content, prompt, what)
    else:
        prompt = prompts.answer_prompt(query, [(doc.page, doc.text) for doc in documents])
        reply = llm.read(cache, prompt, what)
    numbered = [doc.page for doc in documents]
    base = {
        "pages": list(pages),
        "documents": numbered,
        "kdl_pages": [doc.page for doc in documents if doc.source == "kdl"],
        "prompt_chars": len(prompt),
        "cost": llm.live_cost(reply),
        "error": reply.get("error"),
    }
    return base, reply, numbered


def judged(cache: llm.Cache, inputs: Inputs, qid: str, result: dict, what: str) -> dict:
    """Adds words and judgment (and the judge's live cost) to a result with an answer."""
    question = inputs.questions[qid]
    result["words"] = len(result["answer"].split())
    result["judgment"] = "ERROR"
    if result["answer"]:
        reply = llm.judge(cache, prompts.judge_prompt(question.query, question.answers, result["answer"]), what)
        result["judgment"] = "ERROR" if reply.get("error") else llm.parse_judge(reply.get("text", ""))
        result["cost"] += llm.live_cost(reply)
    return result


def read_question(cache: llm.Cache, inputs: Inputs, qid: str, pages: list[str], what: str) -> dict:
    query = inputs.questions[qid].query
    base, reply, numbered = _call(cache, inputs, query, pages, f"{what} {qid}")
    if reply.get("error"):
        parsed = {"status": "error", "answer": "", "parts": [], "related": []}
    else:
        parsed = llm.parse_reader(reply.get("text", ""))
    parts = [
        {
            "part": part["part"],
            "quote": part["quote"],
            "answer": part["answer"],
            "evidence": _page_ids(part["pages"], numbered),
        }
        for part in parsed["parts"]
    ]
    result = {
        **base,
        "status": parsed["status"],
        "answer": parsed["answer"],
        "parts": parts,
        "related": _page_ids(parsed["related"], numbered),
    }
    return judged(cache, inputs, qid, result, f"judge of {what} {qid}")
