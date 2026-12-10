"""Adaptive QA: the reader answers part by part with evidence pages; while a part has no evidence page, the scores of
the ranking list move by what the reader used and did not use, and it reads the 10 best scores again. No verifier, no
new query, no new model.

  round 1   window = ranks 1-10 of the EVIE ranking -> Qwen3-32B -> {parts [{part, quote, answer, pages}], answer,
            related}.
            A part is answered when it has an answer and at least one valid evidence page; a reply is complete when it
            has parts and every part is answered
  update    every prefix page has a score in [0, 1]: its EVIE score min-max normalised over the prefix
            (accurate_retrieval/score_update.py). The reply labels the pages it read: + evidence, = related, - unused;
            a + or = page moves toward 1, a - page toward 0, by a share of the way (EVIDENCE_STEP, RELATED_STEP,
            UNUSED_STEP)
  next      window = the pages with text of best score, up to WINDOW pages; a page that would bring the text past
            ROUND_CHARS is skipped. A page read before comes back while its score stays high. Same prompt, the whole
            query
  stop      after each round, the first rule that holds (the question's route):
              answered     the reply is complete
              max_rounds   MAX_ROUNDS reader calls done
              same_window  the next window holds the same pages as the one just read (reading it again gives nothing
                           new), or no page with text fits
  final     the answer of the last round that has one (round 1's when none of the later rounds does)
Page text (data.Inputs.document): KDL text of every page, light text of block 1 when KDL has none; with the vision
reader (answer.py --reader vision) the page images instead.
The judge never takes part in the decision.
"""

from __future__ import annotations

from ..accurate_retrieval.config import TOP
from ..accurate_retrieval.score_update import ranked
from ..data import Inputs
from . import llm
from .answer_generation import parallel, read_question
from .config import MAX_ROUNDS, ROUND_CHARS

WINDOW = TOP  # pages per round
ROUTES = ("answered", "max_rounds", "same_window")


def answered(part: dict) -> bool:
    return bool(part["answer"].strip()) and bool(part["evidence"])


def complete(result: dict) -> bool:
    return bool(result["parts"]) and all(answered(part) for part in result["parts"])


def stop(result: dict, number: int) -> str | None:
    """Route of a question after round `number`, or None to read again."""
    if complete(result):
        return "answered"
    if number >= MAX_ROUNDS:
        return "max_rounds"
    return None


def labels(result: dict) -> tuple[list[str], list[str], list[str]]:
    """(+ evidence, = related, - unused) pages of a round, in window order; only pages the reader read (with text)."""
    evidence = {page for part in result["parts"] for page in part["evidence"]}
    related = set(result["related"]) - evidence
    read = result["documents"]
    return (
        [page for page in read if page in evidence],
        [page for page in read if page in related],
        [page for page in read if page not in evidence and page not in related],
    )


def fill(inputs: Inputs, order: list[str], window: int = WINDOW) -> list[str]:
    """The first pages of `order` with text (or an image), up to `window` pages; a page whose text would bring the
    window past ROUND_CHARS is skipped (images have no text: only `window` limits them)."""
    pages = []
    used = 0
    for page in order:
        if len(pages) >= window:
            break
        document = inputs.document(page)
        size = len(document.text)
        if not document.readable() or page in pages or used + size > ROUND_CHARS:
            continue
        pages.append(page)
        used += size
    return pages


def final_round(rounds: list[dict]) -> int:
    """1-based number of the round whose answer is final: the last one with an answer, else round 1."""
    return max((i + 1 for i, result in enumerate(rounds) if result["answer"].strip()), default=1)


def adaptive_qa(
    inputs: Inputs, ranking: dict[str, list[str]], cache: llm.Cache, workers: int, updater, size: int = WINDOW
) -> dict[str, dict]:
    """qid -> {route, rounds (reader results, round 1 first; from round 2 each also has `new_pages`, the pages of its
    window never shown before), final (number of the round whose answer is final)}. ranking: the EVIE ranking of each
    prefix (round 1 reads its top `size`, WINDOW by default); updater: a score_update.ScoreUpdate; size: pages per
    round. The questions still reading share one
    batch of calls per round."""
    queries = list(inputs.questions)
    window = {qid: ranking[qid][:size] for qid in queries}
    shown = {qid: set(window[qid]) for qid in queries}
    score = {qid: updater.start(qid, ranking[qid]) for qid in queries}
    rounds = {qid: [] for qid in queries}
    new_pages = {}
    routes = {}
    active = queries
    number = 0
    while active:
        number += 1
        what = f"round-{number} answer"
        results = parallel(workers, lambda qid, w=what: read_question(cache, inputs, qid, window[qid], w), active)
        going_on = []
        for qid in active:
            result = results[qid]
            if number > 1:
                result["new_pages"] = new_pages[qid]
            rounds[qid].append(result)
            route = stop(result, number)
            if route is None:
                going_on.append(qid)
            else:
                routes[qid] = route
        active = []
        for qid in going_on:
            score[qid] = updater.update(score[qid], *labels(results[qid]))
            pages = fill(inputs, ranked(score[qid]), size)
            if not pages or set(pages) == set(results[qid]["documents"]):
                routes[qid] = "same_window"
                continue
            window[qid] = pages
            new_pages[qid] = [page for page in pages if page not in shown[qid]]
            shown[qid].update(pages)
            active.append(qid)
    return {qid: {"route": routes[qid], "rounds": rounds[qid], "final": final_round(rounds[qid])} for qid in queries}
