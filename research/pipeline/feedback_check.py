"""Which pages should come into the second window? A check that needs round 1 only, no later reader call.

For every question whose round-1 reply leaves a part without evidence page:
  where its key gold pages are   ranks 1-10 (the round-1 window), 11-20, 21-K, outside the adaptive-K prefix
  what the second window brings in of the key gold pages not shown in round 1, for several steps of the score update
  (accurate_retrieval/score_update.py: EVIE score min-max normalised to [0, 1]; a page read moves toward 1 or 0 by its
  step, the share of the way to the bound; the next window is the 10 best scores). The pipeline's steps are marked.
Round 1 comes from the LLM cache, or from the API with --online (the same replies as `run.py answer` then reuses).
Writes results/<tag>/feedback_check.json.
"""

from __future__ import annotations

import argparse
from collections import Counter

from .accurate_retrieval import score_update, visual_retriever
from .accurate_retrieval.config import EVIDENCE_STEP, RELATED_STEP, TOP, UNUSED_STEP
from .adaptive_decision import decision, llm
from .adaptive_decision.answer_generation import parallel, read_question
from .answer import RESULTS, accurate_stage, input_paths
from .common.files import write_json
from .data import Inputs, load_inputs

# (evidence, related, unused) steps, shares of the way to the bound; unused 1 sends the page to 0. Shown side by side,
# not chosen: choosing on the test questions fits them.
STEPS = ((0.5, 0.0, 0.25), (0.5, 0.0, 0.5), (0.5, 0.0, 0.75), (0.5, 0.0, 1.0), (0.0, 0.0, 0.5), (1.0, 0.5, 0.5))
LOCATIONS = ("1-10", "11-20", "21-K", "outside prefix")


def location(rank: int | None) -> str:
    if rank is None:
        return LOCATIONS[3]
    return LOCATIONS[0] if rank < TOP else LOCATIONS[1] if rank < 2 * TOP else LOCATIONS[2]


def variant(steps: tuple[float, float, float]) -> str:
    return f"{steps[0]:g} / {steps[1]:g} / {steps[2]:g}"


PIPELINE = variant((EVIDENCE_STEP, RELATED_STEP, UNUSED_STEP))


def question_row(inputs: Inputs, qid: str, ranking: list[str], result: dict, scores) -> dict:
    key_gold = inputs.key_gold(qid)
    rank = {page: i for i, page in enumerate(ranking)}
    window = ranking[:TOP]
    plus, same, minus = decision.labels(result)
    windows = {}
    for steps in dict.fromkeys(STEPS + ((EVIDENCE_STEP, RELATED_STEP, UNUSED_STEP),)):
        updater = score_update.ScoreUpdate(scores, *steps)
        s = updater.update(updater.start(qid, ranking), plus, same, minus)
        windows[variant(steps)] = decision.fill(inputs, score_update.ranked(s))
    missing = key_gold - set(window)
    return {
        "qid": qid,
        "status": result["status"],
        "parts": len(result["parts"]),
        "parts_answered": sum(decision.answered(part) for part in result["parts"]),
        "kept": len(plus) + len(same),
        "key_gold": len(key_gold),
        "location": dict(Counter(location(rank.get(page)) for page in key_gold)),
        "missing": len(missing),
        "new_pages": {name: len(set(pages) - set(window)) for name, pages in windows.items()},
        "same_window": {name: set(pages) == set(result["documents"]) for name, pages in windows.items()},
        "found": {name: len(missing & set(pages)) for name, pages in windows.items()},
        "window_key_gold": {name: len(key_gold & set(pages)) / len(key_gold) for name, pages in windows.items()},
    }


def _pct(part: float, whole: float) -> float:
    return round(100 * part / max(1, whole), 2)


def summarize(rows: list[dict], n_questions: int) -> dict:
    with_missing = [row for row in rows if row["missing"]]
    names = list(rows[0]["found"]) if rows else []
    return {
        "questions": n_questions,
        "not_answered": len(rows),
        "status": dict(Counter(row["status"] for row in rows)),
        "with_a_part_answered": sum(row["parts_answered"] > 0 for row in rows),
        "pages_kept_per_question": round(sum(row["kept"] for row in rows) / max(1, len(rows)), 2),
        "all_key_gold_in_round1": len(rows) - len(with_missing),
        "key_gold_location": {name: sum(row["location"].get(name, 0) for row in rows) for name in LOCATIONS},
        "variants": {
            name: {
                "questions_with_new_key_gold": sum(row["found"][name] > 0 for row in with_missing),
                "missing_key_gold_found_pct": _pct(
                    sum(row["found"][name] for row in with_missing), sum(row["missing"] for row in with_missing)
                ),
                "new_pages_per_question": round(sum(row["new_pages"][name] for row in rows) / max(1, len(rows)), 2),
                "same_window": sum(row["same_window"][name] for row in rows),
                "window_key_gold_pct": _pct(sum(row["window_key_gold"][name] for row in rows), len(rows)),
            }
            for name in names
        },
    }


def render(summary: dict, pipeline: str = PIPELINE) -> str:
    lines = [
        f"Questions {summary['questions']}, with a part left without evidence after round 1: "
        f"{summary['not_answered']} (replies {summary['status']}; with a part answered "
        f"{summary['with_a_part_answered']}; evidence + related pages per question "
        f"{summary['pages_kept_per_question']})",
        f"  all key gold pages already in the round-1 window (no update helps): {summary['all_key_gold_in_round1']}",
        "  key gold pages by rank (EVIE ranking): "
        + ", ".join(f"{name} {count}" for name, count in summary["key_gold_location"].items()),
        "",
        "second window (+ / = / -)  questions with new key gold | missing key gold found % | new pages "
        "| key gold in window % | same window",
    ]
    for name, values in summary["variants"].items():
        mark = "  <- pipeline" if name == pipeline else ""
        lines.append(
            f"  {name:<24} {values['questions_with_new_key_gold']:>8} | {values['missing_key_gold_found_pct']:>8} "
            f"| {values['new_pages_per_question']:>6} | {values['window_key_gold_pct']:>8} "
            f"| {values['same_window']:>4}{mark}"
        )
    return "\n".join(lines) + "\n"


def run(args: argparse.Namespace) -> None:
    paths = input_paths(args)
    inputs = load_inputs(paths, args.limit)
    cache = llm.Cache(online=args.online)
    scores = visual_retriever.Scores(paths["evie_vectors"])
    ranking, _, _ = accurate_stage(inputs, scores)
    qids = list(inputs.questions)
    first = parallel(
        args.workers, lambda qid: read_question(cache, inputs, qid, ranking[qid][:TOP], "round-1 answer"), qids
    )
    rows = [
        question_row(inputs, qid, ranking[qid], result, scores)
        for qid, result in first.items()
        if not decision.complete(result)
    ]
    summary = summarize(rows, len(first))
    out = RESULTS / args.tag
    write_json(out / "feedback_check.json", {"summary": summary, "questions": rows}, ensure_ascii=True)
    print(render(summary), end="")
