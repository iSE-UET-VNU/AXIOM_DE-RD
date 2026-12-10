"""Per-question rows, summary.json and report.md of an answer run (blocks 2 and 3)."""

from __future__ import annotations

import json
import statistics
from collections import Counter
from pathlib import Path

import numpy as np

from .accurate_retrieval.config import EVIDENCE_STEP, RELATED_STEP, UNUSED_STEP
from .adaptive_decision.config import (
    JUDGE,
    LABELS,
    MAX_ROUNDS,
    PAGE_IMAGE_LONG_SIDE,
    READER,
    ROUND_CHARS,
    VISION_READER,
)
from .adaptive_decision.decision import ROUTES, WINDOW, answered, complete, labels
from .data import Inputs
from .data_discovery.config import SOURCES

EXPECTED_FILE = Path(__file__).resolve().parent / "expected.json"  # optional reference numbers of an answer run
BOOTSTRAP_SAMPLES = 10000


def _key_gold_share(key_gold: set[str], pages: list[str]) -> float:
    return len(key_gold & set(pages)) / len(key_gold)


def _unique(pages) -> list[str]:
    return list(dict.fromkeys(pages))


def _parts(result: dict) -> tuple[int, int]:
    """(parts, parts answered) of a reply."""
    return len(result["parts"]), sum(answered(part) for part in result["parts"])


def question_rows(inputs: Inputs, results: dict[str, dict]) -> list[dict]:
    rows = []
    for qid, result in results.items():
        rounds = result["rounds"]
        first, final = rounds[0], rounds[result["final"] - 1]
        shown = _unique(page for round_result in rounds for page in round_result["pages"])
        evidence = labels(final)[0]
        key_gold = inputs.key_gold(qid)
        rows.append(
            {
                "qid": qid,
                "source": qid.split("::")[0],
                "route": result["route"],
                "rounds": len(rounds),
                "complete": [complete(round_result) for round_result in rounds],
                "final_round": result["final"],
                "parts_round1": _parts(first),
                "parts_final": _parts(final),
                "status_round1": first["status"],
                "round1": first["judgment"],
                "final": final["judgment"],
                "words_round1": first["words"],
                "words_final": final["words"],
                "reader_calls": len(rounds),
                "documents_round1": len(first["documents"]),
                "pages_shown": len(shown),
                "new_pages": len(shown) - len(_unique(first["pages"])),
                "kdl_pages": len({page for call in rounds for page in call["kdl_pages"]}),
                "related_round1": len(first["related"]),
                "key_gold_round1": _key_gold_share(key_gold, first["pages"]),
                "key_gold_shown": _key_gold_share(key_gold, shown),
                "key_gold_evidence": _key_gold_share(key_gold, evidence),
                "answer_round1": first["answer"],
                "answer_final": final["answer"],
            }
        )
    return rows


def paired_bootstrap(differences: list[float], samples: int = BOOTSTRAP_SAMPLES) -> list[float]:
    """[mean, 2.5 %, 97.5 %] of the mean difference, in points (seed 0)."""
    x = np.asarray(differences, float)
    rng = np.random.default_rng(0)
    means = x[rng.integers(0, len(x), (samples, len(x)))].mean(1)
    return [
        round(float(100 * x.mean()), 2),
        round(float(100 * np.percentile(means, 2.5)), 2),
        round(float(100 * np.percentile(means, 97.5)), 2),
    ]


def _is_correct(label: str | None) -> bool:
    return label == "Correct"


def _label_counts(rows: list[dict], column: str) -> list[int]:
    """[Correct, Partially Correct, Incorrect] counts of a column."""
    return [sum(row[column] == label for row in rows) for label in LABELS]


def _mean(values: list[float], scale: float = 1.0) -> float | None:
    return round(float(scale * np.mean(values)), 2) if values else None


def _route_summary(rows: list[dict]) -> dict:
    return {
        "n": len(rows),
        "mean_rounds": _mean([row["rounds"] for row in rows]),
        "round1_CPI": _label_counts(rows, "round1"),
        "final_CPI": _label_counts(rows, "final"),
    }


def _round_summary(rows: list[dict], number: int) -> dict:
    """The questions that reached round `number`: how many it completed; how many stop there, and why."""
    reached = [row for row in rows if row["rounds"] >= number]
    return {
        "n": len(reached),
        "complete": sum(row["complete"][number - 1] for row in reached),
        "stopped_here": dict(Counter(row["route"] for row in rows if row["rounds"] == number)),
    }


def _pct(part: float, whole: float) -> float:
    return round(100 * part / max(1, whole), 2)


def summarize(
    rows: list[dict], accurate_summary: dict, live_cost_usd: float, reader: str = "text", window: int = WINDOW
) -> dict:
    read_again = [row for row in rows if row["rounds"] > 1]
    last_round = max((row["rounds"] for row in rows), default=0)
    return {
        "n": len(rows),
        "reader": reader,
        "reader_settings": VISION_READER if reader == "vision" else READER,
        "max_rounds": MAX_ROUNDS,
        "window": window,
        "update": {"evidence": EVIDENCE_STEP, "related": RELATED_STEP, "unused": UNUSED_STEP},
        "accurate": accurate_summary,
        "round1_CPI": _label_counts(rows, "round1"),
        "final_CPI": _label_counts(rows, "final"),
        "correct_diff_ci": paired_bootstrap([_is_correct(r["final"]) - _is_correct(r["round1"]) for r in rows]),
        "fixed": sum(_is_correct(r["final"]) and not _is_correct(r["round1"]) for r in rows),
        "broken": sum(_is_correct(r["round1"]) and not _is_correct(r["final"]) for r in rows),
        "status_round1": dict(Counter(row["status_round1"] for row in rows)),
        "routes": {route: _route_summary([row for row in rows if row["route"] == route]) for route in ROUTES},
        "by_round": {number: _round_summary(rows, number) for number in range(1, last_round + 1)},
        "parts_per_question": _mean([row["parts_round1"][0] for row in rows]),
        "parts_answered_pct": [
            _pct(sum(row[column][1] for row in rows), sum(row[column][0] for row in rows))
            for column in ("parts_round1", "parts_final")
        ],
        "read_again": len(read_again),
        "read_again_CPI": [_label_counts(read_again, "round1"), _label_counts(read_again, "final")],
        "read_again_key_gold": [
            _mean([row[column] for row in read_again], 100)
            for column in ("key_gold_round1", "key_gold_shown", "key_gold_evidence")
        ],
        "read_again_new_pages": _mean([row["new_pages"] for row in read_again]),
        "related_round1_per_question": _mean([row["related_round1"] for row in rows]),
        "by_source": {
            source: {
                "n": sum(row["source"] == source for row in rows),
                "round1_C": sum(_is_correct(row["round1"]) for row in rows if row["source"] == source),
                "final_C": sum(_is_correct(row["final"]) for row in rows if row["source"] == source),
                "read_again": sum(row["rounds"] > 1 for row in rows if row["source"] == source),
            }
            for source in SOURCES
        },
        "median_words": [
            float(statistics.median(row["words_round1"] for row in rows)),
            float(statistics.median(row["words_final"] for row in rows)),
        ],
        "reader_calls_per_question": _mean([row["reader_calls"] for row in rows]),
        "final_round": dict(sorted(Counter(row["final_round"] for row in rows).items())),
        "documents_round1_per_question": _mean([row["documents_round1"] for row in rows]),
        "pages_shown_per_question": _mean([row["pages_shown"] for row in rows]),
        "kdl_pages_per_question": _mean([row["kdl_pages"] for row in rows]),
        "live_cost_usd": round(live_cost_usd, 4),
    }


def reproduction_check(summary: dict) -> str | None:
    """Comparison with expected.json, when there is one for this number of questions."""
    if not EXPECTED_FILE.exists():
        return None
    expected = json.loads(EXPECTED_FILE.read_text(encoding="utf-8"))
    if summary["n"] != expected.get("n"):
        return None
    same = all(summary[k] == expected[k] for k in ("round1_CPI", "final_CPI", "status_round1")) and all(
        summary["accurate"][k] == expected["accurate"][k] for k in ("mean_k", "mean_pages_scored", "R@10")
    )
    return "Reproduction check vs expected.json (accurate R@10, round1_CPI, final_CPI, status_round1): " + (
        "MATCH" if same else "DIFFERENT"
    )


def _labels_line(counts: list[int]) -> str:
    return f"{counts[0]} / {counts[1]} / {counts[2]} ({100 * counts[0] / max(1, sum(counts)):.1f} % Correct)"


def render(summary: dict) -> str:
    accurate = summary["accurate"]
    update = summary["update"]
    reader = summary.get("reader_settings", READER)
    window = summary.get("window", WINDOW)
    if summary.get("reader") == "vision":
        page_input = (
            f"Pages: images (JPEG, longest side {PAGE_IMAGE_LONG_SIDE} px), no page text. Round 1 reads ranks "
            f"1-{window} of the EVIE ranking."
        )
    else:
        page_input = (
            "Page text: KDL text of every page; the light text of block 1 when KDL has none. Round 1 reads ranks "
            f"1-{window} of the EVIE ranking."
        )
    lines = [
        "# Adaptive QA: report",
        "",
        f"Reader {reader['model']} ({reader['provider']}, reasoning high, {reader['max_tokens']} tokens, seed 0), "
        "JSON reply {parts [{part, quote, answer, pages}], answer, related}, the same prompt every round; judge "
        f"{JUDGE['model']} ({JUDGE['provider']}, 9-field prompt, evaluation only). {page_input} While a part has no "
        "evidence page "
        f"(at most {summary['max_rounds']} reader calls), the scores of the pages read (EVIE scores min-max normalised "
        f"to [0, 1] over the prefix) move toward 1 by {update['evidence']:g} (evidence) or {update['related']:g} "
        f"(related) of the way, toward 0 by {update['unused']:g} of the way (not used), and the next round reads the "
        f"{window} best scores"
        + ("" if summary.get("reader") == "vision" else f" with text (at most {ROUND_CHARS:,} characters)")
        + "; it stops when that window holds the pages just read (same_window). "
        "Final answer: the last round's. One generation per prompt.",
        "",
        "Accurate retrieval (EVIE V2 skip-blank, whole prefix ranked, cached scores): "
        f"mean K {accurate['mean_k']}, mean pages scored {accurate['mean_pages_scored']}, R@10 {accurate['R@10']} "
        f"(light ranking {accurate['R@10_light']}), R@K (whole prefix, the most the later windows can reach) "
        f"{accurate['R@K']}",
        "",
        "| | Correct / Partially / Incorrect | median words |",
        "|---|---|---:|",
        f"| round 1 (ranks 1-{window}) | {_labels_line(summary['round1_CPI'])} | {summary['median_words'][0]} |",
        f"| final | {_labels_line(summary['final_CPI'])} | {summary['median_words'][1]} |",
        "",
        f"Correct final - round 1 (points, 95 % CI, paired bootstrap 10,000 seed 0): {summary['correct_diff_ci']}; "
        f"fixed {summary['fixed']}, broken {summary['broken']}",
        f"Questions that read again: {summary['read_again']}, C/P/I round 1 {summary['read_again_CPI'][0]} -> final "
        f"{summary['read_again_CPI'][1]}; final answer from round {summary['final_round']}",
        "",
        f"Round-1 replies: {summary['status_round1']}; parts per question {summary['parts_per_question']}, answered "
        f"with evidence {summary['parts_answered_pct'][0]} % after round 1, {summary['parts_answered_pct'][1]} % at "
        "the final reply",
        "",
        "Routes (why a question stopped):",
    ]
    for route, values in summary["routes"].items():
        if not values["n"]:
            continue
        lines.append(
            f"- {route}: n {values['n']}, mean rounds {values['mean_rounds']}, C/P/I round 1 {values['round1_CPI']}, "
            f"final {values['final_CPI']}"
        )
    lines += ["", "Rounds (questions that reached it, how many it completed):"]
    for number, values in summary["by_round"].items():
        lines.append(
            f"- round {number}: n {values['n']}, complete {values['complete']}; stopped here {values['stopped_here']}"
        )
    if summary["read_again"]:
        key_gold = summary["read_again_key_gold"]
        lines.append(
            f"- the {summary['read_again']} questions that read again: key gold pages shown {key_gold[0]} % (round 1) "
            f"-> {key_gold[1]} % (all rounds), among the evidence pages {key_gold[2]} %; "
            f"{summary['read_again_new_pages']} new pages per question"
        )
    lines.append("")
    for source, values in summary["by_source"].items():
        lines.append(
            f"- {source} (n {values['n']}): Correct {values['round1_C']} -> {values['final_C']}, "
            f"read again {values['read_again']}"
        )
    lines += [
        "",
        f"Calls to the reader per question {summary['reader_calls_per_question']}; pages per "
        f"round-1 prompt {summary['documents_round1_per_question']}; pages shown per question (all rounds) "
        f"{summary['pages_shown_per_question']}; KDL pages per question {summary['kdl_pages_per_question']}; related "
        f"pages per round-1 reply {summary['related_round1_per_question']}",
        f"\nLive API cost of this run: ${summary['live_cost_usd']}",
    ]
    check = reproduction_check(summary)
    if check:
        lines.append(f"\n{check}")
    return "\n".join(lines) + "\n"
