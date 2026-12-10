"""Adaptive QA: reply parsing, page text choice, page labels, next-round pages, the stop rules, the final answer and
the round loop."""

from research.pipeline.accurate_retrieval import score_update
from research.pipeline.adaptive_decision import decision, llm
from research.pipeline.data import Inputs, Question


def test_parse_reader():
    reply = (
        '<think>x</think>```json\n{"parts": [{"part": "voltage", "quote": "U = 42 V", "answer": "42 V", '
        '"pages": [2, "3", "[4]", "x"]}, {"part": "current", "quote": "", "answer": "", "pages": []}], '
        '"answer": "42 V", "related": [5, 3, "6", 5]}\n```'
    )
    assert llm.parse_reader(reply) == {
        "status": "parsed",
        "answer": "42 V",
        "parts": [
            {"part": "voltage", "quote": "U = 42 V", "answer": "42 V", "pages": [2, 3, 4]},
            {"part": "current", "quote": "", "answer": "", "pages": []},
        ],
        "related": [5, 6],
    }
    no_answer = llm.parse_reader('{"parts": {"part": "a", "answer": ["x", "y"], "pages": 1}}')
    assert no_answer["answer"] == "x; y"
    assert no_answer["parts"] == [{"part": "a", "quote": "", "answer": "x; y", "pages": [1]}]
    assert llm.parse_reader('{"answer": "a"}') == {"status": "parsed", "answer": "a", "parts": [], "related": []}
    assert llm.parse_reader("plain text answer") == {
        "status": "unparsed",
        "answer": "plain text answer",
        "parts": [],
        "related": [],
    }
    assert llm.parse_reader('{"status": "answered"}')["status"] == "unparsed"


def make_inputs(light: dict, kdl: dict) -> Inputs:
    question = Question("q", "Q?", ["a"], len(light), list(light))
    return Inputs({"q": question}, light, kdl, {"q": {next(iter(light)): 2}})


def test_kdl_text_for_every_page():
    inputs = make_inputs(
        {"a": "light a", "b": "light b", "c": "light c", "empty": ""},
        {"a": "kdl a", "b": " "},
    )
    documents = inputs.documents(["a", "b", "c", "empty"])
    assert [(d.page, d.text, d.source) for d in documents] == [
        ("a", "kdl a", "kdl"),
        ("b", "light b", "light"),
        ("c", "light c", "light"),
    ]


def part(answer="", evidence=(), name="p"):
    return {"part": name, "answer": answer, "evidence": list(evidence)}


def reply(window, parts, related=(), answer="x"):
    return {
        "pages": list(window),
        "documents": list(window),
        "kdl_pages": [],
        "cost": 0.0,
        "error": None,
        "status": "parsed",
        "answer": answer,
        "parts": parts,
        "related": list(related),
    }


def test_complete_stop_and_labels(monkeypatch):
    assert not decision.answered(part("x")) and not decision.answered(part("", ["p1"]))  # answer and evidence
    done = reply(["p1", "p2", "p3"], [part("x", ["p1"])], ["p3", "p1"])
    open_ = reply(["p1", "p2", "p3"], [part("x", ["p1"]), part()])
    assert decision.complete(done) and not decision.complete(open_)
    assert not decision.complete(reply(["p1"], []))  # no part: not complete
    monkeypatch.setattr(decision, "MAX_ROUNDS", 3)
    assert decision.stop(done, 1) == "answered"
    assert decision.stop(open_, 2) is None
    assert decision.stop(open_, 3) == "max_rounds"
    assert decision.labels(done) == (["p1"], ["p3"], ["p2"])  # + evidence, = related (not evidence), - the others
    no_text = {**open_, "documents": ["p1", "p3"]}  # p2 had no text: not read, no label
    assert decision.labels(no_text) == (["p1"], [], ["p3"])
    assert decision.final_round([reply([], [], answer="a"), reply([], [], answer=""), reply([], [], answer="")]) == 1
    assert decision.final_round([reply([], [], answer="a"), reply([], [], answer="b")]) == 2


def test_fill(monkeypatch):
    pages = [f"p{i}" for i in range(30)]
    light = {page: "x" * 1000 for page in pages}
    light["p1"] = ""  # no text: never shown
    light["p3"] = "x" * 9000  # would pass the budget: skipped, later pages still added
    inputs = make_inputs(light, {})
    monkeypatch.setattr(decision, "ROUND_CHARS", 10_000)
    assert decision.fill(inputs, pages) == ["p0", "p2"] + pages[4:12]
    monkeypatch.setattr(decision, "ROUND_CHARS", 60_000)
    assert decision.fill(inputs, pages) == ["p0", "p2", "p3"] + pages[4:11]
    assert decision.fill(inputs, ["p1"]) == []
    assert decision.fill(inputs, pages, 20) == ["p0", "p2", "p3"] + pages[4:21]  # a wider window, same rules


def test_adaptive_qa_window(monkeypatch):
    """`size` sets the pages of every round; the default stays WINDOW."""
    pages = [f"p{i}" for i in range(40)]
    questions = {"q": Question("q", "Q?", ["a"], len(pages), pages)}
    inputs = Inputs(questions, {page: "x" * 100 for page in pages}, {}, {"q": {"p0": 2}})
    seen = []

    def read_question(cache, inputs, qid, window, what):
        seen.append(list(window))
        return reply(window, [part("x", [window[0]], "a")], [], answer="a")

    monkeypatch.setattr(decision, "read_question", read_question)
    decision.adaptive_qa(inputs, {"q": pages}, None, 1, FakeUpdater(), 20)
    decision.adaptive_qa(inputs, {"q": pages}, None, 1, FakeUpdater())
    assert seen == [pages[:20], pages[: decision.WINDOW]]


class FakeUpdater(score_update.ScoreUpdate):
    """Start score = 1 - rank / 100; + and = pages stay, a - page drops to 0."""

    def __init__(self):
        super().__init__(None, 0.0, 0.0, 1.0)
        self.calls = []

    def start(self, qid, prefix):
        return {page: 1 - i / 100 for i, page in enumerate(prefix)}

    def update(self, s, plus, same, minus):
        self.calls.append((list(plus), list(same), list(minus)))
        return super().update(s, plus, same, minus)


def test_adaptive_qa(monkeypatch):
    """Each question reads again while a part has no evidence page: the pages read move by their label and the next
    round reads the best scores, pages read before included; the last answer is final."""
    pages = [f"p{i}" for i in range(40)]
    qids = ("done", "two", "cap", "back", "same")
    questions = {qid: Question(qid, "Q?", ["a"], len(pages), pages) for qid in qids}
    inputs = Inputs(questions, {page: "x" * 100 for page in pages}, {}, {qid: {"p0": 2} for qid in qids})
    ranking = {qid: pages for qid in qids}
    ranking["back"] = pages[:12]  # two pages after ranks 1-10
    ranking["same"] = pages[:10]  # nothing after ranks 1-10
    calls = []

    def read_question(cache, inputs, qid, window, what):
        calls.append((what, qid, list(window)))
        # part a answered on the first page; part b found only on p17 ("two") or never; the third page related
        b_pages = ["p17"] if qid == "two" and "p17" in window else []
        parts = [part("x", [window[0]], "a")]
        if qid != "done":
            parts.append(part("y" if b_pages else "", b_pages, "b"))
        return reply(window, parts, [window[2]], answer=f"{what}")

    monkeypatch.setattr(decision, "read_question", read_question)
    monkeypatch.setattr(decision, "MAX_ROUNDS", 3)
    updater = FakeUpdater()
    results = decision.adaptive_qa(inputs, ranking, None, 1, updater)
    got = {qid: (r["route"], len(r["rounds"]), r["final"]) for qid, r in results.items()}
    assert got == {
        "done": ("answered", 1, 1),
        "two": ("answered", 2, 2),
        "cap": ("max_rounds", 3, 3),
        "back": ("same_window", 2, 2),  # window 3 would be the same 10 pages (the unused ones all at 0)
        "same": ("same_window", 1, 1),
    }
    # round 1 labels: + p0 (evidence), = p2 (related), - the other 8 pages read
    assert updater.calls[0] == (["p0"], ["p2"], ["p1"] + pages[3:10])
    # window 2: p0 and p2 keep their scores, the 8 unused pages drop below p10-p17
    window_2 = ["p0", "p2"] + pages[10:18]
    assert results["two"]["rounds"][1]["pages"] == window_2
    assert results["two"]["rounds"][1]["new_pages"] == pages[10:18]
    assert ("round-2 answer", "cap", window_2) in calls
    # window 3 of cap: + p0, = p10 of round 2 stay; p2, unused in round 2, drops; p18-p25 come in
    assert results["cap"]["rounds"][2]["pages"] == ["p0", "p10"] + pages[18:26]
    # back: only p10 and p11 are left after ranks 1-10, so pages read in round 1 come back (ties at 0: page id)
    assert results["back"]["rounds"][1]["pages"] == ["p0", "p2", "p10", "p11", "p1", "p3", "p4", "p5", "p6", "p7"]
    assert results["back"]["rounds"][1]["new_pages"] == ["p10", "p11"]


def test_default_reader_and_window():
    """The pipeline reads page images, 20 a round; the text reader keeps 10; --window overrides both."""
    import argparse

    from research.pipeline import answer
    from research.pipeline.adaptive_decision import config

    parser = argparse.ArgumentParser()
    answer.add_arguments(parser)
    args = parser.parse_args([])
    assert (args.reader, args.window) == ("vision", None)
    assert answer.window_for("vision") == config.VISION_WINDOW == 20
    assert answer.window_for("text") == decision.WINDOW == 10
    assert parser.parse_args(["--window", "30"]).window == 30
