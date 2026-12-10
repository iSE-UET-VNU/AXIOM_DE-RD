"""score_update: the start scores in [0, 1], the update toward a bound, the order; the EVIE score loader."""

import json

import numpy as np

from research.pipeline.accurate_retrieval import score_update, visual_retriever


class FakeScores:
    def __init__(self, table):
        self.table = table

    def score(self, qid, page):
        return self.table[page]


EVIE = {"a": 0.9, "b": 0.8, "c": 0.7, "d": 0.4}


def test_start_normalises_the_evie_scores_to_0_1():
    s = score_update.ScoreUpdate(FakeScores(EVIE)).start("q", ["d", "c", "b", "a"])
    assert s == {"d": 0.0, "c": 0.6, "b": 0.8, "a": 1.0}
    assert score_update.ranked(s) == ["a", "b", "c", "d"]  # the EVIE order
    scaled = score_update.ScoreUpdate(FakeScores({k: 100 * v - 7 for k, v in EVIE.items()})).start("q", list(EVIE))
    assert scaled == score_update.ScoreUpdate(FakeScores(EVIE)).start("q", list(EVIE))  # same scale every question
    flat = score_update.ScoreUpdate(FakeScores({"a": 1.0, "b": 1.0}))
    assert flat.start("q", ["b", "a"]) == {"b": 0.5, "a": 0.5}
    assert flat.start("q", []) == {}


def test_update_moves_the_pages_read_toward_a_bound():
    updater = score_update.ScoreUpdate(FakeScores(EVIE), 0.5, 0.25, 0.5)
    s = {"a": 1.0, "b": 0.8, "c": 0.6, "d": 0.0}
    out = updater.update(s, ["c"], ["b"], ["a", "x"])  # x: not a prefix page, ignored
    assert out == {"a": 0.5, "b": 0.85, "c": 0.8, "d": 0.0}  # d not read: unchanged
    assert s["a"] == 1.0  # the input is not changed
    assert score_update.ranked(out) == ["b", "c", "a", "d"]
    again = updater.update(out, ["c"], [], ["a"])
    assert again["c"] == 0.9 and again["a"] == 0.25  # half of what is left each time: never past 1 or below 0
    full = score_update.ScoreUpdate(FakeScores(EVIE), 1.0, 0.0, 1.0).update(s, ["d"], [], ["a"])
    assert full["d"] == 1.0 and full["a"] == 0.0  # step 1: straight to the bound


def test_ranked_ties_by_page_id():
    assert score_update.ranked({"b": -1.0, "a": -1.0, "c": -2.0}) == ["a", "b", "c"]


def test_scores_reads_either_matrix_name(tmp_path):
    for name in visual_retriever.MATRICES:
        folder = tmp_path / name
        folder.mkdir()
        np.save(folder / name, np.array([[0.1, 0.2], [0.3, 0.4]], dtype=np.float32))
        (folder / "query_ids.json").write_text(json.dumps(["q1", "q2"]))
        (folder / "page_ids.json").write_text(json.dumps(["p1", "p2"]))
        assert visual_retriever.matrix_file(folder) == folder / name
        assert np.isclose(visual_retriever.Scores(folder).score("q2", "p1"), 0.3)
