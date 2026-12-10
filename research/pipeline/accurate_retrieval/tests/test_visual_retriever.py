"""visual_retriever.rank scores every page of the adaptive-K prefix and sorts them (ties: page id)."""

import random

from research.pipeline.accurate_retrieval import visual_retriever


class FakeScores:
    def __init__(self, table):
        self.table = table

    def score(self, qid, page):
        return self.table[page]


def random_case(rng):
    n_docs = rng.randint(1, 6)
    k = rng.randint(1, 100)
    prefix = list(dict.fromkeys(f"doc{rng.randrange(n_docs)}#page={i}" for i in range(k)))
    # rounded scores, so that ties (broken by page id) are exercised
    return prefix, FakeScores({page: round(rng.random(), 2) for page in prefix})


def test_ranks_the_whole_prefix():
    rng = random.Random(1)
    for _ in range(2000):
        prefix, scores = random_case(rng)
        ranking = visual_retriever.rank("q", prefix, scores)
        assert ranking == sorted(prefix, key=lambda page: (-scores.table[page], page))


def test_best_page_at_the_end_of_the_prefix_is_first():
    prefix = [f"a#page={i}" for i in range(29)] + ["b#page=0"]
    scores = FakeScores({**{page: 0.5 - i / 100 for i, page in enumerate(prefix[:-1])}, "b#page=0": 0.99})
    assert visual_retriever.rank("q", prefix, scores)[0] == "b#page=0"
