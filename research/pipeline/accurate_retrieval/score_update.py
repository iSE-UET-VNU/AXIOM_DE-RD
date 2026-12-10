"""Score update: the EVIE ranking list keeps a score in [0, 1] per prefix page; after each reader round the pages read
move toward a bound and the next round reads the 10 best scores.

  start   s(d) = (EVIE(d) - min) / (max - min) over the pages d of the adaptive-K prefix (EVIE score of the question;
          equal scores: s = 0.5). Its order is the EVIE order: round 1 reads its top 10
  update  the reply of a round labels the pages it read: + evidence (cited by a part of the answer), = related,
          - unused (every other page read). Then
              s(d) += EVIDENCE_STEP * (1 - s(d))   for a + page   (toward 1)
              s(d) += RELATED_STEP * (1 - s(d))    for a = page   (toward 1; 0 = unchanged)
              s(d) -= UNUSED_STEP * s(d)           for a - page   (toward 0)
          A step is the share of the way to the bound, in [0, 1]: scores stay in [0, 1] without clipping, and a page
          read again moves less each time. Unread pages keep their score. A page can be read again while its score
          stays in the top 10
No query is encoded and no API is called: every number comes from the cached EVIE scores. Computed in float64; scores
rounded to 9 decimals, so that the order (ties: page id) is the same on every machine.
"""

from __future__ import annotations

import numpy as np

from .config import EVIDENCE_STEP, RELATED_STEP, UNUSED_STEP
from .visual_retriever import Scores


def ranked(s: dict[str, float]) -> list[str]:
    """The pages, best score first (ties: page id)."""
    return sorted(s, key=lambda page: (-s[page], page))


class ScoreUpdate:
    def __init__(
        self,
        scores: Scores,
        evidence_step: float = EVIDENCE_STEP,
        related_step: float = RELATED_STEP,
        unused_step: float = UNUSED_STEP,
    ):
        self.scores = scores
        self.steps = (evidence_step, related_step, unused_step)

    def start(self, qid: str, prefix: list[str]) -> dict[str, float]:
        """s_0 over the prefix pages: the EVIE scores min-max normalised over the prefix, in [0, 1]."""
        if not prefix:
            return {}
        evie = np.array([self.scores.score(qid, page) for page in prefix], dtype=np.float64)
        low, high = evie.min(), evie.max()
        s = (evie - low) / (high - low) if high > low else np.full_like(evie, 0.5)
        return {page: round(float(s[i]), 9) for i, page in enumerate(prefix)}

    def update(self, s: dict[str, float], plus: list[str], same: list[str], minus: list[str]) -> dict[str, float]:
        """s after a round whose + pages are `plus`, = pages `same` and - pages `minus` (pages outside s: ignored)."""
        evidence, related, unused = self.steps
        out = dict(s)
        for pages, step, bound in ((plus, evidence, 1.0), (same, related, 1.0), (minus, unused, 0.0)):
            for page in pages:
                if page in out:
                    out[page] = round(out[page] + step * (bound - out[page]), 9)
        return out
