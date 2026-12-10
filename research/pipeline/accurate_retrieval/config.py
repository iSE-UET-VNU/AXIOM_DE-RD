"""Paths and fixed parameters of accurate retrieval."""

from __future__ import annotations

# EVIE score cache (not in git): a folder with the question x page score matrix (scores.npy, or scores_2048_v2.npy in
# the older cache) + query_ids.json + page_ids.json. Relative to the repo root.
DEFAULT_EVIE_VECTORS = "data/evie_v2_vectors_dd_handoff_214/evie_v2_vectors"

TOP = 10  # pages read per round by block 3 (the pipeline's "Top-10")

# Score update (score_update.py). The score of a page is its EVIE score min-max normalised over the prefix of the
# question, in [0, 1]. After each round of block 3, a page read moves toward a bound by a share of what is left:
#   + evidence  s += EVIDENCE_STEP * (1 - s)   = related  s += RELATED_STEP * (1 - s)   - unused  s -= UNUSED_STEP * s
# so scores stay in [0, 1] with no clipping (step 1: straight to the bound). The next round reads the 10 best scores.
# Guesses, not chosen on data (`run.py feedback-check` shows other steps).
EVIDENCE_STEP = 0.5
RELATED_STEP = 0.0
UNUSED_STEP = 0.5
