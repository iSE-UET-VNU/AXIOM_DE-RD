# Block 2 - Accurate retrieval

EVIE-4.5B V2 (blank image squares skipped) ranks every page of the adaptive-K prefix of block 1; block 3 reads ranks
1-10. Each prefix page keeps a score, which block 3 moves after each round by what the reader used and did not use;
the next round reads the 10 best scores (`score_update.py`). Run through `python research/pipeline/run.py answer` (see
`../README.md`).

| File | Role |
|---|---|
| `visual_retriever.py` | every prefix page scored with the cached EVIE scores, sorted by (-score, page id) |
| `score_update.py` | the score of each prefix page and its update after a round (below) |
| `config.py` | EVIE folder default path, TOP = 10, EVIDENCE_STEP = 0.5, RELATED_STEP = 0, UNUSED_STEP = 0.5 |

**Scores are cached, not computed.** The score matrix must cover every question and every prefix page; a new question
or page needs the EVIE page encoder on a GPU (branch `adaptive`: `ondemand/adaptive/services/evie.py`,
`colab/evie_encode.sh`).

**Score update (no query encoded, no API call, no page-to-page likeness).**

```text
start    s(d) = (EVIE(d) - min) / (max - min) over the prefix pages of the question, in [0, 1] (equal scores: 0.5);
         round 1 reads the top 10
update   the reply labels the pages read: + evidence, = related, - unused; each moves toward a bound by a share of
         the way left:
             s(d) += EVIDENCE_STEP * (1 - s(d))   for a + page   (0.5: half way to 1)
             s(d) += RELATED_STEP  * (1 - s(d))   for a = page   (0: unchanged)
             s(d) -= UNUSED_STEP   * s(d)         for a - page   (0.5: half way to 0)
         unread pages keep their score; scores stay in [0, 1] without clipping, and a step of 1 goes straight to the
         bound
next     the 10 best scores with text; a page read before comes back while its score stays high
```

Every question has the same scale (best prefix page 1, worst 0), so a step means the same for every question. On the
214 questions (newer EVIE cache) the median score of rank 10 is 0.56 and of rank 11 0.55: with UNUSED_STEP = 0.5 even
the best page (1 -> 0.5) leaves the top 10 once not used, unless few pages are left. The steps are guesses, not chosen
on data: `run.py feedback-check` shows what the second window brings in with other steps. Computed in float64, scores rounded to 9 decimals, so that the order
(ties: page id) is the same on every machine. The earlier re-retrieval with the verifier's query (128-D MaxSim of a new
query, EVIE query server on Kaggle) was removed on 2026-12-07; its reported version is `research/feedback_pipeline/`
at commit `ed5bee7` (`evie.py`, `kaggle_evie_server.ipynb`).

## EVIE folder (not in git)

Default `data/evie_v2_vectors_dd_handoff_214/evie_v2_vectors/` (EVIE cache of run `dd_handoff_214`); override with
`--evie-vectors`. Ask the maintainer for the shared-drive copy. The score matrix is `scores.npy` when present, else
`scores_2048_v2.npy` (the older cache). The 128-D token vectors (`vectors_128.f16`, `vectors_index.jsonl`) are no
longer read.

The newer cache `Data-Benchmark/cache/vidore_full_scores_evie45/scores/evie45/skip/` (EVIE-4.5B revision `498388f`,
skip-blank, 2,484 questions × 19,661 pages, float32; Tesla T4) holds the 214 questions and every prefix page:

| File | Size | SHA-256 |
|---|---:|---|
| `scores.npy` | 195,351,824 B | `a30bb2285bb0f139be357e326692a818cc1b257514aa55be54f24039754484e9` |
| `query_ids.json` | 56,781 B | `5f77689c4ba979d1e4a30b5e1ebabad00d2bce65a4815747c0442ea9c82e7465` |
| `page_ids.json` | 974,242 B | `342636cf64cd68e7ddd58d4b808045c5f6bcda365937bf18c27886a1ef37eb92` |

The older default folder:

| File | Size | SHA-256 | Used by |
|---|---:|---|---|
| `scores_2048_v2.npy` | 4,358,024 B | `77cc77f099cf6ada458f2d59bbe10f2f1bb8a2d81062d4fa7daad6e3d6031ba7` | visual retriever, score update (214 × 5,091) |
| `query_ids.json` | 6,740 B | `bac083c4a1e559df8ac3794f77961906ef27e3962a68dcec174bd66ccf8e6dad` | rows of the score matrix |
| `page_ids.json` | 259,713 B | `fbe07437c572d02266784e3c16a70f605b20098f219339bc5b2a693008a4eafa` | columns of the score matrix |
| `vectors_128.f16` | 748,211,456 B | `b60549772b068c3276a3240b54b74a415057d64f238686a79c15535c7ff0e550` | not read any more (token vectors of the 5,091 pages, float16) |
| `vectors_index.jsonl` | 482,081 B | `03075f11437add0a6f60e921d444ec7eb190ad154760a9889bb150cbe8e36ec0` | not read any more (page id -> offset, rows) |
