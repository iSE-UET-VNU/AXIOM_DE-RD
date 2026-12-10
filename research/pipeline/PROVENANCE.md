# Blocks 2 and 3: history and reported results

The README describes the current code. This file records the run of blocks 2 and 3 reported on 2026-12-05 (feedback
pipeline v1, then `research/feedback_pipeline/`) and what changed since. Block 1 has its own record: `data_discovery/PROVENANCE.md`.

## History

| Date | Event |
|---|---|
| 2026-12-05 | v1 frozen; reference run with the committed caches (`cache_bundle/`). |
| 2026-12-07 | Accurate retrieval scores the whole adaptive-K prefix (the early-stop rule of the reported run is removed, see below). Refactor: `--handoff`, `--legacy-cache` and the stale `expected.json` removed; prompts moved to `prompts/*.txt` (same bytes, same cache keys, checked by `adaptive_decision/tests/test_prompts.py`); the folder split by block of the pipeline diagram: `accurate_retrieval/` (block 2), `adaptive_decision/` (block 3), `answer.py` + `report.py` + `data.py` here; the command is now `python research/pipeline/run.py answer`. On synthetic data, old and new code give byte-identical results, caches and bundles (except the removed `evie_stop` field of `summary.json`). |
| 2026-12-07 | Verifier + feedback replaced by an adaptive QA block (`adaptive_decision/decision.py`): the reader replies `{answer, status, pages}` (new `answer.txt`), and reads again on EVIE ranks 1-20 when round 1 is not `answered` with a cited page. Removed: the DeepSeek V4 Flash verifier (`verifier.py`, `verifier.txt`, `answer_note.txt`), the re-retrieval with its query (`feedback_retrieval.py`, `evie.py`, the Kaggle EVIE query server, `evie_queries.npz`) and the language detector (the reported version of all of these is `research/feedback_pipeline/` at commit `ed5bee7`). Page text: block-1 text, KDL only for pages whose OCR is weak (no word, or mean PP-OCRv5 line confidence below 80, a threshold not yet chosen on data) or missing. Checked on synthetic data with fake API replies (routes, offline replay identical); **not run on the real data: no result yet.** |
| 2026-12-07 | Round 2 reads re-ranked pages instead of EVIE ranks 11-20: the reader also returns `related` (pages on the subject without the answer; new `answer.txt`), and its verdict re-ranks the unread pages of the adaptive-K prefix (`accurate_retrieval/feedback_ranking.py`: EVIE score + 0.5 × likeness to cited / related pages − 0.5 × likeness to the other pages read, likeness = symmetric mean MaxSim of the cached EVIE 128-D page token vectors; weights not chosen on data). Round 2 = cited pages + 10 new pages. New `run.py feedback-check`: round 1 only, the key gold pages that ranks 1-20 and each weight pair would bring in. Why not a verifier: in v1 its revise branch lowered the labels ([11, 12, 13] → [10, 8, 17] C/P/I) and the re-retrieval with its query needed the Kaggle EVIE server. Checked on synthetic data with fake replies (offline replay identical; with weights 0 / 0 the new pages bring in the same key gold as ranks 11-20); about 0.5-0.8 s of CPU per question not answered at the real page size (~575 tokens per page). **Not run on the real data: no result yet.** |
| 2026-12-07 | The number of rounds is no longer fixed at two: after each round that is not `answered` with a cited page, the verdicts of all the rounds re-rank the unread pages of the prefix again and the reader reads the pages cited so far + 10 new pages. A question stops when a round finds no new cited or related page (`no_progress`, from round 2), no unread page fits (`no_more_pages`) or after `MAX_ROUNDS` = 5 reader calls (a guess, not chosen on data); the final answer is the last round answered or partial, else round 1. `report.md` adds, per round, how many questions reach it, their statuses and labels, and how many stop there. Checked on synthetic data with fake replies (questions stop at rounds 1 to 5; offline replay identical; no question reached the `max_rounds` route there, it is checked by a unit test). **Not run on the real data: no result yet.** |
| 2026-12-07 | Block 3 answers part by part, with a window of 10 pages. The reader replies with the parts the query asks for, each with its answer and the pages it comes from, and the related pages (new `answer.txt`, no status any more). While a part has no evidence page, the pages it did not use leave the window for good, the evidence and related pages stay, the next unread pages in EVIE order take the free places, and the reader answers the missing parts only (`answer_missing.txt`). It stops when every part is answered, a round answers no missing part, no unread page fits, or after 5 reader calls. When a later round answered a part, the same Qwen3-32B writes the final answer from the parts and their evidence pages (`synthesis.txt`); else the round-1 answer is final. Why: re-reading the cited pages + 10 new pages each round mixed mostly unrelated pages into every prompt, and the whole answer was rewritten each round. The likeness re-ranking (`feedback_ranking.py`) leaves the pipeline; `run.py feedback-check` compares it with the EVIE order for filling the second window. Checked on synthetic data with fake replies (windows, routes, synthesis; offline replay identical). **Not run on the real data: no result yet.** |
| 2026-12-07 | Three changes from the published systems compared (TAEC, MAB-DQA, KnowForge, ViDoRe V3). (1) The free places of a later window go in turn to the unread prefix pages most like each missing part (`accurate_retrieval/part_retriever.py`: Qwen3-Embedding-8B of "question + missing part", one call per part, cosine with block 1's cached page vectors; near duplicates at cosine ≥ 0.97 skipped, a guess) instead of the next EVIE pages (`--fill ranking` keeps the old fill). (2) The later-round prompt gives the parts already found with their answers (new `answer_missing.txt`). (3) Block 2 ranks the prefix by reciprocal rank fusion (k 60) of the EVIE and light rankings (`accurate_retrieval/fusion.py`; `--ranking evie` keeps EVIE alone); `report.md` prints R@10 of the three. `feedback-check` compares the fill by part (with and without the duplicate skip) with the ranking order. Checked on synthetic data with fake replies (windows, routes, offline replay identical apart from the live cost). **Not run on the real data: no result yet.** |
| 2026-12-08 | The feedback is now a score update of the ranking list, to keep it simple. The EVIE ranking of the prefix is a distribution (softmax of the EVIE scores standardised over the prefix); after a round that is not complete, the pages read leave it and each unread page gets log p + 1 × likeness to the evidence pages − 1 × likeness to the pages not used (EVIE 128-D MaxSim, min-max normalised; `accurate_retrieval/score_update.py`, from `feedback_ranking.py`; weights and temperature are guesses). The evidence and related pages stay, the most probable unread pages fill the window, the reader gets the same prompt; the last answer is final. Removed: the part retriever (Qwen3-Embedding-8B per missing part), the later-round prompt (`answer_missing.txt`), the synthesis call (`synthesis.txt`), the `no_progress` route, the RRF fusion with the light ranking (`--ranking`, `--fill`): the distribution starts from EVIE alone. `feedback-check` compares weights of the update (0 / 0 = the EVIE order). Checked on synthetic data with fake replies (routes, offline replay identical apart from the live cost). **Not run on the real data: no result yet.** |
| 2026-12-08 | The score update has no page likeness any more, to keep it simplest. Each prefix page has a score, its EVIE score standardised over the prefix (mean 0, sd 1); after a round that is not complete, the pages read move by +1 sd (evidence), 0 (related) or −1 sd (not used), and the next round reads the 10 best scores with text, pages read before included (no kept / dropped sets). A question stops when every part is answered, the next window holds the pages just read (`same_window`, replaces `no_more_pages`) or after 5 reader calls. Removed: softmax, temperature, like / dislike weights, the EVIE 128-D token vectors (`vectors_128.f16` no longer read). `visual_retriever.Scores` also reads `scores.npy` (the newer EVIE cache, `Data-Benchmark/cache/vidore_full_scores_evie45/scores/evie45/skip/`). `feedback-check` compares steps. Not yet run with the reader (no API key here); an oracle run with gold labels is in the session notes. |
| 2026-12-08 | Scores on a fixed scale, updated within it: the EVIE score of each prefix page is min-max normalised to [0, 1] (no z-score, which has no bound, so a fixed ±1 meant a different move for each page). A page read moves toward a bound by a share of the way left: evidence s + 0.5 (1 − s), related unchanged, not used s − 0.5 s; scores stay in [0, 1] without clipping. On the 214 questions the median score of rank 10 is 0.56 and of rank 11 0.55, so a page not used leaves the top 10 after one round in nearly every case. Oracle run with gold labels (perfect reader, 5 rounds, text length ignored): gold pages shown 41.3 % after round 1, 51.7 % after round 2, 62.3 % after round 5 (z-score ±1 before: 49.8 / 60.0; EVIE ranks 1-10, 11-20, … without feedback: 57.2 / 74.4). Not yet run with the reader. |
| 2026-12-09 | Judge model GPT-4o-mini → GPT-6 Luna (`openai/gpt-6-luna`, OpenAI only), same 9-field prompt. GPT-6 Luna is a reasoning model: no temperature, max_tokens 900 → 4000 so its reasoning cannot cut the JSON. Reason: on the full run (tag `score01`) GPT-4o-mini marked 79 of 214 answers Partially Correct; a manual re-reading found 32 of them complete (mostly long vidore answers). Judge cache keys include the model, so earlier judgments stay cached but are not reused. Correct rates before and after this change are not comparable. |
| 2026-12-09 | Reader prompt (`answer.txt`): only the sentence "Keep the answer short when appropriate" removed (an oracle run, gold pages only, left 45 of 65 vidore answers Partially Correct, the judge listing on average 2.7 missing points). Same JSON fields, same parser. Chosen after looking at results on these 214 questions (no separate dev set), so a gain from it is exploratory. |
| 2026-12-09 | Page text: the KDL confidence threshold (`KDL_BELOW_CONFIDENCE` = 80, `--kdl-below`) removed; every page read uses its KDL text, its block-1 text only when the KDL text is empty. Reason: the reader reads at most 10 pages, and in the oracle run (gold pages only) 7 failing answers had the needed text in KDL but not in the block-1 text that the threshold chose. Known cost: KDL turns photo / handwritten regions into a picture marker, so a page that PP-OCRv5 reads well can lose its text (3 failing oracle answers already read with KDL lost it this way). Chosen after looking at these 214 questions; not yet run. |
| 2026-12-09 | Reader prompt (`answer.txt`) and page headers: the reply lists the parts first, each with a word-for-word `quote` of the pages, then writes the answer from all the parts (order `{parts [{part, quote, answer, pages}], answer, related}`, was `{answer, parts, related}`); one part per item when the query asks for several things, a list or a comparison; values, units and names as written; each page in the prompt is headed by its file and page number (`prompts.page_label`). Parser: `quote` kept per part ("" when missing), stored in `answers.jsonl`; the decision still uses only answer and evidence pages. Reason: in the oracle run (gold pages only, 214 questions) 40 of the 85 answers not Correct had the information in the text: points left out when several pages had to be combined, values written on the page not used, the wrong section, hedged answers; 1.44 parts per question. Chosen after looking at these 214 questions; not yet run. |
| 2026-12-09 | Vision reader added as an option (`answer.py --reader vision`; default still `text`): `qwen/qwen4-35b-a3b` through Alibaba ($0.06 / $0.36 per M tokens) reads the 10 page images of the window (PyMuPDF render, JPEG, longest side 1,280 px; `adaptive_decision/page_images.py`) with the same prompt, reply and rounds, no page text. Reason: in the oracle run about 30 of the 85 answers not Correct came from page text lost or broken by parsing (figures, handwriting, tables, formulas). Qwen4-35B-A3B is a new model (weights on Hugging Face 2026-12-03); whether the provider accepts the images is not yet checked. Not yet run. |
| 2026-12-09 | Vision reader `max_tokens` 8,192 → 131,072 (Alibaba's limit for Qwen4-35B-A3B, OpenRouter endpoints). 8,192 was copied from the text reader (where none of 1,194 replies was cut); on the round-1 run of the vision reader (`results/vision_qwen4_r1`, 214 questions: 138 / 58 / 17 C/P/I, 1 timeout) 9 replies stopped at 8,192 tokens after 6,172-7,947 reasoning tokens, so their JSON was cut (2 Correct, 7 Partially Correct on the raw text). Same day, also for the vision reader only: JSON mode (`response_format` json_object, listed by OpenRouter for Alibaba; `|json` added to its cache key, text reader keys unchanged) after 2 replies were not valid JSON (a stray quote, an extra brace), and a timeout of 900 s per attempt instead of 300 s (the call waits for the whole reply; 300 s is about 20k tokens at the ~66 tokens/s measured; 1 question timed out 4 times, 2 others once). The cache key holds max_tokens: every vision reply is new. Rerun 2026-12-09 (`results/v4_vlm_r1`): no reply cut, 0 unparsed with JSON mode. |
| 2026-12-09 | `answer.py --window N`: pages the reader reads per round (default 10 = `decision.WINDOW`, unchanged; `report` writes the window used). R@10 metrics stay at 10. Run: vision reader, round 1 only, window 20 (`results/v4_vlm_r1_w20`). Reason: in `v4_vlm_r1` 38 of 81 answers not Correct had only some gold pages in ranks 1-10, and EVIE R@20 is 76.4 against 67.4 at R@10. Window 20 chosen after looking at these 214 questions: exploratory. Same day, window 30 (`results/v4_vlm_r1_w30`) to see whether the gain of 20 levels off (EVIE R@30 80.0). |
| 2026-12-09 | Default reader text → vision (`answer.py --reader`, default `vision`), with `VISION_WINDOW` = 20 pages a round (`--window`; the text reader keeps 10). Round 1, 214 questions, judge GPT-6 Luna: Correct 133 (10 pages, `v4_vlm_r1`), 154 (20, `v4_vlm_r1_w20`), 152 (30, `v4_vlm_r1_w30`); paired bootstrap 10→20 +9.8 points [5.1, 15.0], 20→30 −0.9 [−5.1, 3.3]; cost $0.19 / $0.60 / $0.64. Chosen after looking at these 214 questions: exploratory. MAX_ROUNDS unchanged (5); the rounds after the first were not run with the vision reader. |

To rerun the code of the reported run, in a separate worktree (the KDL and EVIE files must be reachable, see README.md):

```bash
git worktree add ../axiom_ed5bee7 ed5bee7
cd ../axiom_ed5bee7 && python research/feedback_pipeline/run.py all   # offline, $0; ends with
                                                                       # "Reproduction check vs expected.json ...: MATCH"
```

## Why the reported run is not a reference any more

1. **Its input inherits a test leak.** It reads `data_discovery/outputs/data_discovery_output.jsonl`, made with a
   decomposition prompt that quoted test strings (see `data_discovery/PROVENANCE.md`; the decomposition has since been
   removed from block 1).
2. **Its accurate retrieval used constants tuned on the test set.** Port of `VisualBranch` in
   `ondemand/adaptive/branches/visual.py` (branch `adaptive`, commit `b2a79db`; run `dd_handoff_214`, setting
   `visual:evie:skip_blank+ppocrv5+stop:10`, refine_k `fixed:10`). Order: the prefix pages of the documents that own the
   first 10 prefix pages, then the other prefix pages, in light order; pages scored one at a time; a page "enters" when
   fewer than 10 are scored or it beats the 10th score; stop after 10 pages in a row that do not enter. `WINDOW = TOP =
   STOP = 10` came from a grid on the same 214 questions, and the rule can skip a gold page that sits late in the
   prefix or in a file outside the first-10 window. It scored 30.84 pages per question on average; the current code
   scores all of them (58.86).

3. **Its block 3 was the verifier + feedback loop**, replaced since by the adaptive QA block, with a new reader prompt
   and other page text. No reader prompt of the current code is in `cache_bundle/`: the first run needs `--online`.

## Reported run (2026-12-05, 214 questions)

Accurate retrieval: mean K 58.86, mean 30.84 pages scored, R@10 71.13 (all gold levels); top 10 equal to the
teammate's `dd_handoff_214` run on 214/214 questions.

| | Correct / Partially / Incorrect | Correct | Median words |
|---|---|---:|---:|
| pass 1 (KDL full pages) | 145 / 49 / 20 | 67.8 % | 59.5 |
| after feedback | 148 / 47 / 19 | 69.2 % | 61.0 |

- Difference: +1.4 Correct points, 95 % CI [−1.87, +4.67] (paired bootstrap), not significant. 8 fixed, 5 broken.
- Verifier verdicts: ok 142, missing_evidence 42, revise_answer 29, unparsed 1.
- Branch E: 37 re-answered, C / P / I 16 / 12 / 9 → 18 / 10 / 9; key gold pages in context 74.4 % → 75.1 %. The other 5
  missing_evidence questions got the same 10 pages back.
- Branch R: 29, 10 / 14 / 5 → 11 / 14 / 4.
- Correct by source: Physics 64 → 64, Industrial 43 → 44, OHR 38 → 40.
- 128-D MaxSim re-retrieval on the 214 original questions: R@10 70.80 (vs 71.13 with the 2048-D replay).
- Cost of a run without cache: 772 calls (280 reader, 278 judge, 214 verifier), about $0.48 (reader $0.20, verifier
  $0.21, judge $0.07).

Same reader, prompt and judge, other contexts: PP-OCRv5 full pages 143 / 49 / 22 (66.8 %, median 57 words); the
teammate's ChunkRank on KDL text (`fixed:512:128`, 0.3 BM25 + 0.7 text-embedding-3-small, top 10 chunks) 147 / 49 / 18
(68.7 %) in pass 1, but 142 / 56 / 16 after feedback (4 fixed, 9 broken), which is why v1 uses full pages.

### Caveats

- **Within noise.** One generation per prompt; regenerating flips several borderline labels, so differences below about
  3–4 Correct points are not reliable.
- **Chosen after seeing results.** The re-retrieval variants tried on the same 42 questions (merge old + new pages, add
  1–3 pages from a missing-info query, replace) all gave +0.9 to +1.9 points; "replace" (+1.4) was kept because its
  output stays a top 10.
- **The verifier is the bottleneck.** 30 of its 71 flags are on answers the judge marks Correct, and they produce the
  broken answers. 20 of the 42 missing_evidence questions were already Correct.
- **Judge-specific.** Compare Correct rates only under the same judge model with this judge prompt (GPT-4o-mini until 2026-12-09), and report median words: the
  judge rewards longer answers.

## Reference files (as stored in git, LF line ends)

| File | Size | SHA-256 |
|---|---:|---|
| `data_discovery/outputs/data_discovery_output.jsonl` (leaky-prompt run) | 2,477,206 B | `3a7e154f6f53c8cb8b5d9bce76af8ee195dd9405d69d8d44322bd55e612a9014` |
| `data_discovery/inputs/queries.jsonl` | 147,602 B | `3cd8c951d6eb75976e3d69a344168051b8a6e174c5c0de316beafa2680b2ffaa` |
| `data_discovery/inputs/qrels.jsonl` | 125,056 B | `cd481054bedbd6565eecee347f00dfc9e4c0379b6b1e42f8b06af2915bd6b6e9` |
| `adaptive_decision/cache_bundle/llm_cache.jsonl.gz` (every LLM reply of the reported run) | 219,913 B | `172fa999eada8d549b3617dbd8c8452619ad34b73f31eb159f314ce6709ff83b` |
| `accurate_retrieval/cache_bundle/evie_queries.npz` (its 42 re-retrieval queries; removed 2026-12-07, at `ed5bee7` as `research/feedback_pipeline/cache_bundle/evie_queries.npz`) | 588,346 B | `51bda45038f758ac1799d5fd08eb979897b96a3af7a3e7b993f524ff48e2d32b` |

Earlier versions of the README listed hashes of CRLF checkouts for the first three files (`ab68c312...`, `9b53f34d...`,
`b53de3fb...`); they are the same contents.

The teammate's handoff file `data/qa_handoff_dd_evie_grid_20261114/qa_handoff/dd_handoff_214/retrieval_for_qa.jsonl`
(sha256 `0ade36315a15dbda2dec73bf7eca3eae5c013144934a6657ed5335b0b25bf920`) was used to check the early-stop port.

## Prompt sources

- `answer.txt`: `ANSWER_PROMPT` of `ondemand/qa.py` on `origin/adaptive` (pinned QA prompt of
  `run_adaptive_accurate_qa.py`), used as is in the reported run; since 2026-12-07 its last line ("Output the answer
  only.") is replaced by the JSON reply with a status. Since 2026-12-09 without "Keep the answer short when appropriate", and the reply lists the parts with a quote before the answer (see the change log).
- Reported run only (removed 2026-12-07): `verifier.txt` (`research/answer_feedback/verifier_dev.py` `PROMPTS["v1"]`),
  `answer_note.txt` (`research/answer_feedback/feedback_v1.py`).
- `judge.txt`: `gpt4o_mini_structured` on `origin/adaptive` (9-field "new judge" prompt).
