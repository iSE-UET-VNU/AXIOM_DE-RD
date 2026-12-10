# Data discovery: history and reported results

The README describes the current code. This file records where the folder came from, the result reported on
2026-11-14 and why that result is no longer the reference.

## History

| Date | Event |
|---|---|
| 2026-11-14 | Bundle `data/work/data_discovery_handoff_20261114/` shared with the team. Result produced with `python run_all.py --live` (Qwen3-32B on DeepInfra, reasoning off). |
| later | Copied to `research/data_discovery_qwen/`; only the repo-root lookup changed. `outputs/` reproduced byte for byte. |
| 2026-12-06 | Test leak found in the decomposition prompt (below). |
| 2026-12-07 | The leaky prompt is replaced by a clean one and the dataset-specific `BOILER` post-processing rule is removed. Refactor: the prompt moved to `prompts/query_decomposition.txt`; the folder moved to `research/pipeline/data_discovery/` (block 1 of `research/pipeline/`), `run_all.py` became `python research/pipeline/run.py discovery`, shared helpers moved to `research/pipeline/common/`. On synthetic data, old and new code give byte-identical outputs and caches (apart from timings and the prompt label in `metrics.json` / `timings.json`). |
| 2026-12-07 | **Query decomposition removed** (Qwen3-32B "prepare query", its prompt, cache, tests and `query_preparation.jsonl`): BM25 now runs on the full question. Its only measured gain was +0.79 R@20 / +0.56 R@10 with the leaky prompt (below; Physics R@10 −0.97), it was never measured with the clean prompt, and it was 90 % of the online time of the block. The new chosen setting is the former ablation row "BM25 on the full question, top-5 files". On synthetic data the new code gives byte-identical `light_retrieval_top100.jsonl`, `adaptive_k.jsonl`, model and calibration to the old code with BM25 on the full question. The block needs no LLM and no API call when the question vectors are cached. |
| 2026-12-07 | **BM25 removed** (with its `enfr` analyzer, page-language detection and the rank-matched language routing; `PyStemmer` and `scipy` are no longer required). Light retrieval is now the Qwen3-Embedding-8B score with the file prior, file score and top-5 file cut. Decided without a measurement on the current setting: the only figure is from the earlier merged run (text-embedding-3-small, Tesseract text, 3 files), where BM25 added +2.0 R@10 / +1.6 R@20 to the embeddings (52.37 vs 50.35 R@10; AGENTS.md), while BM25 alone scored 33.49. Rerun `discovery` to get the new numbers. On synthetic data the new code is byte-identical to the old code with `BM25_WEIGHT = 0`. |
| 2026-12-09 | `outputs/` rewritten by the current code (`run.py discovery`, replay from the cached page and question vectors, no API call): light retrieval R@10 62.24, R@20 73.22, R@100 89.08 (was 67.36 / 78.11 / 93.16 with the leaky query decomposition + BM25); adaptive K mean 58.12, prefix recall 86.69. Top-k overlap with the old lists at the same k: 79.5 %. The stale `query_preparation.jsonl` was removed. Blocks 2 and 3 results made on the old lists were moved to `../results/old_block1_20261114/`. |

To rerun the code of the reported result, in a separate worktree (the corpus files must be reachable, see README):

```bash
git worktree add ../axiom_ed5bee7 ed5bee7
cd ../axiom_ed5bee7/research/data_discovery_qwen && python run_all.py   # replays from cache/; ends with
                                                                         # "reproduction check ...: OK, all 10 numbers match"
```

## Why the reported result is not a reference any more

**Leaky prompt.** The decomposition prompt of the reported run (`PROMPT_V3` in the old `common.py`) quoted strings taken
from or modelled on test questions: the multi-word names `R-12 HSV`, `globe valve`, `Jet B`; the "NEVER topic" list
(`safety risks`, `accountability`, `hazard mitigation`, ...); the collection phrase `USAF technical manuals and orders`;
and a first example modelled on `vidore_industrial::189`. Questions involved: `vidore_industrial` ::1, ::4, ::41, ::58,
::61, ::71, ::74, ::77, ::147, ::152, ::189, ::192, ::199, ::202, ::226. The current prompt keeps the same rules and JSON
with invented examples; `tests/test_prompt_clean.py` checks that none of its quoted strings occur in the 220 questions
or the document metadata.

**Dataset-specific post-processing.** The `BOILER` regex forced pieces like "as per the USAF technical manuals and
orders" to DISCARD whatever the LLM said. It changed the BM25 text of 4 questions (`vidore_industrial::102`, `::118`,
`::236`, one OHR question). The current code only removes duplicates across layers.

**Until 2026-12-09 the `outputs/` came from that run**, and blocks 2 and 3 (`research/pipeline/answer.py`) read
`outputs/data_discovery_output.jsonl`, so their numbers up to that date inherit the leak too. On 2026-12-09 `discovery`
was rerun with the current code (replay, no API call) and rewrote `outputs/` (row below).

## Reported result (2026-11-14, leaky prompt, 214 questions)

### Light retrieval (% / nDCG × 100)

| Setting | R@10 | R@20 | R@100 | nDCG@10 | nDCG@20 | File recall@5 |
|---|---:|---:|---:|---:|---:|---:|
| **Chosen, all** | **67.36** | **78.11** | **93.16** | **62.82** | **66.28** | **97.66** |
| Chosen, Physics (79) | 59.91 | 77.27 | 97.76 | 55.84 | 61.89 | 100 |
| Chosen, Industrial (75) | 50.44 | 61.50 | 82.85 | 48.27 | 51.40 | 93.33 |
| Chosen, OHR (60) | 98.33 | 100 | 100 | 90.20 | 90.65 | 100 |
| Ablation: BM25 on the full question, whole corpus | 66.73 | 77.26 | 92.64 | 62.06 | 65.46 | – |
| Ablation: BM25 on the concepts, whole corpus | 67.34 | 78.11 | 93.39 | 62.78 | 66.26 | – |
| Ablation: BM25 on the full question, top-5 files (no LLM) | 66.80 | 77.32 | 92.54 | 62.13 | 65.52 | – |

The ablation "full question, top-5 files" needs no LLM call and is not affected by the leak: R@20 77.32, only 0.79
below the chosen row (Industrial −2.47). The leak can account for part or all of that gap.

### Adaptive K (nested out-of-fold)

| Policy | Source | Mean K | Median K | p90 K | Prefix recall | Prefix precision | Prefix nDCG |
|---|---|---:|---:|---:|---:|---:|---:|
| **Adaptive K** | **All** | **58.86** | 57.0 | 100 | **90.82** | 6.79 | **71.03** |
| Adaptive K | Physics | 62.01 | 62.0 | 87 | 92.49 | 10.50 | 68.11 |
| Adaptive K | Industrial | 77.03 | 84.0 | 100 | 81.71 | 5.55 | 58.42 |
| Adaptive K | OHR | 31.98 | 29.5 | 45 | 100 | 3.46 | 90.65 |
| Fixed K = 50 | All | 49.34 | 50 | 50 | 87.37 | 7.41 | 69.78 |
| Fixed K = 100 | All | 96.20 | 100 | 100 | 93.16 | 4.41 | 71.81 |

Deployment calibration of that run: scale 1.50, margin 15.

### Query preparation

SCOPE / TOPIC / ANCHOR present in 107 / 176 / 170 questions; BM25 fell back to the full question 4 times; 0 LLM failures.
Decomposition latency (DeepInfra, 220 calls): median 1.88 s, mean 2.04 s, p90 2.82 s, max 5.19 s; 29.6 s for 220
questions with 16 workers; $0.022.

### Timings

| Step | Time |
|---|---|
| pdf-inspector | 27.4 s for 5,091 pages (5.4 ms/page) |
| PP-OCRv5 | about 0.9 s/page (render + OCR), 881 pages |
| Page embedding | 1,199 s for the corpus (about 0.24 s/page, batch 32) |
| Replay: load pages + BM25 + vectors + language detection | 2.5 s |
| Query embedding | 0.19 s/question |
| Light retrieval | 5 ms/question (BM25 0.4, dense 2.2, fusion + file score + cut 1.4) |
| Adaptive K | features 0.13 ms, prediction 0.2 ms (single question); nested-OOF training 1.5 s; final fit 0.07 s |

Online time per question: about 2.1 s, 90 % of it the LLM call; about 0.2 s without query decomposition.
Per-run details: `provenance/original_run_timings.json`.

## Design choices (measured on the same benchmark, 220 questions, research scripts)

| Change | Gain |
|---|---|
| Qwen3-Embedding-8B, one vector per page (vs text-embedding-3-small on 512-word chunks) | +5.9 R@20 |
| Rank-matched language routing | R@20 unchanged, R@10 +2.4 (Physics +6.6) |
| File score | +0.8 R@20, +1.7 R@100 |
| BM25 on the decomposition | +0.8 R@20 (Industrial +2.5); obtained with the leaky prompt |
| Top-5 file cut | no loss vs the whole corpus |

The previous light retrieval (te3s, `light_run_top100`) scored R@20 71.28; the previous adaptive K scored mean K 57.70,
prefix recall 86.92 (220 questions).

Tried and not kept: Qwen3-32B with thinking (about 33 s/question, no gain); dense on the concatenated concepts (R@20 −2);
BM25 on ANCHOR only (R@20 −2.8); hard cut to the top 3 files (R@20 −1, Physics −3.2); table-of-contents or title scores
for file selection (no gain); a top-3 sufficiency check by Qwen3-32B before adaptive K (YES on 73 % of questions,
Physics and Industrial lose most gold pages); plain language routing (cross-language pages get dense only; inflates
French pages in OHR).

All these choices were made after looking at results on this benchmark. Only the file-score weight and the adaptive-K
model were chosen by cross-validation. Treat the light-retrieval numbers as optimistic.

## Sources

- `provenance/build_bundle.py`: where every input and cache file came from (author's machine paths; a record, not a
  script to run).
- Research scripts (220 questions, an earlier unpinned decomposition run; some are local, not committed):
  `research/query_preparation/qwen_baseline.py`, `qwen_keyword_bm25.py`, `qwen_file_cut.py`, `qwen_export_top100.py`,
  `qwen_adaptive_k.py`; `three_layer_decompose.py --version three_layer_v3 --model qwen/qwen3-32b --all-sources`;
  summary `research/query_preparation/results/qwen_setting/SUMMARY_2026-11-14.md`.
- Adaptive-K protocol: `research/experiments/evaluate_reranker_adaptive_k_20261026.py`.
- An earlier run with an unpinned provider differed on 53/220 decompositions; retrieval moved by at most 0.6 points.
