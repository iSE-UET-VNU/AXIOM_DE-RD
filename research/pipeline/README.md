# AXIOM pipeline

The three blocks of the pipeline diagram, one folder each, on the 214-question benchmark (Physics 79, Industrial 75,
OHR 60). History and reported results: `data_discovery/PROVENANCE.md` (block 1) and [PROVENANCE.md](PROVENANCE.md)
(blocks 2 and 3).

```text
1 DATA DISCOVERY        data_discovery/
  light preparation       light_preparation/page_text.py       PDFs -> page text (pdf-inspector, PP-OCRv5 on pages without text)
                          light_preparation/prepare_data.py    page text -> Qwen3-Embedding-8B page vectors
  light retrieval         light_retrieval.py                   question: Qwen3-Embedding-8B + file score -> top-5 files -> top-100
  adaptive selection      adaptive_selection.py                XGBoost on the top-100 score curve -> top-k light pages
        | outputs/data_discovery_output.jsonl (selected_pages)
2 ACCURATE RETRIEVAL    accurate_retrieval/
  visual retriever        visual_retriever.py                  EVIE-4.5B ranks the top-k pages; block 3 reads 1-20
  score update            score_update.py                      score of each prefix page = EVIE min-max to [0, 1];
                                                               after each round a page read moves half way to 1
                                                               (evidence) or to 0 (not used)
3 ADAPTIVE DECISION     adaptive_decision/
  page images             page_images.py                       PDF page -> JPEG (longest side 1,280 px)
  answer generation       answer_generation.py                 Qwen4-35B-A3B on 20 page images -> {parts + quote +
                                                               evidence pages, answer, related}
  (--reader text)         parsing/kdl_pages.py, ../data.py     KDL page text (light text when KDL has none) of 10
                                                               pages -> Qwen3-32B, same prompt and reply
  decision                decision.py                          every part with evidence -> final; else the scores
                                                               are updated and the reader reads the 20 best scores;
                                                               same prompt; up to 5 rounds

answer.py   runs blocks 2 and 3 for every question; report.py   labels round 1 / final; data.py   inputs of blocks 2-3
feedback_check.py   round 1 only: the key gold pages the second window brings in, for several steps of the update
common/     .env, JSON files, OpenRouter, benchmark folder and work folder
```

## Run

Python 3.9+, from the repo root:

```bash
pip install -r research/pipeline/data_discovery/requirements.txt
python research/pipeline/run.py pages extract|export-ocr|merge-ocr   # block 1 prepare data (only to rebuild page text)
python research/pipeline/run.py kdl                    # block 3 parsing (only to rebuild KDL text; vLLM server)
python research/pipeline/run.py discovery [--live]     # block 1 -> data_discovery/outputs/
python research/pipeline/run.py check                  # inputs of blocks 2 and 3 present? sizes and sha256
python research/pipeline/run.py answer --benchmark DIR [--online]  # blocks 2 and 3 -> results/<tag>/ (git-ignored); page images
python research/pipeline/run.py answer --reader text [--online]   # KDL page text, Qwen3-32B, 10 pages a round
python research/pipeline/run.py feedback-check [--online]  # round 1 only: which pages should window 2 bring in?
python research/pipeline/run.py all [--online]         # all three blocks
python -m pytest research/pipeline
```

Without `--live` / `--online` every model call is replayed from the caches (`data_discovery/cache/`,
`adaptive_decision/cache*/`); a missing entry stops the run and names it. Live calls need `OPENROUTER_API_KEY` in the
environment or the repo `.env` (never commit it).

**`data_discovery/outputs/` was rewritten on 2026-12-09 by the current code** (see `data_discovery/PROVENANCE.md`);
results of blocks 2-3 made on the older lists are in `results/old_block1_20261114/`. **`adaptive_decision/cache_bundle/`
is out of date**: it comes from the reported runs, which used a query decomposition with a prompt that quoted test strings (removed since), an EVIE
early-stop rule tuned on the test set and the verifier + feedback loop (see the PROVENANCE files). `discovery` reruns
without any API call; `answer` then needs `--online`: the reader prompt changed, so no reply is cached. Round 1 of the
adaptive QA block was run on the 214 questions (`results/v4_vlm_r1*`, vision reader; `results/v3_text_r1`, text reader;
PROVENANCE.md); the rounds after the first have not been run with the current code.

## Data not in git

| File | Block | Default path (repo root) | Details |
|---|---|---|---|
| Page text `pages_ppocrv5.jsonl` | 1, 3 | `data/work/adaptive_routers_handoff/.../light_prep/pages_ppocrv5.jsonl` | `data_discovery/README.md` |
| Page vectors `dense_qwen8b_ppocr_pages.npy` | 1 | `data/work/Cached-Ondemand-Eval/.../light_v2/dense_qwen8b_ppocr_pages.npy` | `data_discovery/README.md` (rebuild with `--live`) |
| EVIE folder `evie_v2_vectors/` (question × page scores) | 2 | `data/evie_v2_vectors_dd_handoff_214/evie_v2_vectors/` | `accurate_retrieval/README.md` |
| KDL page text `kdl_pages.jsonl` | 3 | `data/work/Cached-Ondemand-Eval/data/work/ondemand_v2/ef7f11811803/kdl/kdl_pages.jsonl` | `adaptive_decision/README.md` |
| Benchmark PDFs + `documents.jsonl` | 1, 3 (rebuild only) | `data/raw/0.1. BENCHMARK/` (`--benchmark`) | used by `pages` and `kdl` |

## Differences from the diagram

- **Run beforehand, not by `discovery` / `answer`.** Prepare data (`run.py pages`) and KDL parsing (`run.py kdl`)
  are commands of their own; the blocks read their output files. The PP-OCRv5 inference and the EVIE page encoder
  (branch `adaptive`) are not in this repo. New questions or pages need those steps first.
- **Adaptive selection** predicts K with a calibrated regressor, `K = clip(round(pred * scale + margin), 1, 100)`, out
  of fold; it does not cut at the true last gold index (that is only the training label).
- **No prepare query.** The Qwen3-32B query decomposition was removed (gain within noise, 90 % of the block's online
  time); the embedding model reads the question itself.
- **No BM25.** Light retrieval is the Qwen3-Embedding-8B score alone (with file prior and file score); see
  `data_discovery/PROVENANCE.md`.
- **No verifier; the feedback is a score update of the ranking list.** The reader answers part by part, each part
  with the numbers of the pages it comes from, and names the pages on the subject without any part (`related`). Every
  part with an answer and a valid page ends the question. Otherwise the scores of the ranking list are updated. Each
  prefix page has a score in [0, 1]: its EVIE score min-max normalised over the prefix. A page read moves toward a
  bound by a share of the way left: evidence s + 0.5 (1 − s), related unchanged, not used s − 0.5 s (steps are
  guesses), so scores stay in [0, 1]. The next round reads the 10 best scores with
  text (at most 60,000 characters), pages read before included, with the same prompt. This repeats until every part
  is answered, the 10 best scores are the pages just read (`same_window`), or 5 reader calls are done (a guess); the
  last answer is final. No query is rewritten, no page outside the prefix is read, no model is added, no page is
  compared with another (`accurate_retrieval/score_update.py`, `adaptive_decision/decision.py`).
- **KDL text for every page read** (`--reader text`). The text reader reads at most 10 pages, so every page is read with its KDL text; a
  page whose KDL text is empty (151 of 5,091) falls back to its block-1 text (pdf-inspector, PP-OCRv5 on scanned
  pages). The KDL text is read from the pre-parsed file.
- **Answers are judged** by GPT-6 Luna against the reference answers (evaluation only, not part of the decision).

## Other folders of research/

Earlier research code (`research/experiments/`, `research/baselines/` with the hierarchical BM25 baseline, the first
`research/data_discovery/`, `research/query_preparation/`, `research/adaptive/`) was removed on 2026-12-07 and is in
commit `ed5bee7`. The page-text and KDL steps of `research/baselines/hierarchical_light/ondemand/` now live in
`data_discovery/light_preparation/page_text.py` and `adaptive_decision/parsing/`.
