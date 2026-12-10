# Block 1 - Data discovery (Qwen setting)

The first block of the AXIOM pipeline (`research/pipeline/`, see its README for the whole pipeline): for each question, a short ranked list of candidate pages for
accurate retrieval. History, the result reported on 2026-11-14 and its known problems: [PROVENANCE.md](PROVENANCE.md).

```text
1. light preparation   corpus: page text (pdf-inspector + PP-OCRv5) -> Qwen3-Embedding-8B page vectors
2. light retrieval     question (Qwen3-Embedding-8B vector) -> top-5 files -> up to 100 ranked pages
3. adaptive selection  XGBoost chooses K per question; the first K pages are passed on
   ---> block 2, accurate retrieval: research/pipeline/accurate_retrieval/
```

One model in this block, Qwen3-Embedding-8B. The Qwen3-32B query decomposition ("prepare query") and BM25 were removed
on 2026-12-07 (PROVENANCE.md).

> **`outputs/` was rewritten on 2026-12-09** by the current code (no query decomposition, no BM25; replay from the cached
> vectors, no API call): R@10 62.24, R@100 89.08, mean K 58.12, prefix recall 86.69. The 2026-11-14 outputs (leaky
> query decomposition + BM25: R@10 67.36, R@100 93.16) are no longer in the folder; see PROVENANCE.md.

## Run

Python 3.9+, from the repo root (the code imports `research.pipeline.common`):

```bash
pip install -r research/pipeline/data_discovery/requirements.txt
python research/pipeline/run.py discovery           # no API call: question vectors from cache/
python -m pytest research/pipeline/data_discovery/tests
```

| Option | |
|---|---|
| `--live` | call OpenRouter (Qwen3-Embedding-8B) for vectors missing from `cache/`: new questions, or page vectors |
| `--pages FILE`, `--page-vectors FILE` | corpus files elsewhere (also env `DD_PAGES`, `DD_PAGE_VECTORS`; `DD_REPO` = checkout holding `data/work/`) |
| `--no-ablations` | skip the ablation row of `metrics.json` (whole corpus, no file cut) |

The API key is read from the environment or a `.env` file (git-ignored). Never commit it.
If `expected.json` exists, the run ends with a check of the main metrics against it (tolerance 0.011):
`{"light_retrieval": {"R@10": ...}, "adaptive": {"prefix_recall": ...}}` with the key names of `metrics.json`.

## Corpus files not in git

| | Page text | Page vectors |
|---|---|---|
| File | `pages_ppocrv5.jsonl` (`page_id`, `doc_id`, `text`) | `dense_qwen8b_ppocr_pages.npy`, float32, 5,091 × 4096 |
| Size, SHA-256 | 11,139,236 B, `4344de3b7f9110949d80bea1b0b133c5424f9146dcd7563b682bad572ac5c6f4` | 83,411,072 B, `12c6fab5d689e350cd3132e271b69e314fa9fb09101af61b89fcbc25c47b67d7` |
| Default path (repo root) | `data/work/adaptive_routers_handoff/adaptive_routers_handoff/data/work/ondemand_v2/ef7f11811803/light_prep/pages_ppocrv5.jsonl` | `data/work/Cached-Ondemand-Eval/data/work/ondemand_v2/ef7f11811803/light_v2/dense_qwen8b_ppocr_pages.npy` |
| Source | team archive `adaptive_routers_handoff.zip` (2026-10-19), or rebuild (below) | ask the author, or rebuild with `--live` (about 20 min, $0.02, needs `tiktoken`) |

Block 3 reads the page text too (`run.py answer --pages`, same default): the reader gets it for every page except
those whose OCR is weak (`ocr_word_count` 0 or `ocr_mean_confidence` below `--kdl-below`), which get KDL text.

**Rebuilding the page text** (`light_preparation/page_text.py`, from the benchmark folder: `documents.jsonl` + PDFs,
`--benchmark`, default `data/raw/0.1. BENCHMARK`). Needs `pdf-inspector>=0.2.6,<0.3` and `PyMuPDF`. Outputs go to
`data/work/ondemand_v2/<fingerprint>/` (`ef7f11811803` for this benchmark).

```bash
python research/pipeline/run.py pages extract    --benchmark DIR   # pdf-inspector (about 30 s) -> light_prep/pages_pdf_inspector.jsonl
python research/pipeline/run.py pages export-ocr --benchmark DIR   # the 881 pages that need OCR, one PDF each -> upload/light_ocr_bundle.zip
#   PP-OCRv5 (doc model) on that zip, outside this repo -> zip with light_ocr_ppocrv5_doc.jsonl (+ light_ocr_boxes_ppocrv5_doc.jsonl)
python research/pipeline/run.py pages merge-ocr  --benchmark DIR --results ZIP  # -> light_prep/pages_ocr_ppocr.jsonl; pass it with --pages
```

The PP-OCRv5 inference code is not in git. The rebuilt file has not been compared with `pages_ppocrv5.jsonl` (that
needs the real PP-OCRv5 outputs); on the downloaded benchmark the OCR selection gives the same 881 pages as the reported
run. The reported run also ran Tesseract on these pages before PP-OCRv5; PP-OCRv5 replaced all of that text, so the
step was removed (2026-12-07; same output file, checked on the benchmark PDFs with synthetic OCR results).

The code checks that the page ids and their order match `cache/vectors_meta.json`. A copy of the page vectors at
`cache/page_vectors_qwen3-embedding-8b.npy` (git-ignored) is used first; `--live` writes it when no vector file is found.
Rebuilt vectors are not bit-identical to the original ones.

## Method

**Benchmark.** 220 questions minus the 6 of `inputs/excluded_questions.json` = 214: `vidore_physics` 79 (English
questions on French slides), `vidore_industrial` 75 (USAF technical manuals), `ohrbench` 60. Corpus: 103 files, 5,091
pages; page id `<doc_id>#page=<zero-based page>`. Qrels (`inputs/qrels.jsonl`, grades 2 / 1) are used for labels and
evaluation only.

**1. Corpus.** `real_text()` drops `[Image: ...]` placeholders. One Qwen3-Embedding-8B vector per page (text clipped
to 6,000 cl100k tokens; 154 empty pages have a zero vector).

**Questions.** The Qwen3-Embedding-8B vector of the full question with the Qwen3 instruction prefix
(`cache/query_vectors_qwen3-embedding-8b.npy`, 220 questions). The model is multilingual: the English Physics
questions match the French slides directly.

**2. Light retrieval** (`light_retrieval.py`), every score max-normalised over the corpus:

```text
dense  = cosine(page vector, question vector)
page   = max_norm(0.85 * dense + 0.15 * best dense page of its file)
file   = min-max over files of the mean of the file's 3 best page scores
final  = page + 0.2 * file;  keep the pages of the 5 best files, sorted, cut at 100
```

**3. Adaptive selection** (`adaptive_selection.py`). 21 features of the score curve; label = rank of the last gold page (100
if one is missing); XGBRegressor; nested out-of-fold (5 outer × 4 inner source-stratified folds). The inner folds
calibrate `K = clip(round(pred * scale + margin), 1, 100)` for the best prefix recall at mean K < 60. The `k` passed on
is out-of-fold: no question's K comes from a model that saw its qrels. `k_final_model` comes from the model fit on all
questions (`adaptive_model.json`, `adaptive_calibration.json`), for new data only.

Every parameter in `config.py` was chosen on this benchmark; only the file-score weight and the K model
were cross-validated.

## Output for accurate retrieval: `outputs/data_discovery_output.jsonl`

One row per question:

```json
{"qid": "...", "source": "vidore_industrial", "query": "...",
 "selected_files": ["<doc_id>", "... 5 files, best first"],
 "k": 71, "k_final_model": 68,
 "selected_pages": ["<page_id>", "... the first k pages of top100"],
 "top100": [{"page_id": "<doc_id>#page=<n>", "score": 1.2}, "... up to 100, best first"]}
```

Use `selected_pages` as the candidate set (the committed file of the old run also has a `query_preparation` field). The
other outputs: `light_retrieval_top100.jsonl`, `adaptive_k.jsonl`, `adaptive_model.json`, `adaptive_calibration.json`, `metrics.json` (all metrics, per source, with
ablations), `timings.json`.

## Layout

```text
run.py                       stages 1 -> 3, writes outputs/ (called by research/pipeline/run.py discovery)
config.py                    paths, models, every fixed parameter
benchmark.py                 questions, qrels, excluded questions
api.py                       OpenRouter embeddings, cached on disk
light_preparation/
  page_text.py               stage 1, upstream: page text from the PDFs (pdf-inspector, PP-OCRv5 merge)
  prepare_data.py            stage 1: page text, page vectors
light_retrieval.py           stage 2: question vectors, dense + file scores, top-5 files, top 100
adaptive_selection.py        stage 3: XGBoost K
text.py                      real_text (placeholders removed)
scoring.py                   max_norm, minmax
metrics.py                   R@k, nDCG@k, prefix metrics, per-source means
inputs/                      queries.jsonl (with reference answers), qrels.jsonl, documents.jsonl, excluded_questions.json
cache/                       vectors_meta.json, question vectors (Qwen3-Embedding-8B)
tests/                       page text (OCR selection, PP-OCRv5 merge)
provenance/                  build_bundle.py (how inputs/ and cache/ were assembled), original run timings
```
