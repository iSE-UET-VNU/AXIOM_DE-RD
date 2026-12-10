# Block 3 - Adaptive decision

Adaptive QA on the EVIE ranking of block 2: the reader answers part by part on ranks 1-10, with the pages each part
comes from. While a part has no evidence page, the scores of the pages it read move by what it used and did not use,
and it reads the 10 best scores again with the same prompt. No verifier, no new query, no extra model.
Run through `python research/pipeline/run.py answer` (see `../README.md`; the stage order is in `../answer.py`).

```text
round 1        window = ranks 1-10 of the EVIE ranking -> Qwen3-32B
               -> {"answer", "parts": [{"part", "answer", "pages": [n]}], "related": [n]}
               a part is answered when it has an answer and at least one valid page number
after each round, the first rule that holds stops the question (its route):
  answered       every part of the reply answered
  max_rounds     MAX_ROUNDS = 5 reader calls done
  same_window    the next window holds the pages just read (or no page with text fits)
else           update: the reply labels the pages read (+ evidence, = related, - unused); their scores (EVIE min-max
               to [0, 1] over the prefix) move half way to 1 (+), stay (=), or half way to 0 (-)
               (../accurate_retrieval/score_update.py)
               next window = the 10 best scores with text (at most 60,000 characters), pages read before included
               -> Qwen3-32B, same prompt, the whole query
final          the answer of the last round that has one
```

Example: round 1 reads ranks 1-10; part A comes from page 1, part B is missing, page 3 is related, pages 2 and 4-10 are
not used. Page 1 goes half way to 1, page 3 keeps its score, pages 2 and 4-10 lose half their score; round 2 reads the
10 best scores now (pages 1 and 3 and the best unread pages; a page not used comes back only if its halved score is
still among them), and answers the whole query again.

The rule uses only the reader's replies; the judge is evaluation only. A reply that is not the JSON object, or a failed
call, has no part: it is not complete, and every page of the window counts as not used. The cap of 5 rounds is a
guess: `report.md` shows, per round, how many questions reach it and how many it completes. `run.py feedback-check`
runs round 1 only and compares, on the questions with a part left without evidence, the key gold pages that the
second window brings in for several steps of the update (`drop` = a page not used never comes back).

| File | Role |
|---|---|
| `parsing/kdl_pages.py` | KDL page text of every benchmark PDF -> `kdl_pages.jsonl` (run beforehand: `run.py kdl`) |
| `answer_generation.py` | reader calls (whole query, every round); document numbers mapped to page ids; answers judged by GPT-6 Luna |
| `decision.py` | the rule above: the round loop, page labels, when to stop, the window of the next round, which answer is final |
| `prompts.py`, `prompts/` | prompt texts (`answer.txt`, `judge.txt`) and the functions that fill them |
| `page_images.py` | vision reader: a benchmark PDF page rendered to JPEG (longest side 1,280 px), cached in `cache/page_images/` |
| `llm.py` | OpenRouter calls with pinned provider, reply cache, reply parsers |
| `config.py` | pinned models, KDL default path, caches, round settings |
| `cache_bundle/llm_cache.jsonl.gz` | every LLM reply of the reported run (old reader prompt: no hit for the current one) |

## Pinned settings

| Step | Setting |
|---|---|
| Page text | `../data.py`: the KDL text (KDL-Frontier-Parser-nano, `kdl_pdf_inspector`) of every page read; a page whose KDL text is empty (151 of 5,091) is read with its block-1 text without `[Image: ...]` placeholders. Full pages, no chunking, numbered `[1]`..`[n]` in window order; pages with empty text are dropped |
| Reader | `qwen/qwen3-32b`, DeepInfra only, reasoning effort high, 8,192 tokens, temperature 0, seed 0, `<think>` removed; every round the same prompt and JSON reply `{parts [{part, quote, answer, pages}], answer, related}`: parts first (one per piece of information asked, each with a word-for-word quote of the pages), then the answer written from all of them (`related`: pages on the subject of the query without any part of its answer). Each page in the prompt is headed by its number, file and page (`[3] file_2d22…, page 21`) |
| Vision reader (`--reader vision`, the default since 2026-12-09) | `VISION_WINDOW` = 20 pages a round (`--window`); `qwen/qwen4-35b-a3b` (`VISION_READER`: Alibaba only, reasoning effort high, 131,072 tokens = Alibaba's limit for the model, so that no reply is cut, seed 0, JSON mode, 900 s timeout per attempt): the same prompt and reply, each page of the window as its header line and its image (PyMuPDF render, JPEG quality 85, longest side `PAGE_IMAGE_LONG_SIDE` = 1,280 px; about 2-3 MB per request of 10 pages), no page text; needs the benchmark PDFs (`--benchmark`, folder with `documents.jsonl`). Cache key: the prompt with `<image sha256=...>` per page. A page is in the window whether it has text or not; `ROUND_CHARS` does not limit images |
| Rounds after the first | at most `MAX_ROUNDS` = 5 reader calls per question (a guess). Window of `WINDOW` = 10 pages: the 10 best scores of the adaptive-K prefix after the score update (`../accurate_retrieval/score_update.py`: scores in [0, 1]; evidence half way to 1, related unchanged, not used half way to 0; guesses); the question stops when they are the pages just read; a page is skipped when the total page text would pass `ROUND_CHARS` = 60,000 characters (about 15-20k tokens, within Qwen3-32B's 32,768-token native context with the 8,192-token reply) |
| Judge | `openai/gpt-6-luna`, OpenAI only, reasoning model (no temperature), 4000 tokens, JSON mode, 9 fields. Several reference answers become "Any one of the following is fully correct: a \| b"; an unknown label counts as Incorrect |
| Statistics | Correct final − round 1, paired bootstrap, 10,000 resamples, seed 0, 95 % percentile interval (`../report.py`) |

Cache keys (`tests/test_prompts.py` pins the prompt texts): reader `sha256(f"{model}|{provider}|{reasoning dict
repr}|{max_tokens}\n{prompt}")` (vision reader: `|json` after max_tokens, an `<image sha256=...>` line per page), judge `sha256(f"{model}|{provider}\n{prompt}")`. Offline runs never call an API;
failed calls are never cached, so a run with a failed call cannot be replayed offline.

## KDL page text (not in git)

`data/work/Cached-Ondemand-Eval/data/work/ondemand_v2/ef7f11811803/kdl/kdl_pages.jsonl`, 11,849,858 B, SHA-256
`f4df8f1c0de73bc5cea3ea301c9c22adfcf26ef999429cd4870b12a7bba91f33`: KDL parse of the 5,091 pages (on-demand arms
package, bundle `ef7f11811803`). Override with `--kdl`. `run.py answer` reads it for every page (`run.py check` prints how many
are empty); it does not parse.

To rebuild it (`parsing/kdl_pages.py`): the parser is the repo's own `src/ingestion/parsing/` (provider
`kdl_pdf_inspector`); it needs Python 3.11+, `pip install -e ".[pdf-inspector]"` and a vLLM server serving
`KDLAI/KDL-Frontier-Parser-nano` (command in `src/ingestion/parsing/kdl_frontier_engine.py`).

```bash
python research/pipeline/run.py kdl --benchmark DIR --endpoint http://HOST:8000/v1   # -> data/work/ondemand_v2/<fingerprint>/kdl/
```

The run stops if the server does not answer, resumes from `kdl_done.json`, and retries failed documents once. The
reported file was parsed with a copy of the same parser code (identical apart from progress logging; removed with
`research/baselines/`, commit `ed5bee7`); the rebuilt file has not been compared with it.

## Outputs (`research/pipeline/results/<tag>/`)

| File | Content |
|---|---|
| `accurate.jsonl` | per question: K, pages scored, EVIE ranking of the prefix, recall@10 of the EVIE and light rankings, recall of the whole prefix |
| `answers.jsonl` | per question: route, the round whose answer is final, and per call (`rounds`, round 1 first): window, new pages (from round 2), pages with text, KDL pages, prompt characters, reply status, answer, parts (part, quote, answer, evidence pages), related pages, live cost, judgment, error |
| `rows.jsonl` | per question: route, rounds, complete per round, final round, parts and parts answered (round 1, final reply), round-1 / final judgment, words, reader calls, pages shown, new pages, KDL pages, related pages, key-gold coverage (round 1, all pages shown, evidence pages of the final reply), answers |
| `feedback_check.json` | written by `run.py feedback-check`: per question with a part left without evidence after round 1, where its key gold pages are and what the second window brings in for each weight of the update; summary |
| `summary.json`, `report.md` | the numbers (labels round 1 vs final, of the questions that read again, parts answered, per route, per round, per source, reader calls, pages and KDL pages per question, cost); if `research/pipeline/expected.json` exists for the same number of questions, a reproduction check |
