# Answer feedback pipeline (v1, frozen 2026-12-05)

This package runs the AXIOM pipeline from the data discovery output to the final answer: EVIE accurate retrieval,
KDL page text, the answer, and one round of answer feedback. It runs on the official 214-question benchmark (Physics 79,
Industrial 75, OHR 60). The default run replays every model call and every EVIE score from caches: it needs no API key,
no GPU and no money, and it should print exactly the reference numbers below.

The whole pipeline is two commands:

```bash
python research/data_discovery_qwen/run_all.py   # 1. data discovery (optional: its output is committed)
python research/feedback_pipeline/run.py all     # 2. accurate retrieval + KDL + answer + feedback
```

Step 1 (PP-OCRv5 + pdf-inspector page text, light retrieval, adaptive K) has its own README in
`research/data_discovery_qwen/`. It rewrites `outputs/data_discovery_output.jsonl` byte for byte. Step 2 reads that file.

## Pipeline

```
research/data_discovery_qwen/outputs/data_discovery_output.jsonl
  per question: the adaptive-K prefix of the light ranking (selected_pages, mean K 58.86)
      |
  accurate  EVIE-4.5B V2 (blank image squares skipped) on the prefix: window rule + stop:10 -> top 10
            (port of the `adaptive` branch's visual stage; cached 2048-D scores; R@10 71.13, mean 30.84 pages scored)
      |
  pass1     top 10 pages -> KDL page text (full pages, EVIE order) -> Qwen3-32B answer -> GPT-4o-mini judge
      |
  verify    DeepSeek V4 Flash reads the same 10 pages, the question and the answer, splits the question into parts and
            quotes the evidence for each part. Verdict, in priority order:
              missing_evidence  some part has no evidence in the pages      -> writes new_query
              revise_answer     evidence is there, but a part is WRONG or INCOMPLETE in the answer
              ok
      |
  retrieve  (missing_evidence only) query = question + " " + new_query
            EVIE-4.5B 128-D MaxSim over ALL pages of the adaptive-K prefix (no early stop) -> new top 10
      |
  answer    branch E: new top 10 != old top 10 (as sets) -> Qwen3-32B answers on the new top 10
                      (the new pages REPLACE the old ones; pinned prompt, no feedback text)
            branch R: revise_answer with >= 1 WRONG / INCOMPLETE part that has a quote
                      -> Qwen3-32B answers on the old top 10, with a NOTE block listing those parts and quotes
                      (the earlier answer is not shown)
            one re-answer per routed question, judged with the same judge; every other question keeps its pass-1 answer
      |
  report    labels before / after, per branch, per source, paired bootstrap
```

There is no loop and no early stop: each question gets at most one re-answer. Because branch E replaces the top 10,
the output has the same shape as the input (10 pages), so a second round could be added later.

## Quick start (offline, $0)

Python 3.9 or later with `numpy` and `requests` (tested with Python 3.13.5, numpy 2.2.5, requests 2.32.4). Run from
the repo root:

```bash
python research/feedback_pipeline/run.py check   # are the input files there? prints sizes and sha256
python research/feedback_pipeline/run.py all     # full run, offline replay from cache_bundle/, a few seconds
```

`all` writes `research/feedback_pipeline/results/reference/` (git-ignored) and prints the report. Its last line must be

```
Reproduction check vs expected.json (pass1_CPI, final_CPI, verdicts): MATCH
```

Options:
- `--tag NAME` writes to `results/NAME/` instead of `results/reference/`.
- `--limit N` runs the first N questions only (smoke test; no reproduction check).
- `--discovery`, `--queries`, `--qrels`, `--kdl` and `--evie-vectors` override the input paths if your data lives
  elsewhere.
- `--handoff <retrieval_for_qa.jsonl>` (optional) compares the EVIE top 10 with the teammate's `dd_handoff_214` run.
  Reference: `top 10 equal to the handoff 214/214`; the pages scored per question are equal too.
- `--workers N` sets the number of threads (default 16).

Offline mode never calls an API. If a prompt is not in the cache, for example because an input file differs, the run
stops with `offline: no cached ... reply for <stage> <qid>`. Run `check` and compare the hashes below.

## Input data

In git (data discovery package, nothing to do):

| Name | Default path | Size | sha256 |
|---|---|---:|---|
| discovery | `research/data_discovery_qwen/outputs/data_discovery_output.jsonl` | 2,477,420 B | `ab68c3123b602e89f1a692ad1f279e0b013c79c4a201f126554892b443196005` |
| queries | `research/data_discovery_qwen/inputs/queries.jsonl` (question text and reference answers) | 147,822 B | `9b53f34d82a5e58088a22934efdb1d2e60d1b801f5b816ebc0f79509bfce4950` |
| qrels | `research/data_discovery_qwen/inputs/qrels.jsonl` (R@10 and key-gold lines of the report only) | 126,139 B | `b53de3fb67d6abaf047db79b945580eacffc199332bd8abc5863382457514c2f` |

Not in git (too large). Ask the maintainer for the shared-drive copy, and put each one at its default path or pass the
path with the override flags:

| Name | Default path | Size | sha256 | Where it comes from |
|---|---|---:|---|---|
| kdl | `data/work/Cached-Ondemand-Eval/data/work/ondemand_v2/ef7f11811803/kdl/kdl_pages.jsonl` | 11,849,858 B | `f4df8f1c0de73bc5cea3ea301c9c22adfcf26ef999429cd4870b12a7bba91f33` | KDL parse of all 5,091 pages, on-demand arms package, bundle `ef7f11811803` (see its `README_TEAMMATES.md`) |
| evie_vectors | `data/evie_v2_vectors_dd_handoff_214/evie_v2_vectors/` (whole folder, 726 MB) | | see below | EVIE V2 cache of run `dd_handoff_214` (see the `README.md` in that folder) |

Files of the EVIE folder used here:

| File | Size | sha256 | Used by |
|---|---:|---|---|
| `scores_2048_v2.npy` | 4,358,024 B | `77cc77f099cf6ada458f2d59bbe10f2f1bb8a2d81062d4fa7daad6e3d6031ba7` | accurate retrieval (2048-D scores, 214 x 5,091) |
| `query_ids.json` | 6,740 B | `bac083c4a1e559df8ac3794f77961906ef27e3962a68dcec174bd66ccf8e6dad` | accurate retrieval (rows) |
| `page_ids.json` | 259,713 B | `fbe07437c572d02266784e3c16a70f605b20098f219339bc5b2a693008a4eafa` | accurate retrieval (columns) |
| `vectors_128.f16` | 748,211,456 B | `b60549772b068c3276a3240b54b74a415057d64f238686a79c15535c7ff0e550` | feedback re-retrieval (128-D page token vectors) |
| `vectors_index.jsonl` | 482,081 B | `03075f11437add0a6f60e921d444ec7eb190ad154760a9889bb150cbe8e36ec0` | feedback re-retrieval |

The teammate's handoff file `data/qa_handoff_dd_evie_grid_20261114/qa_handoff/dd_handoff_214/retrieval_for_qa.jsonl`
(sha256 `0ade36315a15dbda2dec73bf7eca3eae5c013144934a6657ed5335b0b25bf920`) is no longer needed; pass it with
`--handoff` to compare.

Committed in this package:

| File | Content |
|---|---|
| `cache_bundle/llm_cache.jsonl.gz` (219,913 B, sha256 `172fa999eada8d549b3617dbd8c8452619ad34b73f31eb159f314ce6709ff83b`) | every LLM reply of the reference run: 280 reader answers, 278 judgments, 214 verifier outputs |
| `cache_bundle/evie_queries.npz` (588,346 B, sha256 `51bda45038f758ac1799d5fd08eb979897b96a3af7a3e7b993f524ff48e2d32b`) | the 42 encoded re-retrieval queries (EVIE 128-D token vectors) |
| `expected.json` | the reference numbers checked at the end of `all` |

## Pinned settings

| Step | Setting |
|---|---|
| Accurate retrieval (`accurate.py`) | EVIE-4.5B V2 (blank image squares skipped), commit `70b8a2b`, 144 dpi, 2048-D scores. Port of `VisualBranch` in `ondemand/adaptive/branches/visual.py` (branch `adaptive`, commit `b2a79db`; run setting `visual:evie:skip_blank+ppocrv5+stop:10`, refine_k `fixed:10`). Order: the prefix pages of the documents that own the first 10 prefix pages, then the other prefix pages, in light order. Pages are scored one at a time; a page enters when fewer than 10 are scored or it beats the current 10th score; the scan stops after 10 pages in a row that do not enter. Output: the scored pages sorted by (-score, page id), top 10. Scores come from the cached matrix; scoring new questions or pages needs the EVIE page encoder on a GPU (branch `adaptive`: `ondemand/adaptive/services/evie.py`, `colab/evie_encode.sh`), since the 2048-D page vectors were not saved. |
| Page text | KDL-Frontier-Parser-nano (`kdl_pdf_inspector`: layout, then per-block parsing), full page text, no chunking. The page order is EVIE's, numbered `[1]` to `[n]`. Pages with empty KDL text are dropped; this never happens in a pass-1 top 10. |
| Reader | `qwen/qwen3-32b` on OpenRouter, provider DeepInfra only (no fallback), reasoning effort high, max 8,192 tokens, temperature 0, seed 0, `<think>` removed. Prompt `prompts.ANSWER_PROMPT`, the pinned QA prompt of `run_adaptive_accurate_qa.py`. |
| Verifier | `deepseek/deepseek-v4-flash`, DeepInfra only, reasoning effort high, 8,192 tokens, temperature 0, seed 0. Prompt `prompts.VERIFIER_PROMPT` (v1). It asks for `new_query` in the documents' language: French when French stop words outnumber English ones in the 10 pages, otherwise English. |
| NOTE (branch R) | `prompts.NOTE`, inserted before the last line of the answer prompt. Each point is `- <part> (contradicts the documents / incomplete): document passage "<quote>"`. |
| Re-retrieval | `tencent/EVIE-4.5B`, commit `70b8a2b`, query encoded in mode `slice` (2048-D output cut to 128 dims, L2-normalised per token). Page vectors are the 128-D cache above. Score = MaxSim. Every page of `candidate_pages` is scored, no early stop. Ties are broken by page id. On the 214 original questions this scoring gives R@10 70.80 (vs 71.13 with 2048-D replay). |
| Judge | `openai/gpt-4o-mini`, provider OpenAI only, temperature 0, 900 tokens, JSON mode. Prompt `prompts.JUDGE_PROMPT`: the 9-field "new judge" prompt, identical to the teammate's `gpt4o_mini_structured`. Gold answers with several items become "Any one of the following is fully correct: a \| b". An unknown label counts as Incorrect. |
| Statistics | Correct difference after - before, paired bootstrap 10,000 resamples, seed 0, 95 % percentile interval. |

Cache keys (so replies are shared with the older research caches):
- reader / verifier: `sha256(f"{model}|{provider}|{reasoning dict repr}|{max_tokens}\n{prompt}")`;
- judge: `sha256(f"{model}|{provider}\n{prompt}")`;
- EVIE query: `sha256(f"evie-4.5b|70b8a2b|slice|128\n{query text}")`.

## Reference results

Accurate retrieval: mean K 58.86, mean 30.84 pages scored, R@10 71.13 (all gold levels).

Reader Qwen3-32B with the pinned answer prompt; judge GPT-4o-mini with the new judge prompt; one generation per prompt;
n = 214.

| | Correct / Partially / Incorrect | Correct | Median words |
|---|---|---:|---:|
| pass 1 (KDL full pages) | 145 / 49 / 20 | 67.8 % | 59.5 |
| after feedback | 148 / 47 / 19 | 69.2 % | 61.0 |

- Difference: **+1.4 Correct points, 95 % CI [-1.87, +4.67]**, not significant. 8 answers fixed, 5 broken.
- Verifier verdicts: ok 142, missing_evidence 42, revise_answer 29, unparsed 1 (unparsed keeps pass 1).
- Branch E: 37 questions re-answered, C / P / I 16 / 12 / 9 -> 18 / 10 / 9. Key gold pages in the context 74.4 % -> 75.1 %.
  The other 5 missing_evidence questions got the same 10 pages back and keep their pass-1 answer.
- Branch R: 29 questions, 10 / 14 / 5 -> 11 / 14 / 4.
- Correct by source: Physics 64 -> 64, Industrial 43 -> 44, OHR 38 -> 40.

For comparison, under the same reader, prompt and judge: PP-OCRv5 full pages give 143 / 49 / 22 (66.8 %, median 57
words). The teammate's ChunkRank context on KDL text (`fixed:512:128`, 0.3 BM25 + 0.7 text-embedding-3-small, top 10
chunks) gives 147 / 49 / 18 (68.7 %) in pass 1. With feedback on ChunkRank chunks it drops to 142 / 56 / 16 (4 fixed,
9 broken), which is why this version uses full pages.

### Caveats

- **The gain is within noise.** One generation per prompt. On 214 questions, regenerating the same prompt flips several
  borderline labels, so differences below ~3-4 Correct points are not reliable.
- **The variant was chosen after seeing results.** Of the re-retrieval variants tried on the same 42 questions (merge
  old + new pages, add 1-3 pages from a missing-info query, replace), all fell within +0.9 to +1.9 points. "Replace"
  (+1.4) was kept because its output stays a top 10, so the loop can continue.
- **The verifier is the bottleneck.** 30 of its 71 flags are on answers that the judge marks Correct, and those flags
  produce the broken answers. Half of the missing_evidence questions (20/42) were already Correct.
- **Correct is not comparable across judges or judge prompts.** Compare only with numbers obtained with GPT-4o-mini
  and this exact judge prompt, and always report the median answer words, since this judge rewards longer answers.

## Running live (paid)

`--online` calls the APIs only for prompts missing from the cache. Accurate retrieval always reads the cached 2048-D
scores, so `--online` works only for the 214 benchmark questions. With the committed bundle and unchanged inputs it
costs $0. Without any cache, the full run makes 772 calls (280 reader, 278 judge, 214 verifier) and costs about
**$0.48** (reference run: reader $0.20, verifier $0.21, judge $0.07). A fresh generation will not give exactly
148 / 47 / 19, because the providers are not deterministic even at temperature 0 and seed 0.

1. `OPENROUTER_API_KEY` in the environment or in the repo `.env`. Never commit it.
2. Only needed when a re-retrieval query is not cached (for example after a change to the verifier): start the EVIE
   query encoder on Kaggle. Open `kaggle_evie_server.ipynb` on Kaggle (GPU T4, Internet on, secret `NGROK_AUTHTOKEN`;
   optional `EVIE_SERVER_TOKEN` and `NGROK_DOMAIN`) and run the cells one by one in an interactive session. The notebook
   prints `EVIE_SERVER_URL` and `EVIE_SERVER_TOKEN`; put both in `.env`. Only query text is sent to the server; page
   vectors and MaxSim stay local. Keep the notebook private, because it prints the token. `kaggle_evie_server.py` is
   the same notebook in percent format.
3. `python research/feedback_pipeline/run.py all --online --tag my_run`

New replies go to `research/feedback_pipeline/cache/` (git-ignored) and are reused by later runs. Failed calls are not
cached.

## Outputs (`results/<tag>/`)

| File | Content |
|---|---|
| `accurate.jsonl` | per question: K, pages scored by EVIE, top 10, recall@10 |
| `pass1.jsonl` | per question: pass-1 top 10, answer, words, judgment |
| `verify.jsonl` | verdict, parts (with WRONG / INCOMPLETE / OK checks and quotes), missing_info, new_query |
| `retrieve.jsonl` | missing_evidence questions: re-retrieval query and new top 10 |
| `rows.jsonl` | per question: verdict, branch (E / R / none), pass-1 and final judgment, words, key-gold coverage, both answers |
| `summary.json`, `report.md` | the numbers above |

## Code

| File | Role |
|---|---|
| `run.py` | stages, routing, report, reproduction check |
| `accurate.py` | EVIE accurate retrieval: window rule + stop:10 on the cached 2048-D scores |
| `prompts.py` | answer, verifier, NOTE and judge prompts; stop-word lists for the language test |
| `llm.py` | OpenRouter calls with pinned provider, response cache, judge parsing |
| `evie.py` | 128-D page vectors, MaxSim, query vectors (cache, bundle or live Kaggle server) |
| `kaggle_evie_server.ipynb` / `.py` | EVIE-4.5B query encoder served from Kaggle through ngrok |
