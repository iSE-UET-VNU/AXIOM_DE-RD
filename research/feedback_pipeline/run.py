"""Answer feedback pipeline (v1, frozen 2026-12-05) on top of the AXIOM data discovery + EVIE accurate retrieval.

  input     data discovery output (research/data_discovery_qwen/outputs/data_discovery_output.jsonl): per question the
            adaptive-K prefix of the light ranking (selected_pages, mean 58.9 pages)
  accurate  EVIE-4.5B V2 skip-blank over the prefix, window rule + stop:10 (cached 2048-D scores) -> top 10 (accurate.py)
  pass1     EVIE top 10 pages -> KDL page text (full pages, EVIE order) -> reader -> judge
  verify    verifier on the same 10 pages: missing_evidence | revise_answer | ok
  retrieve  missing_evidence: EVIE re-retrieval over the adaptive-K prefix with query = question + " " + new_query,
            every prefix page scored (no early stop) -> new top 10 (replaces the old top 10)
  answer    E (missing_evidence): reader on the new top 10, pinned prompt, no feedback text
            R (revise_answer):    reader on the old top 10 + NOTE listing the WRONG / INCOMPLETE parts with quotes
            one re-answer, judged with the same judge; every other question keeps its pass-1 answer
  report    labels before / after, per branch and per source

Usage (from the repo root):
  python research/feedback_pipeline/run.py check                 # input files present, sizes and hashes
  python research/feedback_pipeline/run.py all [--tag T]         # offline replay from the committed caches ($0)
  python research/feedback_pipeline/run.py all --online          # live calls for anything not cached (paid)
See README.md for the data, the settings and the expected numbers.
"""
import argparse
import hashlib
import json
import re
import statistics as st
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import accurate  # noqa: E402
import evie  # noqa: E402
import llm  # noqa: E402
import prompts as P  # noqa: E402

INPUTS = {   # name: default path, relative to the repo root (sizes and hashes in README.md)
    "discovery": "research/data_discovery_qwen/outputs/data_discovery_output.jsonl",
    "queries": "research/data_discovery_qwen/inputs/queries.jsonl",
    "qrels": "research/data_discovery_qwen/inputs/qrels.jsonl",
    "kdl": "data/work/Cached-Ondemand-Eval/data/work/ondemand_v2/ef7f11811803/kdl/kdl_pages.jsonl",
    "evie_vectors": "data/evie_v2_vectors_dd_handoff_214/evie_v2_vectors",
}
EXPECTED = json.loads((HERE / "expected.json").read_text(encoding="utf-8")) if (HERE / "expected.json").exists() else {}


def jl(p):
    return [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------ inputs
_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")


def format_gold(answer):
    items = [_BULLET.sub("", x).strip() for x in answer.splitlines()] if isinstance(answer, str) else [str(x).strip() for x in answer or []]
    items = list(dict.fromkeys(x for x in items if x))
    if len(items) <= 1:
        return items[0] if items else ""
    return "Any one of the following is fully correct: " + " | ".join(items)


class Data:
    def __init__(self, a):
        self.paths = {k: Path(getattr(a, k) or ROOT / v) for k, v in INPUTS.items()}
        answers = {r["query_id"]: r["answers"] for r in jl(self.paths["queries"])}
        self.rows = {r["qid"]: {"qid": r["qid"], "query": r["query"], "answers": answers[r["qid"]], "k": r["k"],
                                "candidate_pages": r["selected_pages"]} for r in jl(self.paths["discovery"])}
        if a.limit:
            self.rows = dict(list(self.rows.items())[:a.limit])
        self.kdl = {r["page_id"]: r.get("text", "") or "" for r in jl(self.paths["kdl"])}
        self.gold = {}
        for r in jl(self.paths["qrels"]):
            if r["relevance"] > 0:
                self.gold.setdefault(r["query_id"], {})[r["page_id"]] = r["relevance"]
        self.top = {}   # EVIE top 10 per question, filled by stage_accurate

    def top10(self, q):
        return self.top[q]

    def docs(self, pages):
        return [self.kdl[p] for p in pages if self.kdl[p].strip()]

    def key_gold(self, q):   # level-2 pages; all gold pages when there is none (OHR has one level)
        g = self.gold[q]
        return set(g) if q.startswith("ohrbench") else ({p for p, v in g.items() if v == 2} or set(g))


def answer_prompt(question, docs, note=None):
    p = P.ANSWER_PROMPT.format(documents="\n\n".join(f"[{i + 1}] {d}" for i, d in enumerate(docs)), query=question)
    return p if not note else p.replace(P.ANSWER_END, P.NOTE.format(points=note) + P.ANSWER_END)


def language(texts):
    words = re.findall(r"[a-zàâçéèêëîïôûùüÿœ]+", " ".join(texts).lower())
    fr, en = sum(w in set(P.FR_STOP) for w in words), sum(w in set(P.EN_STOP) for w in words)
    return "French" if fr > en else "English"


def parse_verifier(text):
    text = llm.strip_think(text)
    m = re.search(r"\{.*\}", text, flags=re.S)
    try:
        js = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        js = {}
    return {"verdict": js.get("verdict"), "parts": js.get("parts"), "missing_info": str(js.get("missing_info") or ""),
            "new_query": str(js.get("new_query") or "")}


def answer_and_judge(cache, d, q, prompt, what):
    res = llm.read(cache, prompt, f"{what} {q}")
    ans = "" if res.get("error") else llm.strip_think(res.get("text", ""))
    out = {"answer": ans, "words": len(ans.split()), "cost": llm.cost(res), "judgment": "ERROR", "error": res.get("error")}
    if ans:
        r = d.rows[q]
        jp = P.JUDGE_PROMPT.replace("{query}", r["query"]).replace("{gold}", format_gold(r["answers"])).replace("{answer}", ans)
        jr = llm.judge(cache, jp, f"judge of {what} {q}")
        out.update(judgment=llm.parse_judge(jr.get("text", "")) if not jr.get("error") else "ERROR", cost=out["cost"] + llm.cost(jr))
    return out


# ------------------------------------------------------------------ stages
def stage_accurate(d, out, a):
    scores = accurate.Scores(d.paths["evie_vectors"])
    rows = []
    for q, r in d.rows.items():
        d.top[q], n = accurate.select(q, r["candidate_pages"], scores)
        g = set(d.gold[q])
        rows.append({"qid": q, "k": r["k"], "pages_scored": n, "top10": d.top[q], "recall_10": len(g & set(d.top[q])) / len(g)})
    write(out / "accurate.jsonl", rows)
    acc = {"mean_k": round(float(np.mean([x["k"] for x in rows])), 2),
           "mean_pages_scored": round(float(np.mean([x["pages_scored"] for x in rows])), 2),
           "R@10": round(float(100 * np.mean([x["recall_10"] for x in rows])), 2)}
    if a.handoff:   # optional: compare with the dd_handoff_214 file of the teammate's run
        h = {r["qid"]: [t["page_id"] for t in sorted(r["top10"], key=lambda t: t["rank"])] for r in jl(a.handoff)}
        acc["same_top10_as_handoff"] = f"{sum(h.get(q) == d.top[q] for q in d.rows)}/{len(d.rows)}"
    return acc


def stage_pass1(d, cache, out, a):
    jobs = {q: answer_prompt(r["query"], d.docs(d.top10(q))) for q, r in d.rows.items()}
    with ThreadPoolExecutor(a.workers) as ex:
        res = dict(zip(jobs, ex.map(lambda q: answer_and_judge(cache, d, q, jobs[q], "pass-1 answer"), jobs)))
    write(out / "pass1.jsonl", [{"qid": q, "top10": d.top10(q), **res[q]} for q in jobs])
    return res


def stage_verify(d, cache, out, a, p1):
    def one(q):
        docs = d.docs(d.top10(q))
        prompt = P.VERIFIER_PROMPT.format(language=language(docs), question=d.rows[q]["query"], answer=p1[q]["answer"],
                                          documents="\n\n".join(f"[Document {i + 1}]\n{x}" for i, x in enumerate(docs)))
        res = llm.verify(cache, prompt, f"verifier {q}")
        return q, {**parse_verifier(res.get("text", "")), "cost": llm.cost(res), "error": res.get("error")}
    with ThreadPoolExecutor(a.workers) as ex:
        ver = dict(ex.map(one, [q for q in d.rows if p1[q]["answer"]]))
    write(out / "verify.jsonl", [{"qid": q, **v} for q, v in ver.items()])
    return ver


def stage_retrieve(d, out, a, ver, queries, pages):
    E = [q for q, v in ver.items() if v["verdict"] == "missing_evidence" and v["new_query"].strip()]
    texts = [d.rows[q]["query"] + " " + ver[q]["new_query"] for q in E]
    vecs = queries.encode(texts)
    new = {}
    for q, t, v in zip(E, texts, vecs):
        cands = d.rows[q]["candidate_pages"]          # adaptive-K prefix = the pages accurate retrieval could score
        s = pages.maxsim(v, cands)                   # all of them, no early stop
        new[q] = {"query": t, "new_top10": sorted(cands, key=lambda p: (-s[p], p))[:10]}
    write(out / "retrieve.jsonl", [{"qid": q, **x} for q, x in new.items()])
    return new


def notes(v):
    return [f"- {p.get('part')} ({'contradicts the documents' if p.get('check') == 'WRONG' else 'incomplete'}): "
            f"document passage \"{p.get('quote')}\""
            for p in v.get("parts") or [] if isinstance(p, dict) and p.get("check") in ("WRONG", "INCOMPLETE")
            and str(p.get("quote", "")).strip().upper() not in ("", "NONE")]


def stage_answer(d, cache, out, a, ver, new):
    plan = {}
    for q, v in ver.items():
        if q in new and set(new[q]["new_top10"]) != set(d.top10(q)):
            plan[q] = ("E", answer_prompt(d.rows[q]["query"], d.docs(new[q]["new_top10"])))
        elif v["verdict"] == "revise_answer" and notes(v):
            plan[q] = ("R", answer_prompt(d.rows[q]["query"], d.docs(d.top10(q)), "\n".join(notes(v))))
    with ThreadPoolExecutor(a.workers) as ex:
        res = dict(zip(plan, ex.map(lambda q: answer_and_judge(cache, d, q, plan[q][1], f"re-answer ({plan[q][0]})"), plan)))
    return plan, res


# ------------------------------------------------------------------ report
def boot(diff, n=10000):
    x = np.asarray(diff, float); rng = np.random.default_rng(0)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return [round(float(100 * x.mean()), 2), round(float(100 * np.percentile(m, 2.5)), 2), round(float(100 * np.percentile(m, 97.5)), 2)]


def report(d, out, acc, p1, ver, new, plan, res, costs):
    rows = []
    for q in d.rows:
        fb = res.get(q)
        kg = d.key_gold(q)
        rows.append({"qid": q, "source": q.split("::")[0], "verdict": ver.get(q, {}).get("verdict"),
                     "branch": plan[q][0] if q in plan else None, "pass1": p1[q]["judgment"],
                     "final": fb["judgment"] if fb else p1[q]["judgment"], "words_pass1": p1[q]["words"],
                     "words_final": fb["words"] if fb else p1[q]["words"],
                     "key_gold_pass1": len(kg & set(d.top10(q))) / len(kg),
                     "key_gold_final": len(kg & set(new[q]["new_top10"] if q in plan and plan[q][0] == "E" else d.top10(q))) / len(kg),
                     "new_query": ver.get(q, {}).get("new_query"), "answer_pass1": p1[q]["answer"],
                     "answer_final": fb["answer"] if fb else p1[q]["answer"]})
    write(out / "rows.jsonl", rows)
    C = lambda x: x == "Correct"  # noqa: E731
    lab = lambda k, rs=rows: [sum(r[k] == x for r in rs) for x in llm.LABELS]  # noqa: E731
    summary = {
        "n": len(rows), "accurate": acc, "pass1_CPI": lab("pass1"), "final_CPI": lab("final"),
        "correct_diff_ci": boot([C(r["final"]) - C(r["pass1"]) for r in rows]),
        "fixed": sum(C(r["final"]) and not C(r["pass1"]) for r in rows), "broken": sum(C(r["pass1"]) and not C(r["final"]) for r in rows),
        "verdicts": dict(Counter(str(r["verdict"]) for r in rows)),
        "branches": {b: {"n": sum(r["branch"] == b for r in rows), "pass1_CPI": lab("pass1", [r for r in rows if r["branch"] == b]),
                         "final_CPI": lab("final", [r for r in rows if r["branch"] == b])} for b in ("E", "R")},
        "by_source": {s: {"n": sum(r["source"] == s for r in rows), "pass1_C": sum(C(r["pass1"]) for r in rows if r["source"] == s),
                          "final_C": sum(C(r["final"]) for r in rows if r["source"] == s)} for s in ("vidore_physics", "vidore_industrial", "ohrbench")},
        "median_words": [float(st.median(r["words_pass1"] for r in rows)), float(st.median(r["words_final"] for r in rows))],
        "E_key_gold": [round(100 * np.mean([r[k] for r in rows if r["branch"] == "E"]), 2) for k in ("key_gold_pass1", "key_gold_final")]
        if any(r["branch"] == "E" for r in rows) else None,
        "live_cost_usd": round(costs, 4)}
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    pct = lambda c: f"{c[0]} / {c[1]} / {c[2]} ({100 * c[0] / max(1, sum(c)):.1f} % Correct)"  # noqa: E731
    lines = ["# Feedback pipeline v1: report", "",
             f"Reader {llm.READER['model']} ({llm.READER['provider']}, reasoning high, {llm.READER['max_tokens']} tokens, seed 0); "
             f"verifier {llm.VERIFIER['model']} ({llm.VERIFIER['provider']}); judge {llm.JUDGE['model']} ({llm.JUDGE['provider']}, 9-field prompt). "
             "Context = KDL full page text of the 10 pages. One generation per prompt.", "",
             f"Accurate retrieval (EVIE V2 skip-blank, stop:10, cached 2048-D scores): mean K {acc['mean_k']}, "
             f"mean pages scored {acc['mean_pages_scored']}, R@10 {acc['R@10']}"
             + (f", top 10 equal to the handoff {acc['same_top10_as_handoff']}" if "same_top10_as_handoff" in acc else ""), "",
             f"| | Correct / Partially / Incorrect | median words |", "|---|---|---:|",
             f"| pass 1 | {pct(summary['pass1_CPI'])} | {summary['median_words'][0]} |",
             f"| after feedback | {pct(summary['final_CPI'])} | {summary['median_words'][1]} |", "",
             f"Correct after - pass 1 (points, 95 % CI, paired bootstrap 10,000 seed 0): {summary['correct_diff_ci']}; "
             f"fixed {summary['fixed']}, broken {summary['broken']}", "",
             f"Verifier verdicts: {summary['verdicts']}"]
    for b, x in summary["branches"].items():
        lines.append(f"- branch {b}: n {x['n']}, C/P/I {x['pass1_CPI']} -> {x['final_CPI']}")
    if summary["E_key_gold"]:
        lines.append(f"- branch E key gold in context: {summary['E_key_gold'][0]} -> {summary['E_key_gold'][1]}")
    for s, x in summary["by_source"].items():
        lines.append(f"- {s} (n {x['n']}): Correct {x['pass1_C']} -> {x['final_C']}")
    lines.append(f"\nLive API cost of this run: ${summary['live_cost_usd']}")
    if EXPECTED and len(rows) == EXPECTED.get("n"):
        ok = all(summary[k] == EXPECTED[k] for k in ("pass1_CPI", "final_CPI", "verdicts")) and \
            all(acc[k] == EXPECTED["accurate"][k] for k in ("mean_k", "mean_pages_scored", "R@10"))
        lines.append(f"\nReproduction check vs expected.json (accurate R@10, pass1_CPI, final_CPI, verdicts): {'MATCH' if ok else 'DIFFERENT'}")
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return summary


# ------------------------------------------------------------------ main
def check(a):
    for k, v in INPUTS.items():
        p = Path(getattr(a, k) or ROOT / v)
        if not p.exists():
            print(f"MISSING {k}: {p}")
            continue
        files = sorted(x for x in p.rglob("*") if x.is_file()) if p.is_dir() else [p]
        for f in files:
            print(f"ok {k}: {f.relative_to(ROOT) if f.is_relative_to(ROOT) else f}  {f.stat().st_size:,} B  sha256 {file_sha(f)[:16]}")
    for f in (llm.BUNDLE, evie.QBUNDLE):
        print(("ok " if f.exists() else "MISSING ") + str(f.relative_to(ROOT)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["check", "all"])
    ap.add_argument("--tag", default="reference")
    ap.add_argument("--online", action="store_true", help="call the APIs / EVIE server for anything not cached (paid)")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, help="first N questions only (smoke test)")
    for k in INPUTS:
        ap.add_argument(f"--{k.replace('_', '-')}", dest=k, help=f"path override (default {INPUTS[k]})")
    ap.add_argument("--handoff", help="optional: retrieval_for_qa.jsonl of run dd_handoff_214, to compare the EVIE top 10")
    ap.add_argument("--legacy-cache", help=argparse.SUPPRESS)          # maintainer: research/query_preparation/results/e2e_220/cache
    ap.add_argument("--export-bundle", action="store_true", help=argparse.SUPPRESS)   # maintainer: rewrite cache_bundle/
    a = ap.parse_args()
    if a.stage == "check":
        return check(a)
    out = HERE / "results" / a.tag
    d = Data(a)
    cache = llm.Cache(online=a.online, legacy_dir=a.legacy_cache)
    queries, pages = evie.Queries(online=a.online), evie.Pages(d.paths["evie_vectors"])
    acc = stage_accurate(d, out, a)
    p1 = stage_pass1(d, cache, out, a)
    ver = stage_verify(d, cache, out, a, p1)
    new = stage_retrieve(d, out, a, ver, queries, pages)
    plan, res = stage_answer(d, cache, out, a, ver, new)
    costs = sum(x["cost"] for x in p1.values()) + sum(v["cost"] for v in ver.values()) + sum(x["cost"] for x in res.values())
    report(d, out, acc, p1, ver, new, plan, res, costs)
    if a.export_bundle:
        print(f"bundle: {cache.export()} LLM replies, {queries.export()} EVIE query vectors")


if __name__ == "__main__":
    main()
