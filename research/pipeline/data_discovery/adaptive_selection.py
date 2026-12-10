"""Stage 3 - adaptive selection: choose K (how many of the top-100 pages to pass on) per question.

- Features: 21 numbers of the descending score curve of the light-retrieval list (padded with its last score to 100
  when the top-5 files hold fewer pages).
- Label: rank of the last gold page in the list (100 if a gold page is missing from the list).
- Model: XGBRegressor (config.XGB_PARAMS), nested out-of-fold: 5 outer x 4 inner source-stratified folds
  (StratifiedKFold seeds 42 / 100 + fold).
- Calibration on the inner predictions: K = clip(round(pred * scale + margin), 1, 100), scale in 0.60..1.50,
  margin in -20..60, chosen to maximise prefix recall with mean K < 60; K is then clipped to the list length.
- The reported metrics and the K passed on use the out-of-fold K: each question's K comes from a model that never
  saw its qrels.
- Deployment model: fit on all questions, calibrated on the outer out-of-fold predictions (outputs/adaptive_model.json
  + adaptive_calibration.json). Its in-sample K is written as k_final_model, to be used on new data only.
Qrels are used for labels and evaluation only, never as inputs.
"""

from __future__ import annotations

import time

import numpy as np
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBRegressor

from .config import CALIBRATION_MARGINS, CALIBRATION_SCALES, K_CAP, MEAN_K_BUDGET, SOURCES, XGB_PARAMS
from .metrics import prefix_metrics

ADAPTIVE = "adaptive K (nested OOF)"
FIXED_KS = (50, 100)  # reference rows of metrics.json
MEAN_TOP_KS = (1, 5, 10, 20, 50, 100)
GAP_KS = (1, 5, 10, 20, 50)
SLOPE_KS = (10, 20, 50, 100)
FEATURES = [
    *(f"score_mean_top_{k}" for k in MEAN_TOP_KS),
    "score_mean_tail",
    "score_std",
    "score_range",
    *(f"gap_at_{k}" for k in GAP_KS),
    "max_gap",
    "max_gap_rank",
    *(f"slope_top_{k}" for k in SLOPE_KS),
    "softmax_entropy",
]


def features(scores: list[float]) -> list[float]:
    curve = np.asarray(list(scores) + [scores[-1]] * (K_CAP - len(scores)), dtype=np.float64)
    values = {f"score_mean_top_{k}": float(curve[:k].mean()) for k in MEAN_TOP_KS}
    values["score_mean_tail"] = float(curve[-25:].mean())
    values["score_std"] = float(curve.std())
    values["score_range"] = float(curve.max() - curve.min())
    for k in GAP_KS:
        values[f"gap_at_{k}"] = float(curve[k - 1] - curve[k])
    gaps = curve[:-1] - curve[1:]
    largest = int(np.argmax(gaps))
    values["max_gap"] = float(gaps[largest])
    values["max_gap_rank"] = float((largest + 1) / K_CAP)
    ranks = np.arange(1, K_CAP + 1, dtype=np.float64)
    for k in SLOPE_KS:
        values[f"slope_top_{k}"] = float(np.polyfit(ranks[:k], curve[:k], 1)[0])
    probabilities = np.exp(curve - curve.max())
    probabilities /= probabilities.sum()
    values["softmax_entropy"] = float(-(probabilities * np.log(probabilities + 1e-15)).sum())
    return [values[name] for name in FEATURES]


def new_model(seed: int) -> XGBRegressor:
    return XGBRegressor(**XGB_PARAMS, random_state=seed)


def integer_k(prediction: np.ndarray, scale: float, margin: float) -> np.ndarray:
    return np.clip(np.rint(prediction * scale + margin), 1, K_CAP).astype(int)


def mean_recall(k: np.ndarray, gold_ranks: list[dict]) -> float:
    """gold_ranks[i]: gold page -> its rank in question i's list (None when not in the list)."""
    per_question = [
        sum(rank is not None and rank <= int(k_i) for rank in ranks.values()) / len(ranks)
        for k_i, ranks in zip(k, gold_ranks)
    ]
    return float(np.mean(per_question))


def calibrate(prediction: np.ndarray, gold_ranks: list[dict], budget: float = MEAN_K_BUDGET) -> tuple[float, float]:
    """(scale, margin) with the best recall at mean K < budget; ties -> smaller mean K, then smaller scale."""
    best = None
    for scale in CALIBRATION_SCALES:
        for margin in CALIBRATION_MARGINS:
            k = integer_k(prediction, float(scale), float(margin))
            mean_k = float(k.mean())
            if mean_k >= budget:
                continue
            value = (mean_recall(k, gold_ranks), -mean_k, -float(scale))
            if best is None or value > best[0]:
                best = (value, float(scale), float(margin))
    return best[1], best[2]


def nested_oof_k(x, y, sources, n_pages, gold_ranks, budget):
    """-> (out-of-fold K, raw out-of-fold prediction, calibration of each outer fold)."""
    k = np.zeros(len(y), int)
    raw = np.zeros(len(y))
    folds = []
    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for fold, (train, test) in enumerate(outer.split(x, sources), 1):
        inner_prediction = np.full(len(train), np.nan)
        inner = StratifiedKFold(n_splits=4, shuffle=True, random_state=100 + fold)
        for j, (fit_idx, predict_idx) in enumerate(inner.split(x[train], sources[train])):
            model = new_model(100 + fold + j).fit(x[train[fit_idx]], y[train[fit_idx]])
            inner_prediction[predict_idx] = model.predict(x[train[predict_idx]])
        scale, margin = calibrate(inner_prediction, [gold_ranks[i] for i in train], budget)
        raw[test] = new_model(1000 + fold).fit(x[train], y[train]).predict(x[test])
        k[test] = np.minimum(integer_k(raw[test], scale, margin), n_pages[test])
        folds.append({"fold": fold, "scale": scale, "margin": margin})
    return k, raw, folds


def run(light_rows: list[dict], qrels: dict, budget: float = MEAN_K_BUDGET):
    """-> (one K row per question, metrics, timing, deployment model, deployment calibration)."""
    qids = [row["qid"] for row in light_rows]
    sources = np.asarray([qid.split("::")[0] for qid in qids])
    started = time.perf_counter()
    x = np.asarray([features(row["scores"]) for row in light_rows], np.float32)
    feature_time = time.perf_counter() - started

    ranked = [row["ranked_pages"] for row in light_rows]
    n_pages = np.asarray([len(pages) for pages in ranked])
    gold_ranks = [
        {page: pages.index(page) + 1 if page in pages else None for page in qrels[qid]}
        for qid, pages in zip(qids, ranked)
    ]
    y = np.asarray(
        [max(ranks.values()) if all(r is not None for r in ranks.values()) else K_CAP for ranks in gold_ranks],
        np.float32,
    )

    oof_started = time.perf_counter()
    k, raw, folds = nested_oof_k(x, y, sources, n_pages, gold_ranks, budget)
    oof_time = time.perf_counter() - oof_started

    fit_started = time.perf_counter()
    final_model = new_model(2026).fit(x, y)
    scale, margin = calibrate(raw, gold_ranks, budget)
    fit_time = time.perf_counter() - fit_started
    predict_started = time.perf_counter()
    k_final = np.minimum(integer_k(final_model.predict(x), scale, margin), n_pages)
    predict_time = time.perf_counter() - predict_started

    metrics = {ADAPTIVE: {}, **{f"fixed K={fixed}": {} for fixed in FIXED_KS}}
    for source in ("all",) + SOURCES:
        idx = np.flatnonzero(np.ones(len(qids), bool) if source == "all" else sources == source)
        subset = ([ranked[i] for i in idx], [gold_ranks[i] for i in idx])
        metrics[ADAPTIVE][source] = prefix_metrics(k[idx], *subset)
        for fixed in FIXED_KS:
            metrics[f"fixed K={fixed}"][source] = prefix_metrics(np.minimum(fixed, n_pages[idx]), *subset)

    rows = [
        {
            "qid": qid,
            "k": int(k[i]),
            "k_final_model": int(k_final[i]),
            "target_k": int(y[i]),
            "n_candidates": int(n_pages[i]),
            "oof_prediction_raw": round(float(raw[i]), 3),
        }
        for i, qid in enumerate(qids)
    ]
    timing = {
        "features_ms_per_query": round(1000 * feature_time / len(qids), 3),
        "nested_oof_train_s": round(oof_time, 3),
        "final_model_fit_s": round(fit_time, 3),
        "predict_ms_per_query": round(1000 * predict_time / len(qids), 3),
    }
    deployment = {
        "features": FEATURES,
        "params": XGB_PARAMS,
        "scale": scale,
        "margin": margin,
        "cap": K_CAP,
        "budget_mean_k_lt": budget,
        "oof_fold_calibration": folds,
        "note": "K = min(clip(round(pred*scale+margin), 1, 100), list length)",
    }
    return rows, metrics, timing, final_model, deployment
