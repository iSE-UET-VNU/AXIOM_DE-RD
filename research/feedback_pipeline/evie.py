"""EVIE-4.5B late-interaction scoring for the re-retrieval step (no page is encoded here).

Page vectors: the 128-D EVIE V2 (skip blank squares) token vectors of all 5,091 pages, commit 70b8a2b, 144 dpi, first 128
dims of the 2048-D output re-normalised (data/evie_v2_vectors_dd_handoff_214/evie_v2_vectors/vectors_128.f16 +
vectors_index.jsonl). Query vectors: the same model, mode "slice" (2048-D output cut to 128 dims, L2-normalised per
token), from the Kaggle server notebook research/feedback_pipeline/kaggle_evie_server.ipynb (EVIE_SERVER_URL /
EVIE_SERVER_TOKEN in the environment or repo .env). Encoded queries are cached by text in cache/evie_queries/ and in
the committed bundle cache_bundle/evie_queries.npz, so offline runs need no GPU.
Score = MaxSim (sum over query tokens of the max dot product over page tokens), float32.
"""
import base64
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import requests

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DIM, MODE, BATCH = 128, "slice", 16
QCACHE = HERE / "cache/evie_queries"
QBUNDLE = HERE / "cache_bundle/evie_queries.npz"


def _env(name):
    if os.environ.get(name):
        return os.environ[name]
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            k, sep, v = line.partition("=")
            if sep and k.strip() == name:
                return v.strip().strip("'\"")
    return ""


class Pages:
    def __init__(self, vec_dir):
        vec_dir = Path(vec_dir)
        self.V = np.memmap(vec_dir / "vectors_128.f16", np.float16, "r").reshape(-1, DIM)
        self.index = {}
        for line in open(vec_dir / "vectors_index.jsonl", encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                self.index[r["page_id"]] = (r["offset"], r["rows"])
        self._cache = {}

    def page(self, pid):
        if pid not in self._cache:
            o, n = self.index[pid]
            self._cache[pid] = np.asarray(self.V[o:o + n], dtype=np.float32)
        return self._cache[pid]

    def maxsim(self, qvec, pids):
        return {p: float((qvec @ self.page(p).T).max(axis=1).sum()) for p in pids}


def qkey(text):
    return hashlib.sha256(f"evie-4.5b|70b8a2b|{MODE}|{DIM}\n{text}".encode("utf-8")).hexdigest()


class Queries:
    """Query vectors by text: cache/evie_queries/<key>.npy, then the bundle, then (online) the Kaggle server."""

    def __init__(self, online=False):
        self.online = online
        self.bundle = dict(np.load(QBUNDLE)) if QBUNDLE.exists() else {}
        self.used = {}

    def encode(self, texts):
        out, todo = {}, []
        for t in dict.fromkeys(texts):
            k = qkey(t)
            if (QCACHE / f"{k}.npy").exists():
                out[t] = np.load(QCACHE / f"{k}.npy").astype(np.float32)
            elif k in self.bundle:
                out[t] = self.bundle[k].astype(np.float32)
            else:
                todo.append(t)
        if todo:
            if not self.online:
                raise SystemExit(f"offline: {len(todo)} EVIE query vectors not cached; start the Kaggle server and rerun with --online")
            QCACHE.mkdir(parents=True, exist_ok=True)
            for t, v in zip(todo, self._server(todo)):
                np.save(QCACHE / f"{qkey(t)}.npy", v.astype(np.float16))
                out[t] = v.astype(np.float16).astype(np.float32)   # same precision as a cached read
        for t, v in out.items():
            self.used[qkey(t)] = v.astype(np.float16)
        return [out[t] for t in texts]

    def _server(self, texts):
        url, tok = _env("EVIE_SERVER_URL").rstrip("/"), _env("EVIE_SERVER_TOKEN")
        if not url or not tok:
            raise SystemExit("set EVIE_SERVER_URL and EVIE_SERVER_TOKEN (printed by kaggle_evie_server.ipynb)")
        h = {"X-Token": tok, "ngrok-skip-browser-warning": "1"}
        print("[evie server]", requests.get(url + "/health", headers=h, timeout=30).json())
        vecs = []
        for s in range(0, len(texts), BATCH):
            for attempt in range(3):
                try:
                    r = requests.post(url + "/encode", headers=h, timeout=600, json={"queries": texts[s:s + BATCH], "dim": DIM, "mode": MODE})
                    r.raise_for_status()
                    js = r.json()
                    break
                except requests.RequestException:
                    if attempt == 2:
                        raise
                    time.sleep(5)
            vecs += [np.frombuffer(base64.b64decode(b), dtype="<f2").reshape(n, DIM).astype(np.float32)
                     for b, n in zip(js["vectors"], js["n_tokens"])]
        return vecs

    def export(self, path=QBUNDLE):
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **self.used)
        return len(self.used)
