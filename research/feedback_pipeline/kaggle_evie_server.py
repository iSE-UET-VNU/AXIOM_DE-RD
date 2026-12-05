# %% [markdown]
# # EVIE-4.5B query encoder (Kaggle + ngrok)
#
# Encodes **text queries only** with `tencent/EVIE-4.5B` and returns their multi-vectors. Page vectors stay on your
# machine: MaxSim scoring runs locally in `research/feedback_pipeline/evie.py`. Nothing needs to be uploaded.
#
# **Before running**
# - Settings: Accelerator **GPU T4** (one GPU used), Internet **On**.
# - Add-ons -> Secrets: `NGROK_AUTHTOKEN`; optional `EVIE_SERVER_TOKEN` (fixed access token) and `NGROK_DOMAIN`
#   (your free ngrok static domain) so the values in your `.env` stay valid across sessions.
# - Run cells one by one in an **interactive session** (not "Save & Run All"): the server lives in the kernel.
# - Keep the notebook **private**: the last cell prints the access token.
#
# On your machine: put `EVIE_SERVER_URL` / `EVIE_SERVER_TOKEN` in `.env`, then
# `python research/feedback_pipeline/run.py all --online`.
#
# Source of truth: `research/feedback_pipeline/kaggle_evie_server.py` (percent format); the `.ipynb` is generated from it.

# %%
# ---- Config
import os
from pathlib import Path

MODEL_ID = os.environ.get("EVIE_MODEL", "tencent/EVIE-4.5B")  # or a Kaggle model input path
PORT = 8000
EVIE_REPO = "https://github.com/Tencent/EVIE.git"
EVIE_COMMIT = "70b8a2be14de7285970a05ac0f670f768abad966"  # commit recorded with the cached score matrix
WORK = Path("/kaggle/working")
QUERY_BATCH = 16
HEADS = (64, 128, 256, 512, 1024, 2048)

# %%
# ---- Setup: EVIE repo at the pinned commit + its requirements (transformers==5.13.1); torch from the Kaggle image
import subprocess
import sys

repo = WORK / "EVIE"
if not repo.exists():
    subprocess.run(["git", "clone", "-q", EVIE_REPO, str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "checkout", "-q", EVIE_COMMIT], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(repo / "requirements.txt"),
                "fastapi", "uvicorn", "pyngrok"], check=True)
sys.path.insert(0, str(repo / "colpali"))

# %%
# ---- Model: fp16 + sdpa on T4 (as in the cached run), bidirectional attention
import torch
import torch.nn.functional as F
from colpali_engine.models import ColQwen3_5, ColQwen3_5Processor
from colpali_engine.models.qwen3_5.colqwen3_5.modeling_colqwen3_5 import set_active_head

model = ColQwen3_5.from_pretrained(MODEL_ID, torch_dtype=torch.float16, device_map="cuda:0",
                                   attn_implementation="sdpa").eval()
model.enable_bidirectional_attention()
processor = ColQwen3_5Processor.from_pretrained(MODEL_ID)
print(f"{MODEL_ID} loaded, GPU mem {torch.cuda.memory_allocated() / 1e9:.1f} GB")


@torch.inference_mode()
def encode_queries(queries, dim=128, mode="head"):
    """-> list of [n_tokens, dim] float16 CPU tensors (padding tokens removed).
    head: Matryoshka head `dim` (set_active_head); slice: 2048-D output cut to `dim`, then L2-normalised."""
    set_active_head(model, dim if mode == "head" else 2048)
    out = []
    for s in range(0, len(queries), QUERY_BATCH):
        batch = processor.process_queries(queries[s:s + QUERY_BATCH]).to(model.device)
        model.rope_deltas = None  # required before a text forward (EVIE README)
        emb = model(**batch)
        if mode == "slice":
            emb = F.normalize(emb[..., :dim].float(), dim=-1)
        emb = emb.to(torch.float16).cpu()
        mask = batch["attention_mask"].bool().cpu()
        out += [emb[j][mask[j]] for j in range(emb.shape[0])]
    return out


# %%
# ---- Self-test
import time

t0 = time.time()
for mode in ("head", "slice"):
    q = encode_queries(["Port 2 of the MCS 51 Family microcontroller is specifically responsible for what function "
                        "during accesses to external Data Memory that use 16-bit addresses?"], 128, mode)[0]
    print(f"{mode}: shape {tuple(q.shape)}, token norms {q.float().norm(dim=-1)[:4].tolist()}")
print(f"{time.time() - t0:.2f}s")

# %%
# ---- API + ngrok
import base64
import secrets
import threading

import uvicorn
from fastapi import FastAPI, Header, HTTPException
from kaggle_secrets import UserSecretsClient
from pydantic import BaseModel
from pyngrok import ngrok


def _secret(name):
    try:
        return UserSecretsClient().get_secret(name)
    except Exception:
        return None


TOKEN = _secret("EVIE_SERVER_TOKEN") or secrets.token_urlsafe(24)
NGROK_DOMAIN = _secret("NGROK_DOMAIN")
app = FastAPI()
gpu_lock = threading.Lock()


class EncodeReq(BaseModel):
    queries: list[str]
    dim: int = 128
    mode: str = "head"


@app.get("/health")
def health():
    return {"model": MODEL_ID, "commit": EVIE_COMMIT, "device": torch.cuda.get_device_name(0), "dtype": "float16"}


@app.post("/encode")
def encode(req: EncodeReq, x_token: str = Header(None)):
    """-> {"vectors": [base64 float16 little-endian, row-major [n_tokens, dim]], "n_tokens": [int], "dim", "encode_s"}"""
    if not secrets.compare_digest(x_token or "", TOKEN):
        raise HTTPException(401, "bad token")
    if not req.queries or len(req.queries) > 256 or req.dim not in HEADS or req.mode not in ("head", "slice"):
        raise HTTPException(400, f"1-256 queries, dim in {HEADS}, mode head|slice")
    with gpu_lock:
        t0 = time.time()
        embs = encode_queries(req.queries, req.dim, req.mode)
    return {"vectors": [base64.b64encode(e.numpy().astype("<f2").tobytes()).decode() for e in embs],
            "n_tokens": [int(e.shape[0]) for e in embs], "dim": req.dim, "mode": req.mode,
            "encode_s": round(time.time() - t0, 3)}


server = uvicorn.Server(uvicorn.Config(app, host="0.0.0.0", port=PORT, log_level="warning"))
threading.Thread(target=server.run, daemon=True).start()
time.sleep(2)
ngrok.set_auth_token(UserSecretsClient().get_secret("NGROK_AUTHTOKEN"))
tunnel = ngrok.connect(PORT, "http", domain=NGROK_DOMAIN) if NGROK_DOMAIN else ngrok.connect(PORT, "http")
print("EVIE encoder is up. In your .env:")
print(f"  EVIE_SERVER_URL={tunnel.public_url}")
print(f"  EVIE_SERVER_TOKEN={TOKEN}")

# %% [markdown]
# Keep the session open while the client runs. To stop: run the next cell (or restart the kernel).

# %%
ngrok.kill()
server.should_exit = True
