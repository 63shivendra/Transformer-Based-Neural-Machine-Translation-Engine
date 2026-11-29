"""FastAPI inference service + web demo for the Transformer NMT engine.

    uvicorn app.main:app --host 0.0.0.0 --port 7860
"""
from __future__ import annotations

import json
import os
import threading
import time
from collections import deque
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from nmt.translator import Translator

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = Path(os.environ.get("NMT_ARTIFACTS", ROOT / "artifacts"))
METRICS_FILE = ROOT / "results" / "metrics.json"
STATIC = Path(__file__).resolve().parent / "static"
MAX_CHARS = 1000
MAX_LINES = 32

torch.set_num_threads(int(os.environ.get("NMT_THREADS", os.cpu_count() or 2)))
translator = Translator(ARTIFACTS, device=os.environ.get("NMT_DEVICE"))
_lock = threading.Lock()  # one decode at a time keeps CPU latency predictable
_latencies: deque[float] = deque(maxlen=1000)

app = FastAPI(title="Transformer NMT Engine", version="1.0.0",
              description="English→German neural machine translation, Transformer implemented from scratch.")


class TranslateRequest(BaseModel):
    text: str = Field(..., description="Text to translate; one sentence per line.", examples=["A man is riding a bicycle."])
    beam_size: int = Field(4, ge=1, le=8)


class TranslateResponse(BaseModel):
    translation: str
    lines: list[str]
    beam_size: int
    output_tokens: int
    latency_ms: float


@app.post("/api/translate", response_model=TranslateResponse)
def translate(req: TranslateRequest) -> TranslateResponse:
    text = req.text.strip()
    if not text:
        raise HTTPException(400, "text is empty")
    if len(text) > MAX_CHARS:
        raise HTTPException(413, f"text longer than {MAX_CHARS} characters")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) > MAX_LINES:
        raise HTTPException(413, f"more than {MAX_LINES} lines")
    t0 = time.perf_counter()
    with _lock:
        ids = translator.translate_ids(translator.encode(lines), req.beam_size)
    out = translator.decode_ids(ids)
    ms = (time.perf_counter() - t0) * 1000
    _latencies.append(ms)
    return TranslateResponse(translation="\n".join(out), lines=out, beam_size=req.beam_size,
                             output_tokens=sum(len(i) for i in ids), latency_ms=round(ms, 1))


@app.get("/api/info")
def info() -> dict:
    lat = sorted(_latencies)
    live = {}
    if lat:
        live = {"requests": len(lat), "p50_ms": round(lat[len(lat) // 2], 1),
                "p95_ms": round(lat[min(len(lat) - 1, int(0.95 * len(lat)))], 1)}
    bench = json.loads(METRICS_FILE.read_text(encoding="utf-8")) if METRICS_FILE.exists() else None
    return {
        "src_lang": translator.src_lang,
        "tgt_lang": translator.tgt_lang,
        "device": str(translator.device),
        "parameters_m": round(translator.model.num_parameters() / 1e6, 1),
        "config": translator.model.cfg.to_dict(),
        "live_latency": live,
        "benchmark": bench,
    }


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
