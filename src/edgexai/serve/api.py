"""FastAPI service: detection + EigenCAM explanations for FP32 and INT8 ONNX models.

    FP32_MODEL=models/fp32.onnx INT8_MODEL=models/int8.onnx uvicorn edgexai.serve.api:app --port 8000

Endpoints
    GET  /health
    GET  /info
    POST /detect   multipart `file`; query: model=int8|fp32, conf, iou, explain, image
    POST /compare  multipart `file`; runs both models and returns detections + map agreement
    GET  /demo     Gradio UI (if gradio is installed and ENABLE_DEMO != 0)
"""

from __future__ import annotations

import base64
import os
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import RedirectResponse

from ..pipeline import Engine, Result, map_agreement

MAX_BYTES = 15 * 1024 * 1024
app = FastAPI(title="Explainable drone detector (FP32 vs INT8)", version="0.1.0")


@lru_cache(maxsize=1)
def engines() -> dict[str, Engine]:
    threads = int(os.getenv("ORT_THREADS", "0")) or None
    paths = {"fp32": os.getenv("FP32_MODEL", "models/fp32.onnx"), "int8": os.getenv("INT8_MODEL", "models/int8.onnx")}
    out = {k: Engine(p, threads) for k, p in paths.items() if Path(p).exists()}
    if not out:
        raise RuntimeError(f"no models found: {paths}")
    return out


def _decode(file: UploadFile) -> np.ndarray:
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "image too large (max 15 MB)")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "could not decode image")
    return img


def _png_b64(img_bgr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img_bgr)
    return base64.b64encode(buf.tobytes()).decode()


def _payload(r: Result, with_image: bool) -> dict:
    d = r.detections
    out = {
        "n": len(d),
        "detections": [
            {"box_xyxy": [round(float(v), 1) for v in b], "score": round(float(s), 4), "class_id": int(c), "class_name": r.names.get(int(c), str(int(c)))}
            for b, s, c in zip(d.boxes, d.scores, d.classes)
        ],
        "timings_ms": {k: round(v, 2) for k, v in r.timings_ms.items()},
    }  # fmt: skip
    if with_image and r.overlay is not None:
        out["overlay_png_base64"] = _png_b64(r.overlay)
    return out


@app.get("/health")
def health():
    return {"status": "ok", "models": sorted(engines())}


@app.get("/info")
def info():
    return {k: {"size_mb": round(e.size_mb, 2), "input": list(e.plain.size), "explain": e.explain is not None, "classes": e.names} for k, e in engines().items()}


@app.post("/detect")
def detect(
    file: UploadFile = File(...),
    model: str = Query("int8", pattern="^(fp32|int8)$"),
    conf: float = Query(0.25, ge=0.0, le=1.0),
    iou: float = Query(0.7, ge=0.0, le=1.0),
    explain: bool = False,
    image: bool = False,
):
    eng = engines().get(model)
    if eng is None:
        raise HTTPException(404, f"model '{model}' is not loaded; available: {sorted(engines())}")
    img = _decode(file)
    try:
        r = eng.run(img, conf, iou, explain=explain, draw=image)
    except RuntimeError as e:
        raise HTTPException(409, str(e)) from e
    return {"model": model, "explain": "eigencam" if explain else None, **_payload(r, image)}


@app.post("/compare")
def compare(file: UploadFile = File(...), conf: float = Query(0.25, ge=0.0, le=1.0), iou: float = Query(0.7, ge=0.0, le=1.0), image: bool = False):
    eng = engines()
    if not {"fp32", "int8"} <= set(eng):
        raise HTTPException(409, "both fp32 and int8 models must be loaded")
    img = _decode(file)
    try:
        rf, ri = eng["fp32"].run(img, conf, iou, explain=True, draw=image), eng["int8"].run(img, conf, iou, explain=True, draw=image)
    except RuntimeError as e:
        raise HTTPException(409, str(e)) from e
    return {"fp32": _payload(rf, image), "int8": _payload(ri, image), "eigencam_agreement": map_agreement(rf.cam, ri.cam)}


if os.getenv("ENABLE_DEMO", "1") != "0":
    try:
        import gradio as gr

        from .demo import build_demo

        app = gr.mount_gradio_app(app, build_demo(engines), path="/demo")

        @app.get("/", include_in_schema=False)
        def _root():
            return RedirectResponse("/demo")

    except ImportError:  # gradio not installed: API only
        pass
