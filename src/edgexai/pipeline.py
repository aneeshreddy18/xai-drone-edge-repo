"""One inference path shared by the FastAPI service and the Gradio demo.

``Engine`` wraps one precision (FP32 or INT8): a plain session for fast detection and an
optional *explain* session (same model + P3/P4/P5 feature maps as extra outputs) for EigenCAM.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .detector import Detections, LetterboxInfo, OnnxDetector, postprocess
from .explain.eigencam import eigencam
from .explain.graph import explain_path
from .explain.metrics import _down, spearman, topk_iou
from .viz import draw_detections, overlay_heatmap


@dataclass
class Result:
    detections: Detections
    timings_ms: dict
    names: dict
    cam: np.ndarray | None = None  # (H0, W0) in [0, 1], original image space
    overlay: np.ndarray | None = field(default=None, repr=False)  # BGR


class Engine:
    def __init__(self, model_path: str | Path, threads: int | None = None):
        self.path = Path(model_path)
        self.plain = OnnxDetector(self.path, threads=threads)
        ep = explain_path(self.path)
        self.explain = OnnxDetector(ep, threads=threads) if ep.exists() else None
        self.names = self.plain.names
        self.size_mb = self.path.stat().st_size / 1e6

    def run(self, img_bgr: np.ndarray, conf=0.25, iou=0.7, explain=False, levels=(0,), draw=True) -> Result:
        if explain and self.explain is None:
            raise RuntimeError(f"no explain graph next to {self.path.name}; run `python -m edgexai.explain.graph {self.path}`")
        det_session = self.explain if explain else self.plain
        t0 = time.perf_counter()
        blob, _, info = det_session.prepare(img_bgr)
        t1 = time.perf_counter()
        outs = det_session.run(blob)
        t2 = time.perf_counter()
        det = postprocess(outs[0], info, conf, iou)
        t3 = time.perf_counter()
        cam = None
        if explain:
            cam = _cam_in_original_space(outs[1:], info, det_session.size, levels)
        t4 = time.perf_counter()
        timings = {"pre": (t1 - t0) * 1e3, "infer": (t2 - t1) * 1e3, "post": (t3 - t2) * 1e3, "explain": (t4 - t3) * 1e3}
        timings["total"] = sum(timings.values())
        overlay = None
        if draw:
            base = overlay_heatmap(img_bgr, cam, 0.55) if cam is not None else img_bgr
            overlay = draw_detections(base, det.boxes, det.scores, det.classes, self.names)
        return Result(det, timings, self.names, cam, overlay)


def _cam_in_original_space(acts, info: LetterboxInfo, size, levels) -> np.ndarray:
    cam = eigencam(acts, size, levels, info.valid_mask())
    x0, y0, x1, y1 = info.valid
    cam = cam[y0:y1, x0:x1]
    h, w = info.orig_hw
    cam = cv2.resize(cam, (w, h), interpolation=cv2.INTER_LINEAR)
    lo, hi = float(cam.min()), float(cam.max())
    return ((cam - lo) / (hi - lo)).astype(np.float32) if hi > lo else cam


def map_agreement(a: np.ndarray, b: np.ndarray) -> dict:
    """How similar are two explanation maps (original image space)?"""
    da, db = _down(a), _down(b)
    return {"spearman": spearman(da, db), "iou5": topk_iou(da, db, 0.05), "iou20": topk_iou(da, db, 0.20)}
