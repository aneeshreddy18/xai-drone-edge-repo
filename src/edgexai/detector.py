"""ONNX Runtime YOLO detector: letterbox, inference, NMS, metadata.

This module is the single source of truth for pre/post-processing. The benchmark,
the explainers, the FastAPI service and the Gradio demo all go through it, so every
number in the project is produced by the same code path.

Runtime dependencies are only numpy, opencv and onnxruntime (no torch).
"""

from __future__ import annotations

import ast
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

PAD_VALUE = 114  # Ultralytics letterbox grey


# --------------------------------------------------------------------------- types
@dataclass
class Detections:
    boxes: np.ndarray  # (n, 4) xyxy
    scores: np.ndarray  # (n,)
    classes: np.ndarray  # (n,) int

    def __len__(self) -> int:
        return len(self.scores)

    @staticmethod
    def empty() -> "Detections":
        return Detections(np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.int64))


@dataclass
class LetterboxInfo:
    ratio: float
    left: int
    top: int
    orig_hw: tuple[int, int]
    input_hw: tuple[int, int]
    valid: tuple[int, int, int, int] = field(default=(0, 0, 0, 0))  # x0, y0, x1, y1 of real image in input space

    def valid_mask(self) -> np.ndarray:
        m = np.zeros(self.input_hw, np.float32)
        x0, y0, x1, y1 = self.valid
        m[y0:y1, x0:x1] = 1.0
        return m


# --------------------------------------------------------------------- pre/post
def letterbox(img_bgr: np.ndarray, size: tuple[int, int] = (640, 640)) -> tuple[np.ndarray, LetterboxInfo]:
    """Resize keeping aspect ratio and pad to a fixed square (static-shape ONNX)."""
    h, w = img_bgr.shape[:2]
    nh, nw = size
    r = min(nh / h, nw / w)
    uw, uh = int(round(w * r)), int(round(h * r))
    dw, dh = (nw - uw) / 2, (nh - uh) / 2
    if (w, h) != (uw, uh):
        img_bgr = cv2.resize(img_bgr, (uw, uh), interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    out = cv2.copyMakeBorder(img_bgr, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(PAD_VALUE,) * 3)
    if out.shape[:2] != (nh, nw):  # rounding safety net
        out = cv2.resize(out, (nw, nh), interpolation=cv2.INTER_LINEAR)
    info = LetterboxInfo(r, left, top, (h, w), (nh, nw), (left, top, left + uw, top + uh))
    return out, info


def to_blob(letterboxed_bgr: np.ndarray) -> np.ndarray:
    """BGR uint8 HxWx3 -> float32 1x3xHxW in [0, 1], RGB."""
    x = letterboxed_bgr[:, :, ::-1].transpose(2, 0, 1)
    return np.ascontiguousarray(x[None], dtype=np.float32) / 255.0


def blob_to_bgr(blob: np.ndarray) -> np.ndarray:
    x = np.clip(blob[0].transpose(1, 2, 0) * 255.0, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(x[:, :, ::-1])


def split_output(out: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Raw YOLOv8/11 output (1, 4+nc, A) -> boxes xyxy in input space (A, 4) and class scores (A, nc)."""
    p = out[0].T
    xywh, scores = p[:, :4], p[:, 4:]
    xyxy = np.empty_like(xywh)
    xyxy[:, 0] = xywh[:, 0] - xywh[:, 2] / 2
    xyxy[:, 1] = xywh[:, 1] - xywh[:, 3] / 2
    xyxy[:, 2] = xywh[:, 0] + xywh[:, 2] / 2
    xyxy[:, 3] = xywh[:, 1] + xywh[:, 3] / 2
    return xyxy, scores


def nms_detections(
    boxes: np.ndarray, scores: np.ndarray, conf: float, iou: float, max_det: int = 300
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Class-aware NMS on input-space boxes. Returns boxes, confidences, class ids."""
    cls = scores.argmax(1)
    confs = scores[np.arange(len(scores)), cls]
    keep = confs > conf
    b, s, c = boxes[keep], confs[keep], cls[keep]
    if len(b) == 0:
        return np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.int64)
    if len(b) > 3000:
        top = np.argsort(-s)[:3000]
        b, s, c = b[top], s[top], c[top]
    off = c[:, None].astype(np.float32) * 8192.0  # separate classes
    nb = b + off
    xywh = np.stack([nb[:, 0], nb[:, 1], nb[:, 2] - nb[:, 0], nb[:, 3] - nb[:, 1]], 1)
    idx = cv2.dnn.NMSBoxes(xywh.tolist(), s.tolist(), float(conf), float(iou))
    idx = np.asarray(idx, dtype=np.int64).reshape(-1)[:max_det]
    return b[idx].astype(np.float32), s[idx].astype(np.float32), c[idx].astype(np.int64)


def postprocess(out: np.ndarray, info: LetterboxInfo, conf=0.25, iou=0.7, max_det=300) -> Detections:
    boxes, scores = split_output(out)
    b, s, c = nms_detections(boxes, scores, conf, iou, max_det)
    if len(b) == 0:
        return Detections.empty()
    b = b - np.array([info.left, info.top, info.left, info.top], np.float32)
    b = b / info.ratio
    h, w = info.orig_hw
    b[:, [0, 2]] = b[:, [0, 2]].clip(0, w)
    b[:, [1, 3]] = b[:, [1, 3]].clip(0, h)
    return Detections(b, s, c)


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between (K,4) and (A,4) xyxy boxes -> (K, A)."""
    ix0 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy0 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix1 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix1 - ix0, 0, None) * np.clip(iy1 - iy0, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + ab[None, :] - inter + 1e-9)


# ----------------------------------------------------------------------- session
_OPT = {
    "all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
    "extended": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
    "basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
    "none": ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
}


def read_metadata(sess: ort.InferenceSession) -> dict:
    """Ultralytics stores names / imgsz / stride as stringified python objects in the ONNX metadata."""
    md = sess.get_modelmeta().custom_metadata_map
    out: dict = {}
    for key in ("names", "imgsz", "stride", "task"):
        if key in md:
            try:
                out[key] = ast.literal_eval(md[key])
            except (ValueError, SyntaxError):
                out[key] = md[key]
    return out


class OnnxDetector:
    """Thin wrapper around an ONNX Runtime session for Ultralytics-style YOLO exports.

    Output 0 is always the raw detection tensor (1, 4+nc, A). Any further outputs are
    the activation maps added by ``explain.graph.add_explain_outputs``.
    """

    def __init__(self, path: str | Path, threads: int | None = None, opt: str = "all", providers=None):
        self.path = str(path)
        so = ort.SessionOptions()
        so.graph_optimization_level = _OPT[opt]
        if threads:
            so.intra_op_num_threads = int(threads)
            so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(self.path, so, providers=providers or ["CPUExecutionProvider"])
        inp = self.sess.get_inputs()[0]
        self.input_name = inp.name
        h, w = inp.shape[2], inp.shape[3]
        meta = read_metadata(self.sess)
        if not isinstance(h, int) or not isinstance(w, int):
            h, w = (meta.get("imgsz") or [640, 640])[:2]
        self.size = (int(h), int(w))
        names = meta.get("names")
        self.names: dict[int, str] = {int(k): str(v) for k, v in names.items()} if isinstance(names, dict) else {}
        self.output_names = [o.name for o in self.sess.get_outputs()]

    # -- raw forward
    def run(self, blob: np.ndarray) -> list[np.ndarray]:
        return self.sess.run(None, {self.input_name: blob})

    def forward(self, blob: np.ndarray) -> np.ndarray:
        return self.sess.run([self.output_names[0]], {self.input_name: blob})[0]

    # -- convenience
    def class_name(self, c: int) -> str:
        return self.names.get(int(c), str(int(c)))

    def prepare(self, img_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, LetterboxInfo]:
        lb, info = letterbox(img_bgr, self.size)
        return to_blob(lb), lb, info

    def predict(self, img_bgr: np.ndarray, conf=0.25, iou=0.7, max_det=300):
        """Returns (Detections, timings_ms dict, LetterboxInfo)."""
        t0 = time.perf_counter()
        blob, _, info = self.prepare(img_bgr)
        t1 = time.perf_counter()
        out = self.forward(blob)
        t2 = time.perf_counter()
        det = postprocess(out, info, conf, iou, max_det)
        t3 = time.perf_counter()
        return det, {"pre": (t1 - t0) * 1e3, "infer": (t2 - t1) * 1e3, "post": (t3 - t2) * 1e3}, info


def match_detections(ref_boxes, ref_cls, test_boxes, test_cls, iou_thr: float = 0.5) -> np.ndarray:
    """Greedy one-to-one match of reference detections to test detections (same class, IoU >= thr).

    Returns an int array (n_ref,) with the matched test index or -1.
    """
    out = np.full(len(ref_cls), -1, dtype=np.int64)
    if len(ref_cls) == 0 or len(test_cls) == 0:
        return out
    iou = box_iou(np.asarray(ref_boxes), np.asarray(test_boxes))
    iou[np.asarray(ref_cls)[:, None] != np.asarray(test_cls)[None, :]] = 0.0
    taken: set[int] = set()
    for i in np.argsort(-iou.max(1)):  # most confident overlaps first
        for j in np.argsort(-iou[i]):
            if iou[i, j] < iou_thr:
                break
            if int(j) not in taken:
                out[i] = j
                taken.add(int(j))
                break
    return out
