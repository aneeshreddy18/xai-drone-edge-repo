"""D-RISE: black-box, per-detection saliency (Petsiuk et al., BMVC 2021).

For a target detection (box, class) we randomly mask the input N times, run the model on
each masked image and score how well the model still "finds" the target:

    s(masked) = max over predictions p of  IoU(box_p, box_target) * score_p[class_target]

The saliency map is the mask average weighted by that score. Because it only needs
forward passes it explains FP32 and INT8 models with the identical procedure, and the
same masks can be fed to both models (paired design). One set of N forward passes
explains *all* targets of an image at once.
"""

from __future__ import annotations

import math
from typing import Callable

import cv2
import numpy as np

from ..detector import PAD_VALUE, box_iou, split_output

BASELINE = PAD_VALUE / 255.0


def rise_mask(rng: np.random.Generator, h: int, w: int, grid: int, p1: float) -> np.ndarray:
    """One RISE mask: random binary grid, bilinearly upsampled, randomly shifted. (h, w) in [0, 1]."""
    ch, cw = math.ceil(h / grid), math.ceil(w / grid)
    cells = (rng.random((grid, grid)) < p1).astype(np.float32)
    big = cv2.resize(cells, ((grid + 1) * cw, (grid + 1) * ch), interpolation=cv2.INTER_LINEAR)
    dy, dx = int(rng.integers(0, ch)), int(rng.integers(0, cw))
    return big[dy : dy + h, dx : dx + w]


def target_scores(out: np.ndarray, t_boxes: np.ndarray, t_cls: np.ndarray) -> np.ndarray:
    """Score of every target for one raw model output. (K,)"""
    boxes, scores = split_output(out)
    iou = box_iou(t_boxes, boxes)  # (K, A)
    cs = scores[:, t_cls].T  # (K, A)
    return (iou * cs).max(1)


def drise(
    forward: Callable[[np.ndarray], np.ndarray],
    blob: np.ndarray,
    t_boxes: np.ndarray,
    t_cls: np.ndarray,
    n_masks: int = 400,
    grid: int = 32,
    p1: float = 0.5,
    seed: int = 0,
    valid: np.ndarray | None = None,
) -> np.ndarray:
    """Return raw saliency maps (K, H, W) float32, one per target, in input space."""
    _, _, h, w = blob.shape
    k = len(t_cls)
    rng = np.random.default_rng(seed)
    sal = np.zeros((k, h, w), np.float32)
    x = blob[0]
    for _ in range(n_masks):
        m = rise_mask(rng, h, w, grid, p1)
        masked = (x * m + BASELINE * (1.0 - m))[None].astype(np.float32)
        s = target_scores(forward(masked), t_boxes, t_cls)  # (K,)
        sal += s[:, None, None].astype(np.float32) * m[None]
    sal /= max(n_masks * p1, 1e-9)
    if valid is not None:
        sal *= valid[None]
    return sal


def normalise(m: np.ndarray) -> np.ndarray:
    lo, hi = float(m.min()), float(m.max())
    return ((m - lo) / (hi - lo)).astype(np.float32) if hi > lo else np.zeros_like(m, dtype=np.float32)
