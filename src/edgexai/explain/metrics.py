"""Metrics for comparing two explanation maps and for testing how faithful one is.

Agreement (map A vs map B, both for the same target):
    spearman        rank correlation over the whole valid image (160x160 area-downsampled)
    spearman_local  same, inside a window around the target
    iou5            IoU of the top-5% most salient pixels over the whole image
    iou20_local     IoU of the top-20% most salient pixels inside the window around the target
                    (global top-k overlap is dominated by Monte-Carlo noise in the far background)
Faithfulness of one map for one model:
    deletion AUC    remove the most salient pixels (in multiples of the target's own area)
                    and track the target score; LOWER = the map found what the model needs
Localisation:
    pointing        is the saliency peak inside the target box?
    energy_ratio    share of saliency mass inside the target box divided by the box's share of
                    the image area (1 = uniform, >1 = concentrated on the target)
"""

from __future__ import annotations

from typing import Callable

import cv2
import numpy as np
from scipy.stats import rankdata

from .drise import BASELINE, target_scores

DELETION_MULTS = (0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)  # multiples of the target box area


def _crop(m: np.ndarray, valid_box) -> np.ndarray:
    x0, y0, x1, y1 = valid_box
    return m[y0:y1, x0:x1]


def _down(m: np.ndarray, size: int = 160) -> np.ndarray:
    return cv2.resize(m.astype(np.float32), (size, size), interpolation=cv2.INTER_AREA)


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.ravel(), b.ravel()
    if a.std() < 1e-12 or b.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def topk_iou(a: np.ndarray, b: np.ndarray, frac: float) -> float:
    k = max(1, int(frac * a.size))
    ia = np.argsort(-a.ravel(), kind="stable")[:k]
    ib = np.argsort(-b.ravel(), kind="stable")[:k]
    sa, sb = np.zeros(a.size, bool), np.zeros(b.size, bool)
    sa[ia], sb[ib] = True, True
    return float((sa & sb).sum() / (sa | sb).sum())


def local_window(box, valid_box, min_half: int = 48) -> tuple[int, int, int, int]:
    """Window (x0,y0,x1,y1) around the target, clipped to the valid image area."""
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    half = max(min_half, 2 * max(x1 - x0, y1 - y0))
    vx0, vy0, vx1, vy1 = valid_box
    return (int(max(vx0, cx - half)), int(max(vy0, cy - half)), int(min(vx1, cx + half)), int(min(vy1, cy + half)))


def agreement(a: np.ndarray, b: np.ndarray, box, valid_box) -> dict[str, float]:
    ca, cb = _down(_crop(a, valid_box)), _down(_crop(b, valid_box))
    wx0, wy0, wx1, wy1 = local_window(box, valid_box)
    la, lb = a[wy0:wy1, wx0:wx1], b[wy0:wy1, wx0:wx1]
    return {
        "spearman": spearman(ca, cb),
        "spearman_local": spearman(la, lb) if la.size > 4 else float("nan"),
        "iou5": topk_iou(ca, cb, 0.05),
        "iou20_local": topk_iou(la, lb, 0.20) if la.size > 4 else float("nan"),
    }


def localisation(m: np.ndarray, box, valid_area: float) -> dict[str, float]:
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    x0, y0 = max(x0, 0), max(y0, 0)
    tot = float(m.sum())
    iy, ix = np.unravel_index(int(m.argmax()), m.shape)
    frac_area = max((x1 - x0) * (y1 - y0), 1) / valid_area
    energy = float(m[y0:y1, x0:x1].sum() / tot) if tot > 0 else float("nan")
    return {"pointing": float(x0 <= ix < x1 and y0 <= iy < y1), "energy_ratio": energy / frac_area}


def deletion_auc(
    forward: Callable[[np.ndarray], np.ndarray],
    blob: np.ndarray,
    sal: np.ndarray,
    box: np.ndarray,
    cls: int,
    mults=DELETION_MULTS,
) -> tuple[float, np.ndarray]:
    """Deletion test for one (model, map, target). Returns (AUC, normalised score curve)."""
    h, w = sal.shape
    area = max((box[2] - box[0]) * (box[3] - box[1]), 1.0)
    order = np.argsort(-sal.ravel(), kind="stable")
    tb, tc = box[None].astype(np.float32), np.array([cls])
    x = blob[0]
    scores = []
    for r in mults:
        keep = np.ones(h * w, np.float32)
        keep[order[: int(round(r * area))]] = 0.0
        m = keep.reshape(h, w)
        masked = (x * m + BASELINE * (1.0 - m))[None].astype(np.float32)
        scores.append(float(target_scores(forward(masked), tb, tc)[0]))
    s = np.asarray(scores) / max(scores[0], 1e-9)
    auc = float(np.sum((s[1:] + s[:-1]) / 2) / (len(s) - 1))  # trapezoid on a log-spaced axis, x in [0, 1]
    return auc, s
