"""Drawing helpers: boxes, heat-map overlays, labelled tiles."""

from __future__ import annotations

import cv2
import numpy as np

PALETTE = [
    (56, 56, 255), (151, 157, 255), (31, 112, 255), (29, 178, 255), (49, 210, 207),
    (10, 249, 72), (23, 204, 146), (134, 219, 61), (52, 147, 26), (187, 212, 0),
]  # fmt: skip


def overlay_heatmap(img_bgr: np.ndarray, m: np.ndarray, alpha: float = 0.5, lo: float = 0.0, hi: float = 1.0) -> np.ndarray:
    """Blend a map (any size) as a JET heat-map over a BGR image. ``lo``/``hi`` set the display range."""
    h, w = img_bgr.shape[:2]
    m = cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    m = np.clip((m - lo) / max(hi - lo, 1e-9), 0, 1)
    heat = cv2.applyColorMap((m * 255).astype(np.uint8), cv2.COLORMAP_JET)
    a = (alpha * m)[..., None]  # transparent where the map is ~0
    return np.clip(img_bgr * (1 - a) + heat * a, 0, 255).astype(np.uint8)


def draw_detections(img_bgr: np.ndarray, boxes, scores, classes, names: dict[int, str] | None = None) -> np.ndarray:
    out = img_bgr.copy()
    for b, s, c in zip(boxes, scores, classes):
        col = PALETTE[int(c) % len(PALETTE)]
        x0, y0, x1, y1 = (int(round(v)) for v in b)
        cv2.rectangle(out, (x0, y0), (x1, y1), col, 2)
        label = f"{(names or {}).get(int(c), int(c))} {s:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(out, (x0, max(y0 - th - 4, 0)), (x0 + tw + 2, max(y0, th + 4)), col, -1)
        cv2.putText(out, label, (x0 + 1, max(y0 - 3, th + 1)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def tile(images: list[np.ndarray], titles: list[str], cell: int = 320, cell_h: int | None = None) -> np.ndarray:
    """Row of equally sized, titled panels (``cell`` wide, ``cell_h`` high, default square)."""
    cell_h = cell_h or cell
    panels = []
    for im, t in zip(images, titles):
        im = cv2.resize(im, (cell, cell_h), interpolation=cv2.INTER_NEAREST if im.shape[0] < cell_h else cv2.INTER_AREA)
        bar = np.full((24, cell, 3), 32, np.uint8)
        cv2.putText(bar, t, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        panels.append(np.vstack([bar, im]))
    return np.hstack(panels)
