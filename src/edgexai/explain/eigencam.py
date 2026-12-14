"""EigenCAM: first principal component of a layer's activations.

Gradient-free, so it runs on the INT8 ONNX graph exactly as on FP32. It is an *image-level*
map (what the layer responds to most strongly), not a per-detection one; per-detection
maps come from D-RISE (``drise.py``).
"""

from __future__ import annotations

import cv2
import numpy as np


def eigencam_level(act: np.ndarray) -> np.ndarray:
    """(1, C, h, w) or (C, h, w) activations -> (h, w) map in [0, 1]."""
    a = act[0] if act.ndim == 4 else act
    c, h, w = a.shape
    x = a.reshape(c, -1).T.astype(np.float64)  # (hw, C)
    xc = x - x.mean(0, keepdims=True)
    cov = xc.T @ xc
    _, vecs = np.linalg.eigh(cov)
    proj = xc @ vecs[:, -1]
    # sign of an eigenvector is arbitrary: orient it so it correlates with total activation
    if np.corrcoef(proj, x.sum(1))[0, 1] < 0:
        proj = -proj
    cam = np.maximum(proj, 0).reshape(h, w)
    rng = cam.max() - cam.min()
    return ((cam - cam.min()) / rng if rng > 0 else np.zeros_like(cam)).astype(np.float32)


def eigencam(acts: list[np.ndarray], size: tuple[int, int], levels=(0,), valid: np.ndarray | None = None) -> np.ndarray:
    """Combine chosen pyramid levels (0=P3 stride 8, 1=P4, 2=P5) into one (H, W) map in [0, 1]."""
    h, w = size
    cams = [cv2.resize(eigencam_level(acts[i]), (w, h), interpolation=cv2.INTER_LINEAR) for i in levels]
    cam = np.mean(cams, 0)
    if valid is not None:
        cam = cam * valid
    rng = cam.max() - cam.min()
    return ((cam - cam.min()) / rng if rng > 0 else cam).astype(np.float32)
