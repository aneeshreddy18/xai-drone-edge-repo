"""Integration tests. Need real ONNX files:

    EDGEXAI_FP32=models/fp32.onnx EDGEXAI_INT8=models/int8.onnx EDGEXAI_IMAGE=some.jpg pytest tests/test_models.py
"""

import os
from pathlib import Path

import cv2
import numpy as np
import pytest

FP32, INT8, IMG = (os.getenv(k) for k in ("EDGEXAI_FP32", "EDGEXAI_INT8", "EDGEXAI_IMAGE"))
pytestmark = pytest.mark.skipif(not (FP32 and INT8 and IMG and Path(FP32).exists() and Path(INT8).exists()), reason="set EDGEXAI_FP32/INT8/IMAGE to run")


@pytest.fixture(scope="module")
def img():
    return cv2.imread(IMG)


def test_explain_graph_is_a_drop_in_replacement(img):
    from edgexai.detector import OnnxDetector
    from edgexai.explain.graph import ensure_explain_model

    for path in (FP32, INT8):
        plain, ex = OnnxDetector(path), OnnxDetector(ensure_explain_model(path))
        blob = plain.prepare(img)[0]
        outs = ex.run(blob)
        assert len(outs) == 4  # detections + P3/P4/P5
        np.testing.assert_allclose(outs[0], plain.forward(blob), atol=1e-4)
        assert [o.shape[-1] for o in outs[1:]] == [80, 40, 20]  # strides 8/16/32 at 640


def test_int8_model_still_detects_and_keeps_class_names(img):
    from edgexai.detector import OnnxDetector

    f, q = OnnxDetector(FP32), OnnxDetector(INT8)
    assert f.names == q.names and len(f.names) > 0
    assert len(q.predict(img, conf=0.3)[0]) > 0, "INT8 model detects nothing - check the decode tail is excluded from quantisation"


def test_api_endpoints(img, monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.setenv("FP32_MODEL", FP32)
    monkeypatch.setenv("INT8_MODEL", INT8)
    monkeypatch.setenv("ENABLE_DEMO", "0")
    from edgexai.explain.graph import ensure_explain_model

    ensure_explain_model(FP32), ensure_explain_model(INT8)
    from edgexai.serve import api

    api.engines.cache_clear()
    c = TestClient(api.app)
    assert c.get("/health").json()["models"] == ["fp32", "int8"]
    png = cv2.imencode(".png", img)[1].tobytes()
    r = c.post("/detect?model=int8&explain=true&image=true", files={"file": ("a.png", png, "image/png")})
    assert r.status_code == 200 and r.json()["n"] > 0 and "overlay_png_base64" in r.json()
    r = c.post("/compare", files={"file": ("a.png", png, "image/png")})
    assert r.status_code == 200 and -1 <= r.json()["eigencam_agreement"]["spearman"] <= 1
    assert c.post("/detect", files={"file": ("a.png", b"not an image", "image/png")}).status_code == 400
    assert c.post("/detect?model=nope", files={"file": ("a.png", png, "image/png")}).status_code == 422
