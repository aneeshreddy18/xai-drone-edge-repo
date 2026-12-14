"""Export a trained .pt checkpoint to a static-shape FP32 ONNX model.

    python -m edgexai.export --weights runs/visdrone_yolov8n/weights/best.pt --out models/yolov8n_visdrone_fp32.onnx

Static batch 1 / fixed imgsz is deliberate: it is what edge runtimes want and it keeps
the FP32 and INT8 graphs structurally identical for the explanation comparison.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def export_onnx(weights: str, out: str, imgsz: int = 640, opset: int = 17, simplify: bool = True) -> Path:
    from ultralytics import YOLO

    model = YOLO(weights)
    produced = model.export(format="onnx", imgsz=imgsz, opset=opset, simplify=simplify, dynamic=False, batch=1)
    out_p = Path(out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(produced, out_p)
    return out_p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", default="models/fp32.onnx")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--no-simplify", action="store_true")
    a = ap.parse_args()
    p = export_onnx(a.weights, a.out, a.imgsz, a.opset, not a.no_simplify)
    print(f"wrote {p} ({p.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
