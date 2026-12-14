"""Benchmark FP32 vs INT8 ONNX models: size, latency, accuracy, and fidelity to FP32.

    python -m edgexai.benchmark --fp32 models/fp32.onnx --int8 models/int8.onnx \
        --data data/visdrone/visdrone.yaml --threads 1 4

Reports, per model:
  size_mb        file size on disk
  latency        median / p95 per-image time at each thread count, inference-only and
                 end-to-end (letterbox + inference + NMS)
  mAP            Ultralytics validator run on the ONNX file itself (same code path for both)
  fidelity       detection F1 of the INT8 model measured against FP32 detections - a label-free
                 check that is useful before you trust the mAP number
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from .detector import OnnxDetector, match_detections


def _images(folder: str, n: int) -> list[np.ndarray]:
    files = sorted(p for ext in ("*.jpg", "*.png") for p in Path(folder).glob(ext))[:n]
    imgs = [cv2.imread(str(f)) for f in files]
    return [i for i in imgs if i is not None]


def latency(model: str, imgs: list[np.ndarray], threads: int | None, runs: int, warmup: int = 10) -> dict:
    det = OnnxDetector(model, threads=threads)
    prepared = [det.prepare(im) for im in imgs]
    for i in range(warmup):
        det.forward(prepared[i % len(prepared)][0])
    infer, e2e = [], []
    for i in range(runs):
        blob = prepared[i % len(prepared)][0]
        t = time.perf_counter()
        det.forward(blob)
        infer.append((time.perf_counter() - t) * 1e3)
        t = time.perf_counter()
        det.predict(imgs[i % len(imgs)])
        e2e.append((time.perf_counter() - t) * 1e3)
    q = lambda v, p: float(np.percentile(v, p))  # noqa: E731
    return {
        "infer_ms_median": q(infer, 50), "infer_ms_p95": q(infer, 95),
        "e2e_ms_median": q(e2e, 50), "e2e_ms_p95": q(e2e, 95),
        "fps_e2e": 1000.0 / q(e2e, 50),
    }  # fmt: skip


def accuracy(model: str, data: str, imgsz: int, max_images: int = 0) -> dict:
    from ultralytics import YOLO

    if max_images:  # evaluate on the first N val images via a temporary list file
        import yaml

        cfg = yaml.safe_load(Path(data).read_text())
        root = Path(cfg["path"])
        files = sorted((root / cfg["val"]).glob("*.jpg"))[:max_images]
        lst = root / "val_subset.txt"
        lst.write_text("\n".join(str(f.resolve()) for f in files))
        cfg["val"] = lst.name
        tmp = root / "visdrone_subset.yaml"
        tmp.write_text(yaml.safe_dump(cfg))
        data = str(tmp)
    m = YOLO(model, task="detect")
    r = m.val(data=data, imgsz=imgsz, batch=1, device="cpu", plots=False, verbose=False, workers=0)
    return {
        "mAP50": float(r.box.map50), "mAP50_95": float(r.box.map),
        "precision": float(r.box.mp), "recall": float(r.box.mr),
    }  # fmt: skip


def fidelity(fp32: str, other: str, imgs: list[np.ndarray], conf: float = 0.3) -> dict:
    a, b = OnnxDetector(fp32), OnnxDetector(other)
    tp = fn = fp = 0
    for im in imgs:
        da, _, _ = a.predict(im, conf=conf)
        db, _, _ = b.predict(im, conf=conf)
        mt = match_detections(da.boxes, da.classes, db.boxes, db.classes)
        tp += int((mt >= 0).sum())
        fn += int((mt < 0).sum())
        fp += len(db) - int((mt >= 0).sum())
    return {"f1_vs_fp32": 2 * tp / max(2 * tp + fn + fp, 1), "tp": tp, "fn": fn, "fp": fp}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fp32", required=True)
    ap.add_argument("--int8", required=True)
    ap.add_argument("--data", default="data/visdrone/visdrone.yaml")
    ap.add_argument("--images", default=None, help="folder for latency/fidelity (default: val split of --data)")
    ap.add_argument("--n-images", type=int, default=50)
    ap.add_argument("--runs", type=int, default=100)
    ap.add_argument("--threads", type=int, nargs="+", default=sorted({1, os.cpu_count() or 1}))
    ap.add_argument("--max-val-images", type=int, default=0, help="limit mAP evaluation to the first N val images (0=all)")
    ap.add_argument("--skip-map", action="store_true")
    ap.add_argument("--out", default="results/benchmark.json")
    ap.add_argument("--mlflow", action="store_true", help="also log to MLflow (sqlite:///mlflow.db)")
    a = ap.parse_args()

    if a.images is None:
        import yaml

        cfg = yaml.safe_load(Path(a.data).read_text())
        a.images = str(Path(cfg["path"]) / cfg["val"])
    imgs = _images(a.images, a.n_images)
    if not imgs:
        raise SystemExit(f"no images in {a.images}")
    size = OnnxDetector(a.fp32).size[0]

    res: dict = {
        "env": {"cpu": platform.processor() or platform.machine(), "cores": os.cpu_count(), "ort": ort.__version__,
                "n_latency_images": len(imgs), "runs": a.runs, "imgsz": size},
    }  # fmt: skip
    for tag, path in (("fp32", a.fp32), ("int8", a.int8)):
        r = {"size_mb": Path(path).stat().st_size / 1e6, "latency": {}}
        for t in a.threads:
            r["latency"][f"threads_{t}"] = latency(path, imgs, t, a.runs)
            print(f"[{tag}] {t} thread(s): {r['latency'][f'threads_{t}']}")
        if not a.skip_map:
            r["accuracy"] = accuracy(path, a.data, size, a.max_val_images)
            print(f"[{tag}] accuracy: {r['accuracy']}")
        res[tag] = r
    res["int8"]["fidelity"] = fidelity(a.fp32, a.int8, imgs)
    print("[int8] fidelity:", res["int8"]["fidelity"])

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    out.with_suffix(".md").write_text(to_markdown(res))
    print(f"wrote {out}")

    if a.mlflow:
        import mlflow

        mlflow.set_tracking_uri("sqlite:///mlflow.db")
        mlflow.set_experiment("drone-xai-edge")
        with mlflow.start_run(run_name="benchmark"):
            for tag in ("fp32", "int8"):
                mlflow.log_metric(f"{tag}_size_mb", res[tag]["size_mb"])
                for k, v in res[tag].get("accuracy", {}).items():
                    mlflow.log_metric(f"{tag}_{k}", v)
                for tk, lat in res[tag]["latency"].items():
                    mlflow.log_metric(f"{tag}_{tk}_e2e_ms", lat["e2e_ms_median"])
            mlflow.log_metric("int8_f1_vs_fp32", res["int8"]["fidelity"]["f1_vs_fp32"])
            mlflow.log_artifact(str(out))


def to_markdown(res: dict) -> str:
    rows = ["| Model | Size (MB) | mAP50 | mAP50-95 | " + " | ".join(f"e2e ms @{k.split('_')[1]}T" for k in res["fp32"]["latency"]) + " |",
            "|---|---|---|---|" + "---|" * len(res["fp32"]["latency"])]  # fmt: skip
    for tag, name in (("fp32", "FP32"), ("int8", "INT8")):
        r = res[tag]
        acc = r.get("accuracy", {})
        lat = " | ".join(f"{v['e2e_ms_median']:.1f} ({v['fps_e2e']:.0f} FPS)" for v in r["latency"].values())
        rows.append(f"| {name} | {r['size_mb']:.2f} | {acc.get('mAP50', float('nan')):.3f} | {acc.get('mAP50_95', float('nan')):.3f} | {lat} |")
    f = res["int8"]["fidelity"]
    rows.append(f"\nINT8 detection F1 against FP32 detections: **{f['f1_vs_fp32']:.3f}** (tp {f['tp']}, fn {f['fn']}, fp {f['fp']}).")
    return "\n".join(rows) + "\n"


if __name__ == "__main__":
    main()
