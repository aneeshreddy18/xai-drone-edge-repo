"""Fine-tune YOLOv8n on VisDrone and log the baseline to MLflow.

    python -m edgexai.train --data data/visdrone/visdrone.yaml --epochs 40 --imgsz 640

Runs on CPU too (slowly); on a Colab T4 a 2000-image subset at 640px is ~30-40 minutes.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/visdrone/visdrone.yaml")
    ap.add_argument("--model", default="yolov8n.pt", help="pretrained checkpoint to fine-tune")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default=None, help="'0' for first GPU, 'cpu', or leave unset for auto")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--project", default="runs")
    ap.add_argument("--name", default="visdrone_yolov8n")
    ap.add_argument("--experiment", default="drone-xai-edge")
    ap.add_argument("--tracking-uri", default=None, help="MLflow URI (default: sqlite:///mlflow.db)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-best", default="models/best.pt", help="copy of the best checkpoint at a predictable path")
    a = ap.parse_args()

    import mlflow
    from ultralytics import YOLO, settings

    settings.update({"mlflow": False})  # we log explicitly below, avoid a duplicate run
    mlflow.set_tracking_uri(a.tracking_uri or "sqlite:///mlflow.db")  # file store is deprecated in MLflow 3
    mlflow.set_experiment(a.experiment)

    model = YOLO(a.model)
    with mlflow.start_run(run_name=a.name) as run:
        mlflow.log_params({k: v for k, v in vars(a).items() if k not in ("tracking_uri",)})
        results = model.train(
            data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device,
            workers=a.workers, project=str(Path(a.project).resolve()), name=a.name, seed=a.seed, exist_ok=True,
            plots=True, verbose=False,
        )  # fmt: skip
        m = results.results_dict
        mlflow.log_metrics({
            "val_mAP50": float(m.get("metrics/mAP50(B)", 0)),
            "val_mAP50_95": float(m.get("metrics/mAP50-95(B)", 0)),
            "val_precision": float(m.get("metrics/precision(B)", 0)),
            "val_recall": float(m.get("metrics/recall(B)", 0)),
        })  # fmt: skip
        best = Path(results.save_dir) / "weights" / "best.pt"
        if best.exists():
            mlflow.log_artifact(str(best))
            Path(a.save_best).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(best, a.save_best)
        mlflow.log_artifacts(str(results.save_dir), artifact_path="train_run")
        print(f"\nbest weights: {best}\ncopied to:    {a.save_best}\nMLflow run: {run.info.run_id} (mlflow ui --backend-store-uri sqlite:///mlflow.db)")


if __name__ == "__main__":
    main()
