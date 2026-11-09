"""Fine-tune the pigeon detector (stage `train_detector`).

Settings in params.yaml. Fine-tunes a pretrained YOLO model on data/processed/detection/, then picks the confidence threshold with the lowest counting error on `valid`. Writes the model and its threshold to outputs/detector/ and the scores to metrics/train_detector.json, and logs an MLflow run.

Run: uv run dvc repro train_detector
"""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import mlflow
import numpy as np
import torch
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from metrics.counting import evaluate, evaluate_thresholds

DATA_DIR = ROOT / "data" / "processed" / "detection"
OUT_DIR = ROOT / "outputs" / "detector"
METRICS_JSON = ROOT / "metrics" / "train_detector.json"
EXPERIMENT = "piaf-detector"


def pick_device():
    if torch.cuda.is_available():  # also AMD GPUs on ROCm
        return 0
    if torch.backends.mps.is_available():  # Apple GPU
        return "mps"
    return "cpu"


def read_labels(label_file, width, height):
    """YOLO label lines (`class cx cy w h`, normalized) to pixel boxes [x0, y0, x1, y1]."""
    boxes = []
    for line in Path(label_file).read_text().split("\n"):
        if line.strip():
            _, cx, cy, w, h = map(float, line.split())
            x0, y0 = (cx - w / 2) * width, (cy - h / 2) * height
            boxes.append([x0, y0, x0 + w * width, y0 + h * height])
    return boxes


def predict_split(model, split, imgsz, device, min_conf=0.01):
    """Predictions and true boxes for every image of a split, in counting.evaluate format.

    Keeps every box above `min_conf`, so thresholds can be swept afterwards.
    """
    images = []
    for img_file in sorted((DATA_DIR / "images" / split).glob("*.jpg")):
        width, height = Image.open(img_file).size
        res = model.predict(img_file, imgsz=imgsz, conf=min_conf, device=device, verbose=False)
        boxes = res[0].boxes
        images.append(
            {
                "file": img_file.name,
                "true_boxes": read_labels(
                    DATA_DIR / "labels" / split / f"{img_file.stem}.txt", width, height
                ),
                "pred_boxes": boxes.xyxy.cpu().numpy().tolist(),
                "pred_scores": boxes.conf.cpu().numpy().tolist(),
            }
        )
    return images


def choose_threshold(rows):
    """Lowest counting error; ties go to more exact counts, then the higher threshold."""
    return min(rows, key=lambda r: (r["count_mae"], -r["count_exact"], -r["conf_threshold"]))


def lineage():
    """Git commit and DVC data version, to trace a model back to its code and data."""

    def git(*args):
        out = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False)
        return out.stdout.strip()

    # only the files that change a run: dvc repro rewrites dvc.lock and metrics/ as it goes
    code = ["src", "params.yaml", "dvc.yaml", "pyproject.toml", "uv.lock"]
    commit, dirty = git("rev-parse", "HEAD"), bool(git("status", "--porcelain", "--", *code))
    lock = yaml.safe_load((ROOT / "dvc.lock").read_text())["stages"]["prepare_detection_data"]
    data = {Path(o["path"]).name: o["md5"] for o in lock["outs"]}
    return {
        "git_commit": commit,
        "git_dirty": str(dirty),
        "data_images_md5": data.get("images", ""),
        "data_labels_md5": data.get("labels", ""),
    }


def main():
    from ultralytics import YOLO

    cfg = yaml.safe_load((ROOT / "params.yaml").read_text())["train_detector"]
    device = pick_device()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # the Ultralytics MLflow callback logs into the run opened here, and leaves it open
    os.environ.setdefault("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}")
    os.environ["MLFLOW_EXPERIMENT_NAME"] = EXPERIMENT
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    mlflow.set_experiment(EXPERIMENT)

    with mlflow.start_run(run_name="train_detector") as run:
        mlflow.set_tags({"stage": "train_detector", **lineage(), "device": str(device)})
        mlflow.log_params({f"cfg_{k}": v for k, v in cfg.items()})

        # pretrained weights are downloaded once into outputs/pretrained/ (ignored by Git)
        weights = ROOT / "outputs" / "pretrained" / cfg["model"]
        weights.parent.mkdir(parents=True, exist_ok=True)
        model = YOLO(str(weights))
        start = time.time()
        model.train(
            data=str(DATA_DIR / "data.yaml"),  # absolute: Ultralytics resolves splits next to it
            imgsz=cfg["imgsz"],
            epochs=cfg["epochs"],
            patience=cfg["patience"],
            batch=cfg["batch"],
            seed=cfg["seed"],
            deterministic=True,
            device=device,
            project=str(OUT_DIR),
            name="run",
            exist_ok=True,
            verbose=False,
        )
        minutes = (time.time() - start) / 60

        best = OUT_DIR / "run" / "weights" / "best.pt"
        shutil.copyfile(best, OUT_DIR / "best.pt")
        model = YOLO(str(OUT_DIR / "best.pt"))
        valid = predict_split(model, "valid", cfg["imgsz"], device)
        rows = evaluate_thresholds(valid)
        chosen = choose_threshold(rows)
        threshold = chosen["conf_threshold"]

        info = {
            "base_model": cfg["model"],
            "imgsz": cfg["imgsz"],
            "conf_threshold": threshold,
            "mlflow_run_id": run.info.run_id,
        }
        (OUT_DIR / "model.json").write_text(json.dumps(info, indent=2) + "\n")
        (OUT_DIR / "threshold_sweep_valid.json").write_text(json.dumps(rows, indent=2) + "\n")

        report = {
            "conf_threshold": threshold,
            "train_minutes": round(minutes, 1),
            "device": str(device),
            "valid": {k: round(v, 4) if isinstance(v, float) else v for k, v in chosen.items()},
            # at a common default, to show what choosing the threshold changes
            "valid_at_0.25": {
                k: round(v, 4) if isinstance(v, float) else v
                for k, v in evaluate(valid, conf_threshold=0.25).items()
            },
        }
        mlflow.log_metrics(
            {
                f"valid_{k}": v
                for k, v in chosen.items()
                if isinstance(v, (int, float)) and not isinstance(v, bool)
            }
        )
        mlflow.log_metric("train_minutes", minutes)
        mlflow.log_artifact(str(OUT_DIR / "model.json"))
        mlflow.log_artifact(str(OUT_DIR / "threshold_sweep_valid.json"))

    METRICS_JSON.parent.mkdir(parents=True, exist_ok=True)
    METRICS_JSON.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    print(f"model: {OUT_DIR / 'best.pt'}  (threshold {threshold}, {np.round(minutes, 1)} min)")


if __name__ == "__main__":
    main()
