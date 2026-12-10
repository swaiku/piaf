"""Score the detector on the frozen test set (stage `eval_detector`).

Uses the model and the threshold chosen by choose_threshold, and never tunes anything on `test`. Reports the counting and box metrics overall, per number of pigeons (1, 2-4, 5+), and for a baseline that always answers 1. Writes metrics/eval_detector.json and outputs/eval_detector/per_image.csv, and logs an MLflow run.

Run: uv run dvc repro eval_detector
"""

import json
import os
from pathlib import Path

import mlflow
import pandas as pd
from train_detector import EXPERIMENT, ROOT, evaluate, lineage, pick_device, predict_split
from ultralytics import YOLO

MODEL_DIR = ROOT / "outputs" / "detector"
OUT_DIR = ROOT / "outputs" / "eval_detector"
METRICS_JSON = ROOT / "metrics" / "eval_detector.json"
DETECTION_META = ROOT / "data" / "processed" / "detection" / "metadata.csv"


def rounded(metrics):
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()}


def always_one(images):
    """Baseline: one box per image, wherever it is. Only its count is meaningful."""
    return [{**img, "pred_boxes": [[0, 0, 1, 1]], "pred_scores": [1.0]} for img in images]


def report(images, bins, threshold):
    out = {"all": rounded(evaluate(images, threshold))}
    for b in sorted(set(bins.values())):
        subset = [img for img in images if bins[Path(img["file"]).stem] == b]
        out[f"count_{b}"] = rounded(evaluate(subset, threshold))
    base = evaluate(always_one(images), 0.5)
    out["baseline_always_1"] = {k: round(base[k], 4) for k in ("count_mae", "count_exact")}
    return out


def main():
    info = json.loads((MODEL_DIR / "model.json").read_text())
    threshold, device = info["conf_threshold"], pick_device()
    model = YOLO(str(MODEL_DIR / "best.pt"))
    test = predict_split(model, "test", info["imgsz"], device)

    meta = pd.read_csv(DETECTION_META)
    bins = dict(zip(meta["source"], meta["count_bin"]))
    result = {"conf_threshold": threshold, "test": report(test, bins, threshold)}

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "source": [Path(i["file"]).stem for i in test],
            "true_count": [len(i["true_boxes"]) for i in test],
            "pred_count": [sum(s >= threshold for s in i["pred_scores"]) for i in test],
        }
    ).to_csv(OUT_DIR / "per_image.csv", index=False)
    METRICS_JSON.parent.mkdir(parents=True, exist_ok=True)
    METRICS_JSON.write_text(json.dumps(result, indent=2) + "\n")

    os.environ.setdefault("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}")
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name="eval_detector"):
        mlflow.set_tags(
            {"stage": "eval_detector", "train_run_id": info["mlflow_run_id"], **lineage()}
        )
        mlflow.log_param("conf_threshold", threshold)
        mlflow.log_metrics(
            {
                # MLflow names cannot contain "+": the "5+" group is logged as "5plus"
                f"test_{group.replace('+', 'plus')}_{k}": v
                for group, metrics in result["test"].items()
                for k, v in metrics.items()
                if isinstance(v, (int, float))
            }
        )
        mlflow.log_artifact(str(OUT_DIR / "per_image.csv"))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
