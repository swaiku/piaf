"""Choose the detector's confidence threshold (stage `choose_threshold`).

The rule: the lowest mean absolute counting error per photo, over the RoverPi `valid` photos (human boxes) and the classifier's valid fold of iNaturalist photos (counted by hand, data/curation/detection_fold0_counts.csv) together. The detector saw neither. Ties go to more exact counts, then to the higher threshold. The frozen test sets play no part.

Writes outputs/detector/model.json, which the crops, the evaluation, the export and the release read, so changing the threshold needs no retraining.

Count the photos first: uv run marimo run notebooks/1_data_preparation/6_p1_count_fold0.py
Run: uv run dvc repro choose_threshold
"""

import json
import os
import sys
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import yaml
from train_detector import EXPERIMENT, ROOT, lineage, pick_device, predict_split

sys.path.insert(0, str(ROOT / "src"))
from metrics.counting import count_metrics

MODEL_DIR = ROOT / "outputs" / "detector"
INAT_DIR = ROOT / "data" / "raw" / "inat"
SPECIES_SPLIT_CSV = ROOT / "data" / "processed" / "species" / "split.csv"
COUNTS_CSV = ROOT / "data" / "curation" / "detection_fold0_counts.csv"
METRICS_JSON = ROOT / "metrics" / "choose_threshold.json"


def hand_counts(files, counts_csv):
    """{file: birds counted by hand}, without the photos ticked `unsure`.

    Stops if a photo has neither a count nor `unsure`: a threshold chosen on the photos
    counted so far would depend on which ones they are.
    """
    if not Path(counts_csv).exists():
        sys.exit(f"{counts_csv} is missing: count the photos first (see {__file__})")
    table = pd.read_csv(counts_csv).set_index("file")
    table = table.reindex(files)
    unsure = table["unsure"].eq(True)
    missing = table.index[table["count"].isna() & ~unsure]
    if len(missing):
        sys.exit(f"{len(missing)} photos are not counted yet, for example {missing[0]}")
    return {f: int(n) for f, n in table.loc[~unsure, "count"].items()}


def sweep(true_counts, scores, thresholds=None):
    """Counting metrics at each threshold. `scores`: the box confidences of each photo."""
    if thresholds is None:
        thresholds = np.round(np.arange(0.05, 0.96, 0.05), 2)
    return [
        {
            "conf_threshold": float(t),
            **count_metrics(true_counts, [sum(s >= t for s in photo) for photo in scores]),
        }
        for t in thresholds
    ]


def choose_threshold(rows):
    """Lowest counting error; ties go to more exact counts, then the higher threshold."""
    return min(rows, key=lambda r: (r["count_mae"], -r["count_exact"], -r["conf_threshold"]))


def rounded(row):
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}


def main():
    from ultralytics import YOLO

    valid_fold = yaml.safe_load((ROOT / "params.yaml").read_text())["classifier"]["valid_fold"]
    species = pd.read_csv(SPECIES_SPLIT_CSV)
    fold = species[(species["split"] == "train") & (species["fold"] == valid_fold)]
    # before loading the model: fail fast when the counts are not there
    counts = hand_counts(fold["file"].tolist(), COUNTS_CSV)

    info = json.loads((MODEL_DIR / "train.json").read_text())
    model, device = YOLO(str(MODEL_DIR / "best.pt")), pick_device()
    rover = predict_split(model, "valid", info["imgsz"], device)
    inat = []
    for file in counts:
        res = model.predict(
            INAT_DIR / file, imgsz=info["imgsz"], conf=0.01, device=device, verbose=False
        )
        inat.append(res[0].boxes.conf.tolist())

    parts = {
        "roverpi_valid": ([len(i["true_boxes"]) for i in rover], [i["pred_scores"] for i in rover]),
        "inat_fold": (list(counts.values()), inat),
    }
    true_counts = [n for true, _ in parts.values() for n in true]
    scores = [s for _, photos in parts.values() for s in photos]
    rows = sweep(true_counts, scores)
    chosen = choose_threshold(rows)
    threshold = chosen["conf_threshold"]

    (MODEL_DIR / "model.json").write_text(
        json.dumps({**info, "conf_threshold": threshold}, indent=2) + "\n"
    )
    (MODEL_DIR / "threshold_sweep_valid.json").write_text(json.dumps(rows, indent=2) + "\n")
    report = {
        "conf_threshold": threshold,
        "all": {"n_images": len(true_counts), **rounded(chosen)},
        "unsure_photos": len(fold) - len(counts),
    } | {
        name: {"n_images": len(true), **rounded(sweep(true, photos, [threshold])[0])}
        for name, (true, photos) in parts.items()
    }
    METRICS_JSON.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))

    # its own run, like eval_detector: the training run may live in another machine's mlflow.db
    os.environ.setdefault("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}")
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name="choose_threshold"):
        mlflow.set_tags(
            {"stage": "choose_threshold", "train_run_id": info["mlflow_run_id"], **lineage()}
        )
        mlflow.log_metrics({f"valid_{k}": v for k, v in chosen.items()})
        mlflow.log_artifact(str(MODEL_DIR / "model.json"))
        mlflow.log_artifact(str(MODEL_DIR / "threshold_sweep_valid.json"))


if __name__ == "__main__":
    main()
