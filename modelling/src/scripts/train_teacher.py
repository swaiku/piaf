"""Fit the teacher (stage `train_teacher`).

Settings in params.yaml. The teacher is a logistic regression on frozen DINOv2 features of the crops. It writes outputs/teacher/logits.npz: its logits for every crop, in the order of utils.species.load_crops. Train crops get out-of-fold logits (scored by a teacher fitted on the other train folds), so the students learn soft labels that are uncertain where they should be. Valid and test crops are scored by a teacher fitted on all of train.

Run: uv run dvc repro train_teacher
"""

import json
import sys
from pathlib import Path

import mlflow
import numpy as np
import torch
import yaml
import mlflow.sklearn
from scipy.special import softmax
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from utils.species import CLASSES, load_crops
from utils.tracking import (
    dataset,
    init_mlflow,
    lineage,
    log_data_stats,
    tag_model,
    log_scores,
)

DATA_DIR = ROOT / "data" / "processed" / "species"
OUT_DIR = ROOT / "outputs" / "teacher"
METRICS_JSON = ROOT / "metrics" / "train_teacher.json"
IMAGENET = (np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225]))


def pick_device():
    return "cuda" if torch.cuda.is_available() else "cpu"  # ROCm reports an AMD GPU as cuda


def features(crops, model_name, batch):
    """Pooled DINOv2 features of every crop (224 x 224, ImageNet normalization)."""
    device = pick_device()
    model = AutoModel.from_pretrained(model_name).eval().to(device)
    mean, std = IMAGENET
    out = []
    for start in range(0, len(crops), batch):
        imgs = [
            Image.open(DATA_DIR / "crops" / c).convert("RGB") for c in crops[start : start + batch]
        ]
        x = np.stack([(np.asarray(i, dtype=np.float32) / 255 - mean) / std for i in imgs])
        x = torch.from_numpy(x.astype(np.float32)).permute(0, 3, 1, 2).to(device)
        with torch.no_grad():
            out.append(model(pixel_values=x).pooler_output.cpu().numpy())
    return np.concatenate(out)


def probe(c):
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=c))


def teacher_logits(x, y, part, fold, c):
    """The full-train probe, and logits for every crop: out-of-fold on train, from the full fit on valid and test."""
    logits = np.zeros((len(y), 4), dtype=np.float32)
    train = part == "train"
    full = probe(c).fit(x[train], y[train])
    logits[~train] = full.decision_function(x[~train])
    for f in np.unique(fold[train]):
        fit, held = train & (fold != f), train & (fold == f)
        logits[held] = probe(c).fit(x[fit], y[fit]).decision_function(x[held])
    return full, logits


def main():
    params = yaml.safe_load((ROOT / "params.yaml").read_text())
    cfg, valid_fold = params["train_teacher"], params["classifier"]["valid_fold"]
    df = load_crops(DATA_DIR / "crops.csv", valid_fold)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    init_mlflow("piaf-classifier")
    with mlflow.start_run(run_name="train_teacher"):
        mlflow.set_tags({"stage": "train_teacher", **lineage("crop_species")})
        mlflow.log_params({f"cfg_{k}": v for k, v in cfg.items()} | {"valid_fold": valid_fold})

        log_data_stats(df, CLASSES)
        csv = DATA_DIR / "crops.csv"
        data = {p: dataset(df[df["part"] == p], f"species_{p}", csv) for p in ("train", "valid")}
        mlflow.log_input(data["train"], context="training")
        mlflow.log_input(data["valid"], context="validation")

        x = features(df["crop"].tolist(), cfg["model"], cfg["batch"])
        y, part, fold = df["y"].to_numpy(), df["part"].to_numpy(), df["fold"].to_numpy()
        probe_fit, logits = teacher_logits(x, y, part, fold, cfg["C"])
        np.savez(OUT_DIR / "logits.npz", crop=df["crop"].to_numpy().astype(str), logits=logits)

        # the logged model takes DINOv2 features (768 numbers per crop), not images
        info = mlflow.sklearn.log_model(
            probe_fit,
            name="teacher",
            params={**cfg, "valid_fold": valid_fold},
            input_example=x[:2],
        )

        # only valid here: the test set is read once, by eval_classifier
        valid = part == "valid"
        # out-of-fold on train: honest scores of what the students are taught
        log_scores(
            "train_oof", y[part == "train"], softmax(logits[part == "train"], axis=1), CLASSES
        )
        scores = log_scores(
            "valid",
            y[valid],
            softmax(logits[valid], axis=1),
            CLASSES,
            info.model_id,
            data["valid"],
        )
        out = {
            k: round(v, 4) for k, v in scores.items() if k in ("valid_accuracy", "valid_macro_f1")
        }
        METRICS_JSON.write_text(json.dumps(out, indent=2) + "\n")
        ids = tag_model(
            info,
            {
                **lineage("crop_species"),
                **out,
                "stage": "train_teacher",
                "valid_fold": valid_fold,
                "input": "DINOv2 features",
            },
            f"Teacher: logistic regression (C={cfg['C']}) on frozen {cfg['model']} features. "
            "Takes features, not images. Not shipped.",
        )
        (OUT_DIR / "model.json").write_text(json.dumps(ids, indent=2) + "\n")
        print(out, ids)


if __name__ == "__main__":
    main()
