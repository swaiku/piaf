"""Fit the teacher (stage `train_teacher`).

Settings in params.yaml. The teacher is a logistic regression on frozen DINOv2 features of the crops. It writes outputs/teacher/logits.npz: its logits for every crop, in the order of utils.species.load_crops. Train crops get out-of-fold logits (scored by a teacher fitted on the other train folds), so the students learn soft labels that are uncertain where they should be. Valid and test crops are scored by a teacher fitted on all of train. It also writes outputs/teacher/probes.npz, the same out-of-fold probes as affine maps with the train features' mean, so `distill_student` can run the teacher on the augmented views it trains on (ViewTeacher).

Run: uv run dvc repro train_teacher
"""

import json
import sys
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import timm
import torch
import yaml
from PIL import Image
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from utils.device import pick_device
from utils.species import CLASSES, CROP_DIR, load_crops
from utils.tracking import (
    dataset,
    init_mlflow,
    lineage,
    log_data_stats,
    log_scores,
    tag_model,
)

OUT_DIR = ROOT / "outputs" / "teacher"
METRICS_JSON = ROOT / "metrics" / "train_teacher.json"
IMAGENET = (np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225]))


def features(crops, model_name, batch):
    """Pooled DINOv2 features of every crop (224 x 224, ImageNet normalization)."""
    device = pick_device()
    model = AutoModel.from_pretrained(model_name).eval().to(device)
    mean, std = IMAGENET
    out = []
    for start in range(0, len(crops), batch):
        imgs = [Image.open(CROP_DIR / c).convert("RGB") for c in crops[start : start + batch]]
        x = np.stack([(np.asarray(i, dtype=np.float32) / 255 - mean) / std for i in imgs])
        x = torch.from_numpy(x.astype(np.float32)).permute(0, 3, 1, 2).to(device)
        with torch.no_grad():
            out.append(model(pixel_values=x).pooler_output.cpu().numpy())
    return np.concatenate(out)


def probe(c):
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=c))


def oof_probes(x, y, fold, c):
    """One probe per fold, fitted without that fold, as affine maps of the features.

    Returns the fold ids, w (folds x classes x features) and b (folds x classes): the logits of a
    crop of fold ids[i] are x @ w[i].T + b[i], from a probe that never saw it.
    """
    ids, ws, bs = np.unique(fold), [], []
    for f in ids:
        scaler, lr = probe(c).fit(x[fold != f], y[fold != f])
        w = lr.coef_ / scaler.scale_  # StandardScaler then the linear model, folded into one map
        ws.append(w)
        bs.append(lr.intercept_ - w @ scaler.mean_)
    return ids, np.stack(ws).astype(np.float32), np.stack(bs).astype(np.float32)


def teacher_logits(x, y, part, fold, c):
    """The full-train probe, and logits for every crop: out-of-fold on train, from the full fit on valid and test."""
    logits = np.zeros((len(y), len(CLASSES)), dtype=np.float32)
    train = part == "train"
    full = probe(c).fit(x[train], y[train])
    logits[~train] = full.decision_function(x[~train])
    ids, w, b = oof_probes(x[train], y[train], fold[train], c)
    for i, f in enumerate(ids):
        held = train & (fold == f)
        logits[held] = x[held] @ w[i].T + b[i]
    return full, logits


class ViewTeacher:
    """The teacher on the augmented view the student sees (consistent teaching, Beyer et al. 2022).

    DINOv2 runs on the student's batch, then each train crop gets the probe of `oof_probes` that never
    saw it. Called with (x, rows), rows being positions in the train part (train_student.fit). With
    `with_features` it also returns DINOv2's features minus `feat_mean`, for feature distillation:
    centred, so the cosine compares what differs between crops, not DINOv2's common direction.
    """

    def __init__(self, dino, probes, row_folds, student, device, with_features=False):
        ids, w, b, feat_mean = probes
        self.dino, self.device, self.with_features = dino, device, with_features
        t = lambda v: torch.as_tensor(np.asarray(v, dtype=np.float32), device=device)
        self.w, self.b, self.feat_mean = t(w), t(b), t(feat_mean)
        index = {f: i for i, f in enumerate(ids)}
        # App crops were unseen by every probe. Average the affine maps for their augmented views.
        index[-1] = len(ids)
        self.w = torch.cat((self.w, self.w.mean(dim=0, keepdim=True)))
        self.b = torch.cat((self.b, self.b.mean(dim=0, keepdim=True)))
        self.rows_probe = torch.tensor(
            [index[f] for f in row_folds], device=device, dtype=torch.long
        )
        cfg = timm.get_pretrained_cfg(student)
        self.s_mean, self.s_std = t(cfg.mean)[:, None, None], t(cfg.std)[:, None, None]
        self.i_mean, self.i_std = t(IMAGENET[0])[:, None, None], t(IMAGENET[1])[:, None, None]

    @torch.no_grad()
    def __call__(self, x, rows):
        x = (x * self.s_std + self.s_mean - self.i_mean) / self.i_std  # student -> ImageNet norm
        feats = self.dino(pixel_values=x).pooler_output
        k = self.rows_probe[rows.to(self.device)]
        logits = torch.einsum("bf,bcf->bc", feats, self.w[k]) + self.b[k]
        return (logits, feats - self.feat_mean) if self.with_features else logits


def main():
    params = yaml.safe_load((ROOT / "params.yaml").read_text())
    cfg, valid_fold = params["train_teacher"], params["classifier"]["valid_fold"]
    df = load_crops(valid_fold)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    init_mlflow("piaf-classifier")
    with mlflow.start_run(run_name="train_teacher"):
        mlflow.set_tags(
            {"stage": "train_teacher", **lineage("prepare_species_data", "crop_species")}
        )
        mlflow.log_params({f"cfg_{k}": v for k, v in cfg.items()} | {"valid_fold": valid_fold})

        log_data_stats(df, CLASSES)
        csv = CROP_DIR / "metadata.csv"
        data = {p: dataset(df[df["part"] == p], f"species_{p}", csv) for p in ("train", "valid")}
        mlflow.log_input(data["train"], context="training")
        mlflow.log_input(data["valid"], context="validation")

        x = features(df["crop"].tolist(), cfg["model"], cfg["batch"])
        y, part, fold = df["y"].to_numpy(), df["part"].to_numpy(), df["fold"].to_numpy()
        probe_fit, logits = teacher_logits(x, y, part, fold, cfg["C"])
        np.savez(OUT_DIR / "logits.npz", crop=df["crop"].to_numpy().astype(str), logits=logits)
        # the same out-of-fold probes as the logits, for the teacher on augmented views (ViewTeacher)
        train = part == "train"
        ids, w, b = oof_probes(x[train], y[train], fold[train], cfg["C"])
        np.savez(OUT_DIR / "probes.npz", folds=ids, w=w, b=b, feat_mean=x[train].mean(0))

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
                **lineage("prepare_species_data", "crop_species"),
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
