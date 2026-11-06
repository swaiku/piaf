"""Fine-tune the student (stages `train_student_baseline` and `distill_student`).

Settings in params.yaml. `baseline` trains the student alone with the plain cross-entropy; `distill` adds the teacher's soft labels (outputs/teacher/logits.npz). Same recipe, same seed (classifier.seed), same split: only the loss differs, so the two runs are a fair comparison.
Trains on `train`, reports `valid` after every epoch, keeps the last epoch (the recipe is fixed, nothing is chosen on valid). Writes outputs/<mode>/model.pt and probs.npz (softmax for valid and test, read by eval_classifier). The hyperparameters are tuned separately: tuned values go in params.yaml, `train_student_<mode>`.

Run: uv run dvc repro train_student_baseline distill_student
"""

import json
import sys
import time
from pathlib import Path

import mlflow
import numpy as np
import timm
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torchvision import transforms as T

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from utils.species import CLASSES, load_crops
from utils.tracking import (
    dataset,
    tag_model,
    init_mlflow,
    lineage,
    log_data_stats,
    log_scores,
)

DATA_DIR = ROOT / "data" / "processed" / "species"


def pick_device():
    return "cuda" if torch.cuda.is_available() else "cpu"  # ROCm reports an AMD GPU as cuda


def distillation_loss(logits, y, soft_logits, cfg, alpha):
    """alpha = 0: cross-entropy with label smoothing. Else (1 - alpha) of it plus alpha times the
    temperature-softened KL to the teacher (scaled by T^2 so the gradients keep their size)."""
    hard = F.cross_entropy(logits, y, label_smoothing=cfg["label_smoothing"])
    if alpha == 0:
        return hard
    t = cfg["temperature"]
    soft = F.kl_div(
        F.log_softmax(logits / t, dim=1), F.softmax(soft_logits / t, dim=1), reduction="batchmean"
    )
    return (1 - alpha) * hard + alpha * t**2 * soft


class Crops(torch.utils.data.Dataset):
    def __init__(self, df, tf, soft=None):
        self.files, self.y, self.tf, self.soft = df["crop"].tolist(), df["y"].to_numpy(), tf, soft

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        img = Image.open(DATA_DIR / "crops" / self.files[i]).convert("RGB")
        soft = self.soft[i] if self.soft is not None else np.zeros(len(CLASSES), np.float32)
        return self.tf(img), int(self.y[i]), torch.as_tensor(soft, dtype=torch.float32)


@torch.no_grad()
def predict(model, dl, device):
    model.eval()
    return np.concatenate([model(x.to(device)).softmax(1).cpu().numpy() for x, _, _ in dl])


def teacher_logits(df):
    """The teacher's logits for every crop of df (out-of-fold on train), for distillation."""
    teacher = np.load(ROOT / "outputs" / "teacher" / "logits.npz", allow_pickle=False)
    assert (teacher["crop"] == df["crop"].to_numpy()).all(), "teacher and crops out of sync"
    return teacher["logits"]


def fit(cfg, mode, seed, df, soft, device, on_epoch=None):
    """Train one student on `train` and score `valid` after every epoch.

    `soft`: the teacher's logits for every row of df (used when mode is `distill`).
    Returns the model, its evaluation transform and its softmax on valid after the last epoch.
    `on_epoch(epoch, metrics)` is called after each epoch.
    """
    alpha = cfg["alpha"] if mode == "distill" else 0.0
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = timm.create_model(
        cfg["student"], pretrained=True, num_classes=len(CLASSES), drop_rate=cfg["drop_rate"]
    )
    head = model.get_classifier()
    nn.init.normal_(head.weight, std=cfg["head_init_std"])
    nn.init.zeros_(head.bias)
    model.to(device)

    norm = T.Normalize(model.pretrained_cfg["mean"], model.pretrained_cfg["std"])
    train_tf = T.Compose(
        [
            T.RandomResizedCrop(224, scale=(0.6, 1.0), ratio=(0.9, 1.1)),
            T.RandomHorizontalFlip(),
            T.ColorJitter(0.2, 0.2, 0.2),
            T.ToTensor(),
            norm,
        ]
    )
    eval_tf = T.Compose([T.ToTensor(), norm])
    train, valid = df[df["part"] == "train"], df[df["part"] == "valid"]
    train_soft = soft[(df["part"] == "train").to_numpy()] if alpha else None
    train_dl = torch.utils.data.DataLoader(
        Crops(train, train_tf, train_soft), batch_size=cfg["batch"], shuffle=True, drop_last=True
    )
    valid_dl = torch.utils.data.DataLoader(Crops(valid, eval_tf), batch_size=64)

    head_ids = {id(p) for p in head.parameters()}
    backbone = [p for p in model.parameters() if id(p) not in head_ids]
    opt = torch.optim.AdamW(
        [
            {"params": backbone, "lr": cfg["lr"]},
            {"params": list(head.parameters()), "lr": cfg["lr"]},
        ],
        weight_decay=cfg["weight_decay"],
    )
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=cfg["lr"], total_steps=cfg["epochs"] * len(train_dl), pct_start=0.15
    )
    true = valid["y"].to_numpy()
    for epoch in range(1, cfg["epochs"] + 1):
        head_only = epoch <= cfg["head_epochs"]  # warm up the new head on the frozen backbone
        for p in backbone:
            p.requires_grad = not head_only
        model.train(not head_only)
        running = 0.0
        for x, y, s in train_dl:
            opt.zero_grad()
            loss = distillation_loss(model(x.to(device)), y.to(device), s.to(device), cfg, alpha)
            loss.backward()
            opt.step()
            sched.step()
            running += loss.item()
        probs = predict(model, valid_dl, device)
        if on_epoch:
            on_epoch(
                epoch,
                {
                    "train_loss": running / len(train_dl),
                    "valid_accuracy": accuracy_score(true, probs.argmax(1)),
                    "valid_macro_f1": f1_score(true, probs.argmax(1), average="macro"),
                    "learning_rate": sched.get_last_lr()[0],
                },
            )
    return model, eval_tf, probs


def main(mode):
    params = yaml.safe_load((ROOT / "params.yaml").read_text())
    # the tuned values of this mode go over the shared recipe
    cfg = {**params["train_student"], **params.get(f"train_student_{mode}", {})}
    seed = params["classifier"]["seed"]
    df = load_crops(DATA_DIR / "crops.csv", params["classifier"]["valid_fold"])
    out_dir = ROOT / "outputs" / mode
    out_dir.mkdir(parents=True, exist_ok=True)
    alpha = cfg["alpha"] if mode == "distill" else 0.0
    device = pick_device()
    soft = teacher_logits(df) if alpha else None
    parts = {p: df[df["part"] == p] for p in ("train", "valid", "test")}

    init_mlflow("piaf-classifier")
    with mlflow.start_run(run_name=mode):
        mlflow.set_tags(
            {"stage": mode, **lineage("crop_species"), "device": device, "student": cfg["student"]}
        )
        mlflow.log_params(
            {f"cfg_{k}": v for k, v in cfg.items()}
            | {"alpha": alpha, "seed": seed, "valid_fold": params["classifier"]["valid_fold"]}
            | {"torch": torch.__version__, "timm": timm.__version__}
        )
        log_data_stats(df, CLASSES)
        csv = DATA_DIR / "crops.csv"
        data = {p: dataset(parts[p], f"species_{p}", csv) for p in parts}
        mlflow.log_input(data["train"], context="training")
        mlflow.log_input(data["valid"], context="validation")

        start = time.time()
        model, eval_tf, probs = fit(
            cfg, mode, seed, df, soft, device, on_epoch=lambda e, m: mlflow.log_metrics(m, step=e)
        )
        mlflow.log_metric("train_minutes", (time.time() - start) / 60)
        mlflow.log_param("n_params", sum(p.numel() for p in model.parameters()))

        torch.save(model.state_dict(), out_dir / "model.pt")
        mlflow.log_metric("model_size_mb", (out_dir / "model.pt").stat().st_size / 1e6)
        loaders = {
            p: torch.utils.data.DataLoader(Crops(parts[p], eval_tf), batch_size=64)
            for p in ("train", "test")
        }
        train_probs = predict(model, loaders["train"], device)
        np.savez(
            out_dir / "probs.npz",
            valid=probs,
            valid_y=parts["valid"]["y"].to_numpy(),
            test=predict(model, loaders["test"], device),
            test_y=parts["test"]["y"].to_numpy(),
        )

        # the model is kept in MLflow as a copy, found by its model_id (not an official registry)
        model.cpu().eval()
        info = mlflow.pytorch.log_model(
            model,
            name=mode,
            params={**cfg, "alpha": alpha, "seed": seed},
            input_example=np.zeros((1, 3, 224, 224), np.float32),
        )
        log_scores(
            "train",
            parts["train"]["y"].to_numpy(),
            train_probs,
            CLASSES,
            info.model_id,
            data["train"],
        )
        scores = log_scores(
            "valid", parts["valid"]["y"].to_numpy(), probs, CLASSES, info.model_id, data["valid"]
        )
        out = {
            k: round(v, 4) for k, v in scores.items() if k in ("valid_accuracy", "valid_macro_f1")
        }
        (ROOT / "metrics" / f"train_student_{mode}.json").write_text(
            json.dumps(out, indent=2) + "\n"
        )
        ids = tag_model(
            info,
            {
                **lineage("crop_species"),
                **out,
                "stage": mode,
                "student": cfg["student"],
                "alpha": alpha,
                "seed": seed,
                "valid_fold": params["classifier"]["valid_fold"],
            },
            f"Student {cfg['student']}, {'distilled from the teacher' if alpha else 'trained alone'}, "
            f"{cfg['epochs']} epochs. Input 1x3x224x224, ImageNet normalization outside the model.",
        )
        (out_dir / "model.json").write_text(json.dumps(ids, indent=2) + "\n")
        print(mode, out, ids)


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("baseline", "distill"):
        sys.exit("usage: train_student.py baseline|distill")
    main(sys.argv[1])
