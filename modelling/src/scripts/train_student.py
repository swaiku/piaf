"""Fine-tune the student (stages `train_student_baseline` and `distill_student`).

Settings in params.yaml, `train_student.<mode>`. `baseline` trains the student alone with the plain cross-entropy; `distill` adds the teacher's soft labels (outputs/teacher/logits.npz). The recipes start identical, so the two runs differ only by the loss.
Trains on `train`, reports `valid` after every epoch and keeps the last epoch (the recipe is fixed, nothing is chosen on valid). Writes outputs/<mode>/model.pt, probs.npz (softmax for valid and test, read by eval_classifier) and model.json (the id of the MLflow logged model).

Run: uv run dvc repro train_student_baseline distill_student
"""

import json
import sys
import time
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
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

STAGES = {"baseline": "train_student_baseline", "distill": "distill_student"}  # in dvc.yaml
LINEAGE = {  # the stages whose data each mode trains on
    "baseline": ("prepare_species_data", "crop_species"),
    "distill": ("prepare_species_data", "crop_species", "label_app_photos"),
}
APP_CROP_DIR = ROOT / "data" / "interim" / "app_crops"  # stage label_app_photos


def distillation_loss(logits, y, soft_logits, cfg, kd=None):
    """Cross-entropy with label smoothing, and with `alpha` in cfg: (1 - alpha) of it plus alpha
    times the temperature-softened KL to the teacher (scaled by T^2 so the gradients keep their size).
    `kd`, one weight per row (default 1), scales alpha: 0 leaves a reviewed crop to its human label."""
    alpha = cfg.get("alpha", 0.0)
    if alpha == 0:
        return F.cross_entropy(logits, y, label_smoothing=cfg["label_smoothing"])
    hard = F.cross_entropy(logits, y, label_smoothing=cfg["label_smoothing"], reduction="none")
    t = cfg["temperature"]
    soft = F.kl_div(
        F.log_softmax(logits / t, dim=1), F.softmax(soft_logits / t, dim=1), reduction="none"
    ).sum(1)
    a = alpha if kd is None else alpha * kd
    return ((1 - a) * hard + a * t**2 * soft).mean()


class Crops(torch.utils.data.Dataset):
    def __init__(self, df, tf, soft=None):
        self.files, self.y, self.tf, self.soft = df["crop"].tolist(), df["y"].to_numpy(), tf, soft
        reviewed = df["reviewed"].eq(True).to_numpy() if "reviewed" in df else np.zeros(len(df))
        self.kd = np.where(reviewed, 0.0, 1.0).astype(np.float32)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        img = Image.open(CROP_DIR / self.files[i]).convert("RGB")
        soft = self.soft[i] if self.soft is not None else np.zeros(len(CLASSES), np.float32)
        return self.tf(img), int(self.y[i]), torch.as_tensor(soft, dtype=torch.float32), self.kd[i]


@torch.no_grad()
def predict(model, dl, device):
    model.eval()
    return np.concatenate([model(x.to(device)).softmax(1).cpu().numpy() for x, *_ in dl])


def teacher_logits(df):
    """The teacher's logits for every crop of df (out-of-fold on train), for distillation."""
    teacher = np.load(ROOT / "outputs" / "teacher" / "logits.npz", allow_pickle=False)
    assert (teacher["crop"] == df["crop"].to_numpy()).all(), "teacher and crops out of sync"
    return teacher["logits"]


def with_app_crops(df, soft):
    """Add app crops to train only. Feature distillation scores their augmented views itself."""
    app = pd.read_csv(APP_CROP_DIR / "metadata.csv")
    if soft is not None:
        with np.load(APP_CROP_DIR / "logits.npz", allow_pickle=False) as logits:
            assert np.array_equal(logits["crop"], app["crop"]), "app crops and logits out of sync"
            soft = np.concatenate([soft, logits["logits"]])
    app = app.assign(
        crop=[str(APP_CROP_DIR / c) for c in app["crop"]],  # absolute: Crops joins it to CROP_DIR
        y=app["label"].map({c: i for i, c in enumerate(CLASSES)}),
        split="train",
        part="train",
        fold=-1,
        observer="app",
    )
    df = pd.concat([df, app.reindex(columns=[*df.columns, "reviewed"])], ignore_index=True)
    return df, soft


def view_teacher(tcfg, df, cfg, device):
    """The stage's teacher (DINOv2 and its out-of-fold probes) on the augmented views, with features.

    Returns it and cfg with `feat_dim`, the size of the teacher's features."""
    from train_teacher import ViewTeacher
    from transformers import AutoModel

    p = np.load(ROOT / "outputs" / "teacher" / "probes.npz", allow_pickle=False)
    dino = AutoModel.from_pretrained(tcfg["model"]).eval().to(device)
    row_folds = df.loc[df["part"] == "train", "fold"].to_numpy()
    probes = (p["folds"], p["w"], p["b"], p["feat_mean"])
    teacher = ViewTeacher(dino, probes, row_folds, cfg["student"], device, with_features=True)
    return teacher, cfg | {"feat_dim": p["w"].shape[2]}


def build_student(cfg, device):
    """The pretrained student with a new, small-initialised head, and its two transforms."""
    model = timm.create_model(
        cfg["student"], pretrained=True, num_classes=len(CLASSES), drop_rate=cfg["drop_rate"]
    )
    head = model.get_classifier()
    nn.init.normal_(head.weight, std=cfg["head_init_std"])
    nn.init.zeros_(head.bias)
    norm = T.Normalize(model.pretrained_cfg["mean"], model.pretrained_cfg["std"])
    augment = T.Compose(
        [
            T.RandomResizedCrop(224, scale=(0.6, 1.0), ratio=(0.9, 1.1)),
            T.RandomHorizontalFlip(),
            T.ColorJitter(0.2, 0.2, 0.2),
            T.ToTensor(),
            norm,
        ]
    )
    return model.to(device), augment, T.Compose([T.ToTensor(), norm])


def fit(cfg, seed, df, soft, device, on_epoch=None, teacher=None):
    """Train one student on `train` and score `valid` after every epoch.

    `soft`: the teacher's logits for every row of df (used when cfg has an `alpha`).
    `teacher(x, rows)`: optional, the teacher's logits on the augmented batch `x` the student sees,
    for the train rows `rows` (positions in the train part); it then replaces `soft`. With
    `feat_weight` in cfg it returns (logits, features), and a linear projection of the student's
    pooled features is pulled toward the teacher's (cosine); the projection is not part of the model.
    Returns the model, its evaluation transform and its softmax on valid after the last epoch.
    `on_epoch(epoch, metrics)` is called after each epoch.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    model, train_tf, eval_tf = build_student(cfg, device)
    train, valid = df[df["part"] == "train"], df[df["part"] == "valid"]
    if teacher is not None:  # the loader carries each crop's train position in place of its logits
        train_soft = np.arange(len(train), dtype=np.float32)[:, None]
    else:
        train_soft = soft[(df["part"] == "train").to_numpy()] if cfg.get("alpha") else None
    train_dl = torch.utils.data.DataLoader(
        Crops(train, train_tf, train_soft), batch_size=cfg["batch"], shuffle=True, drop_last=True
    )
    valid_dl = torch.utils.data.DataLoader(Crops(valid, eval_tf), batch_size=64)

    head_ids = {id(p) for p in model.get_classifier().parameters()}
    backbone = [p for p in model.parameters() if id(p) not in head_ids]
    # the head phase runs at the full rate; the one-cycle schedule starts with the backbone
    params = list(model.parameters())
    proj = None
    if cfg.get("feat_weight"):  # feature distillation: training only, never exported
        proj = nn.Linear(model.num_features, cfg["feat_dim"]).to(device)
        params += list(proj.parameters())
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = None
    true = valid["y"].to_numpy()
    for epoch in range(1, cfg["epochs"] + 1):
        head_only = epoch <= cfg["head_epochs"]  # warm up the new head on the frozen backbone
        for p in backbone:
            p.requires_grad = not head_only
        model.train()
        if head_only:  # freeze the backbone's BatchNorm statistics, keep the head's dropout
            for m in model.modules():
                if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
                    m.eval()
        elif sched is None:
            steps = (cfg["epochs"] - cfg["head_epochs"]) * len(train_dl)
            sched = torch.optim.lr_scheduler.OneCycleLR(
                opt, max_lr=cfg["lr"], total_steps=steps, pct_start=0.15
            )
        running = 0.0
        for x, y, s, kd in train_dl:
            x = x.to(device)
            if teacher is not None:
                s = teacher(x, s[:, 0].long())
            if proj is not None:
                s, t_feat = s
            opt.zero_grad()
            if proj is None:
                logits = model(x)
            else:
                f = model.forward_head(model.forward_features(x), pre_logits=True)
                logits = model.get_classifier()(f)
            loss = distillation_loss(logits, y.to(device), s.to(device), cfg, kd.to(device))
            if proj is not None:
                cos = F.cosine_similarity(proj(f), t_feat, dim=1).mean()
                loss = loss + cfg["feat_weight"] * (1 - cos)
            loss.backward()
            opt.step()
            if sched:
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
                    "learning_rate": opt.param_groups[0]["lr"],
                },
            )
    return model, eval_tf, probs


def save_outputs(model, eval_tf, parts, valid_probs, out_dir, device):
    """Write the weights and the probabilities on valid and test; return those on train."""
    torch.save(model.state_dict(), out_dir / "model.pt")
    loaders = {
        p: torch.utils.data.DataLoader(Crops(parts[p], eval_tf), batch_size=64)
        for p in ("train", "test")
    }
    np.savez(
        out_dir / "probs.npz",
        valid=valid_probs,
        valid_y=parts["valid"]["y"].to_numpy(),
        test=predict(model, loaders["test"], device),
        test_y=parts["test"]["y"].to_numpy(),
    )
    return predict(model, loaders["train"], device)


def main(mode):
    params = yaml.safe_load((ROOT / "params.yaml").read_text())
    cfg, seed = params["train_student"][mode], params["classifier"]["seed"]
    valid_fold = params["classifier"]["valid_fold"]
    df = load_crops(valid_fold)
    n_inat = len(df)
    soft = teacher_logits(df) if cfg.get("alpha") and not cfg.get("feat_weight") else None
    if mode == "distill":
        df, soft = with_app_crops(df, soft)
    parts = {p: df[df["part"] == p] for p in ("train", "valid", "test")}
    n_train_app = len(df) - n_inat
    out_dir = ROOT / "outputs" / mode
    out_dir.mkdir(parents=True, exist_ok=True)
    device = pick_device()

    init_mlflow("piaf-classifier")
    with mlflow.start_run(run_name=mode):
        mlflow.set_tags(
            {
                "stage": STAGES[mode],
                **lineage(*LINEAGE[mode]),
                "device": device,
            }
        )
        mlflow.log_params(
            {f"cfg_{k}": v for k, v in cfg.items()}
            | {"seed": seed, "valid_fold": valid_fold}
            | {"torch": torch.__version__, "timm": timm.__version__, "n_train_app": n_train_app}
        )
        log_data_stats(df, CLASSES)
        data = {p: dataset(parts[p], f"species_{p}", CROP_DIR / "metadata.csv") for p in parts}
        mlflow.log_input(data["train"], context="training")
        mlflow.log_input(data["valid"], context="validation")

        start = time.time()
        teacher = None
        if cfg.get("feat_weight"):  # the teacher runs on the augmented views, features included
            teacher, cfg = view_teacher(params["train_teacher"], df, cfg, device)
        model, eval_tf, valid_probs = fit(
            cfg,
            seed,
            df,
            soft,
            device,
            on_epoch=lambda e, m: mlflow.log_metrics(m, step=e),
            teacher=teacher,
        )
        mlflow.log_metric("train_minutes", (time.time() - start) / 60)
        mlflow.log_param("n_params", sum(p.numel() for p in model.parameters()))
        train_probs = save_outputs(model, eval_tf, parts, valid_probs, out_dir, device)
        mlflow.log_metric("model_size_mb", (out_dir / "model.pt").stat().st_size / 1e6)

        # the model is kept in MLflow as a copy, found by its model_id (not an official registry)
        info = mlflow.pytorch.log_model(
            model.cpu().eval(),
            name=mode,
            params={**cfg, "seed": seed},
            input_example=np.zeros((1, 3, 224, 224), np.float32),
        )
        y = {p: parts[p]["y"].to_numpy() for p in parts}
        log_scores("train", y["train"], train_probs, CLASSES, info.model_id, data["train"])
        scores = log_scores("valid", y["valid"], valid_probs, CLASSES, info.model_id, data["valid"])
        out = {
            k: round(v, 4) for k, v in scores.items() if k in ("valid_accuracy", "valid_macro_f1")
        }
        if mode == "distill":
            out["n_train_app"] = n_train_app
        (ROOT / "metrics" / f"train_student_{mode}.json").write_text(
            json.dumps(out, indent=2) + "\n"
        )
        ids = tag_model(
            info,
            {
                **lineage(*LINEAGE[mode]),
                **out,
                "stage": STAGES[mode],
                "seed": seed,
                "valid_fold": valid_fold,
                **cfg,
            },
            f"Student {cfg['student']}, {'distilled (logits and features)' if teacher else 'distilled (logits)' if soft is not None else 'trained alone'}, "
            f"{cfg['epochs']} epochs. Input 1x3x224x224, ImageNet normalization outside the model.",
        )
        (out_dir / "model.json").write_text(
            json.dumps({**ids, "n_train_app": n_train_app}, indent=2) + "\n"
        )
        print(mode, out, ids)


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("baseline", "distill"):
        sys.exit("usage: train_student.py baseline|distill")
    main(sys.argv[1])
