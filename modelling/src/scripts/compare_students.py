"""Compare student architectures and distillation recipes by cross-validation (run by hand).

One test on 160 crops with one seed is about 3 points of noise, more than the effects we look for.
This script trains every variant on each of the 5 folds of the training photos (valid = that fold,
train = the others) with several seeds, so each variant is scored on 10 paired runs. The frozen
test set is never read.

The teacher is the stage's own (DINOv2-base features and a logistic regression, `train_teacher`),
refitted per fold: out-of-fold logits on train, the full-train fit on valid. The `kd` variants use its
logits on the un-augmented crop, as the stage does. The `kdview` variants run DINOv2 on the augmented
view the student sees, then the logistic regression that did not see the crop (consistent teaching,
Beyer et al. 2022, "Knowledge distillation: a good teacher is patient and consistent").

Each run appends one row to outputs/compare_students/runs.csv, so an interrupted run resumes.
At the end it prints, per variant, the mean valid macro-F1 and top-80% accuracy, and the paired gain
of each distilled variant over the student alone with the same architecture and schedule.

Run: uv run python src/scripts/compare_students.py [variant ...]   (default: the 15-epoch base and kd)
"""

import sys
from pathlib import Path

import pandas as pd
import yaml
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from eval_classifier import top_share_accuracy
from train_student import fit
from train_teacher import ViewTeacher, features, oof_probes, teacher_logits
from transformers import AutoModel

from utils.device import pick_device
from utils.species import load_crops

OUT = ROOT / "outputs" / "compare_students" / "runs.csv"
SEEDS = [0, 1]
FOLDS = range(5)
# the recipe of the stages before tuning; variants change only what their name says
RECIPE = {
    "epochs": 15,
    "batch": 32,
    "lr": 3.0e-4,
    "head_epochs": 1,
    "head_init_std": 0.01,
    "weight_decay": 1.0e-2,
    "label_smoothing": 0.1,
    "drop_rate": 0.2,
}
# the classifier gets 20 MB minus the float16 detector (5.1 MB): float16 sizes with a 4-class head
STUDENTS = {
    "effnet": "tf_efficientnet_lite0.in1k",  # 6.8 MB, the current student
    "mobilenet": "mobilenetv3_large_100.ra_in1k",  # 8.4 MB
    "b0": "efficientnet_b0.ra_in1k",  # 8.0 MB
    "b1": "efficientnet_b1.ft_in1k",  # 13.0 MB, the largest of the family that fits
}
KD = {"alpha": 0.5, "temperature": 3.0}
MODES = {"base": {}, "kd": KD, "kdview": KD | {"view": True}}
# a name without an epoch suffix trains 15 epochs; `_40` trains 40 (a patient schedule)
VARIANTS = {
    f"{arch}_{mode}{suffix}": RECIPE | {"student": name, "epochs": epochs} | extra
    for arch, name in STUDENTS.items()
    for mode, extra in MODES.items()
    for suffix, epochs in (("", 15), ("_40", 40))
}
# distillation settings on the current student (a name like effnet_kd-a0.9-t6 pairs with effnet_base)
for a, t in ((0.9, 3.0), (0.5, 6.0), (0.9, 6.0)):
    VARIANTS[f"effnet_kd-a{a}-t{t:g}"] = VARIANTS["effnet_kd"] | {"alpha": a, "temperature": t}
# feature distillation: the student's pooled features, projected, pulled toward DINOv2's (cosine)
for w in (1.0, 4.0):
    VARIANTS[f"effnet_kdfeat-w{w:g}"] = VARIANTS["effnet_kdview"] | {
        "feat_weight": w,
        "feat_dim": 768,
    }
DEFAULT = [f"{arch}_{mode}" for arch in STUDENTS for mode in ("base", "kd")]


def summary(runs):
    runs = runs.copy()
    print(runs.groupby("variant")[["macro_f1", "top80"]].agg(["mean", "std", "count"]).round(4))
    runs["base"] = runs["variant"].str.replace(r"_kd(view)?[^_]*", "_base", regex=True)
    kd = runs[runs["variant"] != runs["base"]]
    paired = kd.merge(runs, left_on=["base", "fold", "seed"], right_on=["variant", "fold", "seed"])
    paired["gain"] = paired["macro_f1_x"] - paired["macro_f1_y"]
    print("\nPaired macro-F1 gain of distillation (same fold and seed):")
    print(
        paired.groupby("variant_x")["gain"]
        .agg(["mean", "std", "count", lambda g: (g > 0).mean()])
        .round(4)
    )


def main():
    params = yaml.safe_load((ROOT / "params.yaml").read_text())
    tcfg = params["train_teacher"]
    device = pick_device()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame(columns=["variant", "fold", "seed"])
    keys = set(zip(done["variant"], done["fold"], done["seed"]))

    names = sys.argv[1:] or DEFAULT
    dino = None
    if any(VARIANTS[n].get("view") for n in names):
        dino = AutoModel.from_pretrained(tcfg["model"]).eval().to(device)
    x = None
    for fold in FOLDS:
        df = load_crops(fold)
        keep = (df["part"] != "test").to_numpy()  # the frozen test set never enters
        if x is None:
            x = features(df["crop"].tolist(), tcfg["model"], tcfg["batch"])
        _, logits = teacher_logits(
            x, df["y"].to_numpy(), df["part"].to_numpy(), df["fold"].to_numpy(), tcfg["C"]
        )
        df, soft = df[keep].reset_index(drop=True), logits[keep]
        y = df.loc[df["part"] == "valid", "y"].to_numpy()
        train = (df["part"] == "train").to_numpy()
        x_kept = x[keep]
        for seed in SEEDS:
            for variant in names:
                cfg = VARIANTS[variant]
                if (variant, fold, seed) in keys:
                    continue
                teacher = None
                if cfg.get("view"):
                    xt, yt, ft = (
                        x_kept[train],
                        df["y"].to_numpy()[train],
                        df["fold"].to_numpy()[train],
                    )
                    teacher = ViewTeacher(
                        dino,
                        (*oof_probes(xt, yt, ft, tcfg["C"]), xt.mean(0)),
                        ft,
                        cfg["student"],
                        device,
                        with_features=bool(cfg.get("feat_weight")),
                    )
                _, _, probs = fit(cfg, seed, df, soft, device, teacher=teacher)
                row = {
                    "variant": variant,
                    "fold": fold,
                    "seed": seed,
                    "macro_f1": f1_score(y, probs.argmax(1), average="macro"),
                    "top80": top_share_accuracy(probs, y),
                }
                print(row, flush=True)
                pd.DataFrame([row]).to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
    summary(pd.read_csv(OUT))


if __name__ == "__main__":
    main()
