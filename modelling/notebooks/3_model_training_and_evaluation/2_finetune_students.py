import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import time
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import seaborn as sns
    import timm
    import torch
    from PIL import Image
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from torch import nn
    from torchvision import transforms as T

    return (
        Image,
        LogisticRegression,
        Path,
        StandardScaler,
        StratifiedGroupKFold,
        T,
        accuracy_score,
        confusion_matrix,
        f1_score,
        make_pipeline,
        mo,
        nn,
        np,
        pd,
        plt,
        sns,
        time,
        timm,
        torch,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Fine-tuning the students: a sandbox for the recipe

    This notebook is for **trying a training recipe** (learning rate, normalization, augmentation) quickly, on one fold. It is not the final training: that is a pipeline stage (`train_student_baseline`), written as a script with DVC and MLflow once the fixed data split exists, and scored separately on the frozen test set.

    The linear probe in `1_candidates.py` only trained a classifier on **frozen** features. Here the whole student is fine-tuned on the crops, from its ImageNet weights, with light augmentation. The question is how far a student gets **alone**, because the gap to the teacher is what distillation can still close.

    - Same data and **same 5 folds** (grouped by observer) as the probe, so the scores compare directly.
    - A cached fold is skipped: tick *Retrain even if cached* to rerun it.
    - Each fold is trained once and cached in `data/interim/finetune/`. Pressing **Train** again skips folds already done, and changing the parameters below trains new ones.
    - Recipe: the new head is trained alone for `HEAD_EPOCHS`, then the whole network is fine-tuned with a small learning rate for the backbone and an optional multiplier for the head (`HEAD_LR_MULT`). Each model is normalized with its own pretrained mean and std. The new head is re-initialised with small weights: timm's default init gives a starting loss of 3.7 (chance is 1.39), which made a first version score below the linear probe.
    - The score reported for a fold is the **last epoch**, not the best one, so the held-out fold is never used to pick anything.
    - By default **Train** runs **one fold** for the selected students, about 7 to 12 minutes per student on this CPU at 15 epochs. The slider goes up to the 5 folds if a result needs checking, but a single fold is noisy (about 125 validation images, roughly ±3 points).
    """)


@app.cell
def _(Path):
    # --- Parameters ---------------------------------------------------------
    ROOT = Path(__file__).resolve().parents[2] / "data"
    CROP_DIR = ROOT / "interim" / "inat_crops"
    FEAT_DIR = ROOT / "interim" / "features"
    FT_DIR = ROOT / "interim" / "finetune"
    REVIEW_CSV = ROOT / "curation" / "inat_review.csv"
    CLASSES = ["feral_pigeon", "wood_pigeon", "collared_dove", "other"]
    STUDENTS = {
        "mobilenetv3_large": "mobilenetv3_large_100.ra_in1k",
        "efficientnet_lite0": "tf_efficientnet_lite0.in1k",
        "mobilenetv4_conv_small": "mobilenetv4_conv_small.e2400_r224_in1k",
    }
    TEACHER_PROBE = "dinov2_base"  # reference: linear probe on frozen features
    EPOCHS = 15
    BATCH_SIZE = 32
    LR = 3e-4  # peak learning rate of the pretrained backbone (one-cycle schedule)
    HEAD_LR_MULT = 1  # the new classification head learns this many times faster
    HEAD_INIT_STD = 0.01  # timm's own head init is far too large for 4 classes (see below)
    HEAD_EPOCHS = 1  # first epochs: backbone frozen, only the new head is trained
    WEIGHT_DECAY = 1e-2
    LABEL_SMOOTHING = 0.1
    DROP_RATE = 0.2
    N_SPLITS = 5
    SEED = 0
    N_THREADS = 12
    return (
        BATCH_SIZE,
        CLASSES,
        CROP_DIR,
        DROP_RATE,
        EPOCHS,
        FEAT_DIR,
        FT_DIR,
        HEAD_EPOCHS,
        HEAD_INIT_STD,
        HEAD_LR_MULT,
        LABEL_SMOOTHING,
        LR,
        N_SPLITS,
        N_THREADS,
        REVIEW_CSV,
        SEED,
        STUDENTS,
        TEACHER_PROBE,
        WEIGHT_DECAY,
    )


@app.cell
def _(
    CLASSES,
    CROP_DIR,
    FEAT_DIR,
    Image,
    N_SPLITS,
    REVIEW_CSV,
    SEED,
    STUDENTS,
    StratifiedGroupKFold,
    TEACHER_PROBE,
    np,
    pd,
):
    # Same selection and ordering as 1_candidates.py, so the folds are identical.
    meta = pd.read_csv(CROP_DIR / "metadata.csv")
    meta = meta[meta["crop"].notna()]
    if REVIEW_CSV.exists():
        _review = pd.read_csv(REVIEW_CSV)
        meta = meta[~meta["file"].isin(_review.loc[_review["decision"] != "keep", "file"])]
    meta = meta.sort_values("file").reset_index(drop=True)
    y = meta["label"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    groups = meta["observer"].to_numpy()
    folds = list(
        StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED).split(
            np.zeros(len(y)), y, groups
        )
    )
    images = [Image.open(CROP_DIR / _c).convert("RGB") for _c in meta["crop"]]

    def _load_feats(name):
        _z = np.load(FEAT_DIR / f"{name}_crop.npz", allow_pickle=False)
        _d = dict(zip(_z["files"].tolist(), _z["feats"]))
        return np.stack([_d[_f] for _f in meta["crop"]])

    # a model without cached features (1_candidates.py not run for it yet) just has no probe
    feats = {
        _n: _load_feats(_n)
        for _n in [*STUDENTS, TEACHER_PROBE]
        if (FEAT_DIR / f"{_n}_crop.npz").exists()
    }
    print(f"{len(meta)} crops, folds of {[len(_v) for _, _v in folds]} images")
    return feats, folds, images, y


@app.cell
def _(
    BATCH_SIZE,
    CLASSES,
    DROP_RATE,
    EPOCHS,
    FT_DIR,
    HEAD_EPOCHS,
    HEAD_INIT_STD,
    HEAD_LR_MULT,
    LABEL_SMOOTHING,
    LR,
    N_THREADS,
    SEED,
    STUDENTS,
    T,
    WEIGHT_DECAY,
    accuracy_score,
    f1_score,
    folds,
    images,
    nn,
    np,
    time,
    timm,
    torch,
    y,
):
    torch.set_num_threads(N_THREADS)
    # On ROCm, PyTorch reports an AMD GPU as `cuda`.
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    def make_transforms(name):
        """Train and eval transforms. The normalization comes from the model's own
        pretrained config: tf_efficientnet_lite0 expects 0.5/0.5, not the ImageNet values."""
        cfg = timm.create_model(STUDENTS[name], pretrained=False).pretrained_cfg
        norm = T.Normalize(cfg["mean"], cfg["std"])
        train = T.Compose(
            [
                T.RandomResizedCrop(224, scale=(0.6, 1.0), ratio=(0.9, 1.1)),
                T.RandomHorizontalFlip(),
                T.ColorJitter(0.2, 0.2, 0.2),
                T.ToTensor(),
                norm,
            ]
        )
        return train, T.Compose([T.ToTensor(), norm])

    class CropDataset(torch.utils.data.Dataset):
        def __init__(self, idx, tf):
            self.idx = idx
            self.tf = tf

        def __len__(self):
            return len(self.idx)

        def __getitem__(self, i):
            j = self.idx[i]
            return self.tf(images[j]), int(y[j])

    def run_path(name, fold):
        return (
            FT_DIR
            / f"{name}_e{EPOCHS}_lr{LR}_h{HEAD_EPOCHS}_m{HEAD_LR_MULT}_s{HEAD_INIT_STD}_f{fold}.npz"
        )

    @torch.no_grad()
    def evaluate(model, dl, loss_fn):
        model.eval()
        probs, losses = [], []
        for xb, yb in dl:
            logits = model(xb.to(DEVICE))
            losses.append(loss_fn(logits, yb.to(DEVICE)).item() * len(yb))
            probs.append(logits.softmax(1).cpu().numpy())
        return sum(losses) / sum(len(p) for p in probs), np.concatenate(probs)

    def finetune(name, fold, on_epoch=None, force=False):
        """Train one student on one fold and cache the result. A cached fold is skipped
        unless `force` is set. Returns the cache path."""
        path = run_path(name, fold)
        if path.exists() and not force:
            return path
        tr_idx, va_idx = folds[fold]
        torch.manual_seed(SEED + fold)
        model = timm.create_model(
            STUDENTS[name], pretrained=True, num_classes=len(CLASSES), drop_rate=DROP_RATE
        ).to(DEVICE)
        # timm initialises the last layer with a uniform range of 1/sqrt(n_outputs) = 0.5
        # for 4 classes. On 1280 features of norm ~15 that gives logits of std ~4.5 and a
        # starting loss of 3.7 (chance is 1.39), which wrecks the first updates.
        head_layer = model.get_classifier()
        nn.init.normal_(head_layer.weight, std=HEAD_INIT_STD)
        nn.init.zeros_(head_layer.bias)
        train_tf, eval_tf = make_transforms(name)
        tr_dl = torch.utils.data.DataLoader(
            CropDataset(tr_idx, train_tf), batch_size=BATCH_SIZE, shuffle=True, drop_last=True
        )
        va_dl = torch.utils.data.DataLoader(CropDataset(va_idx, eval_tf), batch_size=64)
        head = list(model.get_classifier().parameters())
        head_ids = {id(p) for p in head}
        backbone = [p for p in model.parameters() if id(p) not in head_ids]
        opt = torch.optim.AdamW(
            [
                {"params": backbone, "lr": LR},
                {"params": head, "lr": LR * HEAD_LR_MULT},
            ],
            weight_decay=WEIGHT_DECAY,
        )
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt,
            max_lr=[LR, LR * HEAD_LR_MULT],
            total_steps=EPOCHS * len(tr_dl),
            pct_start=0.15,
        )
        loss_fn = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
        plain_loss = nn.CrossEntropyLoss()
        hist = []
        for epoch in range(1, EPOCHS + 1):
            t0 = time.perf_counter()
            head_only = epoch <= HEAD_EPOCHS
            for p in backbone:
                p.requires_grad = not head_only
            # frozen backbone: keep it in eval mode so its BatchNorm statistics do not drift
            if head_only:
                model.eval()
            else:
                model.train()
            running = 0.0
            for xb, yb in tr_dl:
                opt.zero_grad()
                loss = loss_fn(model(xb.to(DEVICE)), yb.to(DEVICE))
                loss.backward()
                opt.step()
                sched.step()
                running += loss.item()
            val_loss, probs = evaluate(model, va_dl, plain_loss)
            pred = probs.argmax(1)
            hist.append(
                [
                    epoch,
                    running / len(tr_dl),
                    val_loss,
                    accuracy_score(y[va_idx], pred),
                    f1_score(y[va_idx], pred, average="macro"),
                    time.perf_counter() - t0,
                ]
            )
            if on_epoch:
                on_epoch(name, fold, hist[-1])
        FT_DIR.mkdir(parents=True, exist_ok=True)
        np.savez(path, idx=va_idx, probs=probs, hist=np.array(hist))
        return path

    return finetune, run_path


@app.cell
def _(N_SPLITS, STUDENTS, mo):
    run = mo.ui.run_button(label="Train", kind="success")
    picked = mo.ui.multiselect(list(STUDENTS), value=list(STUDENTS), label="Students")
    n_folds = mo.ui.slider(1, N_SPLITS, value=1, label="Folds to run", show_value=True)
    force = mo.ui.checkbox(label="Retrain even if cached")
    mo.hstack([picked, n_folds, force, run], justify="start", gap=2)
    return force, n_folds, picked, run


@app.cell
def _(EPOCHS, finetune, force, mo, n_folds, picked, run, run_path):
    # Not gated with mo.stop: the analysis below must also show runs cached earlier.
    trained = 0
    if run.value:
        _jobs = [(_m, _k) for _k in range(n_folds.value) for _m in picked.value]
        _todo = [(_m, _k) for _m, _k in _jobs if force.value or not run_path(_m, _k).exists()]
        _log = []

        def _on_epoch(name, fold, row):
            print(
                f"{name} fold {fold} epoch {row[0]:.0f}/{EPOCHS}: train {row[1]:.3f} "
                f"val {row[2]:.3f} acc {row[3]:.3f} F1 {row[4]:.3f} ({row[5]:.0f}s)"
            )

        with mo.status.progress_bar(total=max(len(_todo), 1), title="Fine-tuning") as _bar:
            for _m, _k in _jobs:
                if (_m, _k) in _todo:
                    finetune(_m, _k, _on_epoch, force=force.value)
                    trained += 1
                    _bar.update(subtitle=f"{_m}, fold {_k} done")
    return (trained,)


@app.cell
def _(
    LogisticRegression,
    STUDENTS,
    StandardScaler,
    TEACHER_PROBE,
    f1_score,
    feats,
    folds,
    make_pipeline,
    mo,
    np,
    pd,
    run_path,
    trained,
    y,
):
    assert trained >= 0  # rerun after each training

    def macro_f1(va, probs):
        return f1_score(y[va], probs.argmax(1), average="macro")

    def probe_fold(name, k):
        tr, va = folds[k]
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.1))
        clf.fit(feats[name][tr], y[tr])
        return clf.predict_proba(feats[name][va])

    runs, per_fold, hist_rows = {}, [], []
    for _name in STUDENTS:
        for _k in range(len(folds)):
            _p = run_path(_name, _k)
            if not _p.exists():
                continue
            _z = np.load(_p)
            _va = _z["idx"]
            runs[(_name, _k)] = (_va, _z["probs"])
            per_fold += [
                {
                    "model": _name,
                    "fold": _k,
                    "kind": "fine-tuned",
                    "f1": macro_f1(_va, _z["probs"]),
                },
                {
                    "model": _name,
                    "fold": _k,
                    "kind": "linear probe",
                    "f1": macro_f1(_va, probe_fold(_name, _k)) if _name in feats else np.nan,
                },
                {
                    "model": _name,
                    "fold": _k,
                    "kind": "teacher probe",
                    "f1": macro_f1(_va, probe_fold(TEACHER_PROBE, _k)),
                },
            ]
            for _row in _z["hist"]:
                hist_rows.append(
                    dict(
                        zip(
                            ["epoch", "train_loss", "val_loss", "val_acc", "val_f1", "seconds"],
                            _row,
                        ),
                        model=_name,
                        fold=_k,
                    )
                )
    per_fold = pd.DataFrame(per_fold)
    hist = pd.DataFrame(hist_rows)
    if len(per_fold):
        summary = (
            per_fold.pivot_table(index="model", columns="kind", values="f1")
            .join(hist.groupby("model")["seconds"].mean().rename("s_per_epoch"))
            .join(
                per_fold[per_fold["kind"] == "fine-tuned"]
                .groupby("model")["fold"]
                .nunique()
                .rename("folds")
            )
            .round(3)
        )
    else:
        summary = pd.DataFrame()
    mo.vstack([mo.md("## Summary (macro-F1, mean over the folds run)"), summary])
    return hist, per_fold, probe_fold, runs


@app.cell
def _(hist, mo, plt, sns):
    mo.stop(hist.empty, mo.md("No fine-tuning run yet. Pick a student and press **Train**."))
    _fig, _axes = plt.subplots(1, 2, figsize=(12, 3.8))
    sns.lineplot(data=hist, x="epoch", y="val_f1", hue="model", ax=_axes[0])
    _axes[0].set_title("Validation macro-F1 per epoch (mean over folds run)")
    _axes[0].set_ylim(0, 1)
    _long = hist.melt(
        id_vars=["epoch", "model", "fold"], value_vars=["train_loss", "val_loss"], var_name="loss"
    )
    sns.lineplot(data=_long, x="epoch", y="value", hue="model", style="loss", ax=_axes[1])
    _axes[1].set_title("Loss per epoch")
    _fig.tight_layout()
    mo.vstack(
        [
            mo.md(
                "## Learning curves\n\nA validation loss that rises while the training loss "
                "falls means overfitting: use fewer epochs, a lower learning rate or stronger "
                "augmentation."
            ),
            _fig,
        ]
    )


@app.cell
def _(mo, per_fold, plt, sns):
    mo.stop(per_fold.empty)
    _students = per_fold[per_fold["kind"] != "teacher probe"]
    _teacher = per_fold[per_fold["kind"] == "teacher probe"]["f1"].mean()
    _fig, _ax = plt.subplots(figsize=(8, 3.6))
    sns.barplot(data=_students, y="model", x="f1", hue="kind", errorbar="sd", ax=_ax)
    _ax.axvline(_teacher, color="k", linestyle="--", label=f"teacher probe ({_teacher:.2f})")
    _ax.set_xlim(0.5, 1)
    _ax.set_title("Student macro-F1: linear probe against fine-tuned")
    _ax.legend(loc="lower right")
    _fig.tight_layout()
    mo.vstack(
        [
            mo.md(
                "## Fine-tuned against probe\n\nThe dashed line is the DINOv2-base probe on "
                "the same folds. The distance between a fine-tuned student and that line is "
                "the room left for distillation."
            ),
            _fig,
        ]
    )


@app.cell
def _(
    CLASSES,
    TEACHER_PROBE,
    confusion_matrix,
    mo,
    np,
    per_fold,
    plt,
    probe_fold,
    runs,
    sns,
    y,
):
    mo.stop(per_fold.empty)
    _best = per_fold[per_fold["kind"] == "fine-tuned"].groupby("model")["f1"].mean().idxmax()
    _keys = sorted(k for k in runs if k[0] == _best)
    _idx = np.concatenate([runs[k][0] for k in _keys])
    _student = np.concatenate([runs[k][1] for k in _keys])
    _teacher = np.concatenate([probe_fold(TEACHER_PROBE, k[1]) for k in _keys])

    _fig, _axes = plt.subplots(1, 2, figsize=(12, 4.2))
    sns.heatmap(
        confusion_matrix(y[_idx], _student.argmax(1), normalize="true"),
        annot=True,
        fmt=".2f",
        cmap="Blues",
        cbar=False,
        xticklabels=CLASSES,
        yticklabels=CLASSES,
        ax=_axes[0],
    )
    _axes[0].set_title(f"Confusion matrix, {_best} fine-tuned (row-normalised)")
    _axes[0].tick_params(axis="x", rotation=30)

    def _curve(probs):
        conf, pred = probs.max(1), probs.argmax(1)
        rows = []
        for t in np.linspace(0.3, 0.97, 30):
            kept = conf >= t
            if kept.sum() >= 10:
                rows.append((kept.mean(), (pred[kept] == y[_idx][kept]).mean()))
        return np.array(rows)

    for _label, _p in [(f"{_best} fine-tuned", _student), (f"{TEACHER_PROBE} probe", _teacher)]:
        _c = _curve(_p)
        _axes[1].plot(_c[:, 0], _c[:, 1], marker=".", label=_label)
    _axes[1].set_xlabel("coverage (share of crops answered)")
    _axes[1].set_ylabel("precision of the answers")
    _axes[1].set_title("Abstention trade-off")
    _axes[1].legend()
    _fig.tight_layout()
    mo.vstack([mo.md(f"## Best student: {_best}"), _fig])


if __name__ == "__main__":
    app.run()
