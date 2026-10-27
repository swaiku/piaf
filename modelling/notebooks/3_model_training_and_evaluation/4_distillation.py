import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import seaborn as sns
    import timm
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from torch import nn
    from torchvision import transforms as T
    from transformers import AutoModel

    return (
        AutoModel,
        F,
        Image,
        LogisticRegression,
        Path,
        StandardScaler,
        StratifiedGroupKFold,
        T,
        accuracy_score,
        f1_score,
        make_pipeline,
        mo,
        nn,
        np,
        pd,
        plt,
        sns,
        timm,
        torch,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Does distillation work? A controlled test

    The question is only **does it work**, not what the best setting is. So the fine-tuning recipe is frozen and copied from `2_finetune_students.py`: the same learning rates, epochs, augmentation, head initialisation, head warm-up, splits and seeds. The two conditions differ in **one thing, the loss**:

    - **baseline** (`alpha = 0`): the usual cross-entropy with label smoothing, exactly the student alone;
    - **distilled** (`alpha > 0`): `(1 - alpha) * cross-entropy + alpha * T^2 * KL(teacher || student)`, both softened with temperature `T`.

    Both are trained by the same function, with the same seed on the same fold, so each pair is a paired comparison.

    **Teacher.** The DINOv2-base linear probe (the best candidate in `1_candidates.py`), fitted **only on the training part of the fold**, so the validation images never reach the student through the teacher. Its logits come in two flavours:

    - *out-of-fold* (default): each training crop gets the logits of a teacher that did **not** see it (cross-fitting inside the training part, grouped by observer). These are honest, uncertain-where-it-should-be soft labels.
    - *in-sample*: the teacher scores the crops it was fitted on. It is nearly certain on all of them, so its soft labels are almost the hard labels and carry little to learn. Kept to show that effect.

    The teacher's logits are computed once on the un-augmented crop, while the student sees augmented views. That is a simplification of this test.

    **Reading the result.** Differences under `NOISE_MARGIN` are noise: a fold has about 125 validation images (one image is ~0.8 point). Decide the criterion before looking: here, a gain of at least `NOISE_MARGIN` on average is a signal, anything between `-NOISE_MARGIN` and `+NOISE_MARGIN` means "no detectable effect", below `-NOISE_MARGIN` means it hurts. The distillation settings (`ALPHA`, `TEMPERATURE`) are common defaults and are **not tuned**.

    **To run it on another machine.** It needs `data/interim/inat_crops/`, `data/curation/inat_review.csv` (both produced by the `1_data_preparation` notebooks, `data/` is not in Git) and internet access the first time for the pretrained weights. It uses the GPU when there is one: install the matching PyTorch with `uv sync --extra rocm` (AMD), `--extra cu128` (NVIDIA) or `--extra cpu`. On ROCm, PyTorch reports the GPU as `cuda`, so the code needs no change. The DINOv2 features are computed here if they are not cached.
    """)
    return


@app.cell
def _(Path, torch):
    # --- Parameters ---------------------------------------------------------
    ROOT = Path(__file__).resolve().parents[2] / "data"
    CROP_DIR = ROOT / "interim" / "inat_crops"
    FEAT_DIR = ROOT / "interim" / "features"
    OUT_DIR = ROOT / "interim" / "distillation"
    REVIEW_CSV = ROOT / "curation" / "inat_review.csv"
    CLASSES = ["feral_pigeon", "wood_pigeon", "collared_dove", "other"]
    STUDENTS = {
        "mobilenetv3_large": "mobilenetv3_large_100.ra_in1k",
        "efficientnet_lite0": "tf_efficientnet_lite0.in1k",
        "mobilenetv4_conv_small": "mobilenetv4_conv_small.e2400_r224_in1k",
    }
    TEACHER = "dinov2_base"
    TEACHER_HUB = "facebook/dinov2-base"

    # Fine-tuning recipe: keep identical to 2_finetune_students.py. Do not tune here.
    EPOCHS = 15
    BATCH_SIZE = 32
    LR = 3e-4
    HEAD_LR_MULT = 1
    HEAD_EPOCHS = 1
    HEAD_INIT_STD = 0.01
    WEIGHT_DECAY = 1e-2
    LABEL_SMOOTHING = 0.1
    DROP_RATE = 0.2

    # Distillation: common defaults, not tuned.
    ALPHA = 0.5  # weight of the soft-label term
    TEMPERATURE = 3.0
    INNER_FOLDS = 5  # cross-fitting folds for the out-of-fold teacher logits

    # Decision rule, fixed before looking at the numbers.
    NOISE_MARGIN = 0.03

    N_SPLITS = 5
    SPLIT_SEED = 0  # same folds as the other notebooks
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    NUM_WORKERS = 0  # raise on Linux if the augmentation is the bottleneck on a fast GPU
    return (
        ALPHA,
        BATCH_SIZE,
        CLASSES,
        CROP_DIR,
        DEVICE,
        DROP_RATE,
        EPOCHS,
        FEAT_DIR,
        HEAD_EPOCHS,
        HEAD_INIT_STD,
        HEAD_LR_MULT,
        INNER_FOLDS,
        LABEL_SMOOTHING,
        LR,
        N_SPLITS,
        NOISE_MARGIN,
        NUM_WORKERS,
        OUT_DIR,
        REVIEW_CSV,
        SPLIT_SEED,
        STUDENTS,
        TEACHER,
        TEACHER_HUB,
        TEMPERATURE,
        WEIGHT_DECAY,
    )


@app.cell
def _(
    CLASSES,
    CROP_DIR,
    Image,
    N_SPLITS,
    REVIEW_CSV,
    SPLIT_SEED,
    StratifiedGroupKFold,
    np,
    pd,
):
    # Same selection, ordering and folds as the other notebooks.
    meta = pd.read_csv(CROP_DIR / "metadata.csv")
    meta = meta[meta["crop"].notna()]
    if REVIEW_CSV.exists():
        _review = pd.read_csv(REVIEW_CSV)
        meta = meta[~meta["file"].isin(_review.loc[_review["decision"] != "keep", "file"])]
    meta = meta.sort_values("file").reset_index(drop=True)
    y = meta["label"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    groups = meta["observer"].to_numpy()
    folds = list(
        StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SPLIT_SEED).split(
            np.zeros(len(y)), y, groups
        )
    )
    images = [Image.open(CROP_DIR / _c).convert("RGB") for _c in meta["crop"]]
    print(f"{len(meta)} crops, folds of {[len(_v) for _, _v in folds]} images")
    return folds, groups, images, meta, y


@app.cell
def _(
    AutoModel,
    CROP_DIR,
    DEVICE,
    FEAT_DIR,
    TEACHER,
    TEACHER_HUB,
    images,
    meta,
    np,
    torch,
):
    # DINOv2 features of every crop: read from the cache of 1_candidates.py (same format),
    # compute and save them if missing.
    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    _imagenet = np.array([[0.485, 0.456, 0.406], [0.229, 0.224, 0.225]], dtype=np.float32)
    _cache = FEAT_DIR / f"{TEACHER}_crop.npz"
    _known = {}
    if _cache.exists():
        _z = np.load(_cache, allow_pickle=False)
        _old = _z["norm"] if "norm" in _z.files else _imagenet
        if np.allclose(_old, _imagenet):
            _known = dict(zip(_z["files"].tolist(), _z["feats"]))
    _missing = [i for i, c in enumerate(meta["crop"]) if c not in _known]
    if _missing:
        _model = AutoModel.from_pretrained(TEACHER_HUB).eval().to(DEVICE)
        _mean, _std = _imagenet
        for _s in range(0, len(_missing), 32):
            _batch = _missing[_s : _s + 32]
            _x = np.stack(
                [
                    (np.asarray(images[i].resize((224, 224)), dtype=np.float32) / 255.0 - _mean)
                    / _std
                    for i in _batch
                ]
            )
            with torch.no_grad():
                _f = (
                    _model(pixel_values=torch.from_numpy(_x).permute(0, 3, 1, 2).to(DEVICE))
                    .pooler_output.cpu()
                    .numpy()
                )
            _known.update({meta["crop"][i]: _f[k] for k, i in enumerate(_batch)})
        np.savez(
            _cache,
            files=np.array(list(_known)),
            feats=np.stack(list(_known.values())),
            norm=_imagenet,
        )
        del _model
    teacher_feats = np.stack([_known[c] for c in meta["crop"]])
    print(f"teacher features {teacher_feats.shape} (CROP_DIR={CROP_DIR.name})")
    return (teacher_feats,)


@app.cell
def _(
    INNER_FOLDS,
    LogisticRegression,
    StandardScaler,
    StratifiedGroupKFold,
    f1_score,
    folds,
    groups,
    make_pipeline,
    np,
    teacher_feats,
    y,
):
    def _probe(tr):
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.1))
        return clf.fit(teacher_feats[tr], y[tr])

    def teacher_logits(fold, source, seed=0):
        """Teacher logits for the training crops of `fold` and for its validation crops.

        source "out-of-fold": each training crop is scored by a teacher fitted without it
        (cross-fitting inside the training part, grouped by observer).
        source "in-sample": the teacher scores the crops it was fitted on.
        The validation logits always come from the teacher fitted on the whole training part.
        """
        tr, va = folds[fold]
        full = _probe(tr)
        val_logits = full.decision_function(teacher_feats[va])
        if source == "in-sample":
            return full.decision_function(teacher_feats[tr]), val_logits
        train_logits = np.zeros((len(tr), 4), dtype=np.float32)
        inner = StratifiedGroupKFold(n_splits=INNER_FOLDS, shuffle=True, random_state=seed)
        for a, b in inner.split(np.zeros(len(tr)), y[tr], groups[tr]):
            train_logits[b] = _probe(tr[a]).decision_function(teacher_feats[tr[b]])
        return train_logits, val_logits

    def teacher_f1(fold):
        _, va = folds[fold]
        _, val_logits = teacher_logits(fold, "in-sample")
        return f1_score(y[va], val_logits.argmax(1), average="macro")

    return teacher_f1, teacher_logits


@app.cell
def _(
    ALPHA,
    BATCH_SIZE,
    CLASSES,
    DEVICE,
    DROP_RATE,
    EPOCHS,
    F,
    HEAD_EPOCHS,
    HEAD_INIT_STD,
    HEAD_LR_MULT,
    LABEL_SMOOTHING,
    LR,
    NUM_WORKERS,
    OUT_DIR,
    STUDENTS,
    TEMPERATURE,
    T,
    WEIGHT_DECAY,
    accuracy_score,
    f1_score,
    folds,
    images,
    nn,
    np,
    teacher_logits,
    timm,
    torch,
    y,
):
    def make_transforms(name):
        """Same as 2_finetune_students.py: normalization from the model's own config."""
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
        def __init__(self, idx, tf, soft=None):
            self.idx, self.tf, self.soft = idx, tf, soft

        def __len__(self):
            return len(self.idx)

        def __getitem__(self, i):
            j = self.idx[i]
            soft = self.soft[i] if self.soft is not None else np.zeros(len(CLASSES), np.float32)
            return self.tf(images[j]), int(y[j]), torch.as_tensor(soft, dtype=torch.float32)

    def run_path(student, mode, source, fold, seed):
        tag = "baseline" if mode == "baseline" else f"distilled_{source}_T{TEMPERATURE}_a{ALPHA}"
        return OUT_DIR / f"{student}_{tag}_e{EPOCHS}_lr{LR}_s{seed}_f{fold}.npz"

    def loss_fn(logits, yb, soft_logits, alpha):
        """alpha = 0: the plain cross-entropy of the baseline. alpha > 0: the same hard term
        scaled by (1 - alpha) plus the temperature-softened KL to the teacher."""
        hard = F.cross_entropy(logits, yb, label_smoothing=LABEL_SMOOTHING)
        if alpha == 0:
            return hard
        soft = F.kl_div(
            F.log_softmax(logits / TEMPERATURE, dim=1),
            F.softmax(soft_logits / TEMPERATURE, dim=1),
            reduction="batchmean",
        ) * (TEMPERATURE**2)
        return (1 - alpha) * hard + alpha * soft

    @torch.no_grad()
    def evaluate(model, dl):
        model.eval()
        probs, losses, n = [], 0.0, 0
        for xb, yb, _ in dl:
            logits = model(xb.to(DEVICE))
            losses += F.cross_entropy(logits, yb.to(DEVICE), reduction="sum").item()
            n += len(yb)
            probs.append(logits.softmax(1).cpu().numpy())
        return losses / n, np.concatenate(probs)

    def train_run(student, mode, source, fold, seed, on_epoch=None):
        """One student on one fold. Same recipe for both modes; only the loss differs."""
        path = run_path(student, mode, source, fold, seed)
        if path.exists():
            return path
        tr_idx, va_idx = folds[fold]
        alpha = 0.0 if mode == "baseline" else ALPHA
        soft = teacher_logits(fold, source)[0] if alpha else None
        torch.manual_seed(seed * 100 + fold)
        np.random.seed(seed * 100 + fold)
        model = timm.create_model(
            STUDENTS[student], pretrained=True, num_classes=len(CLASSES), drop_rate=DROP_RATE
        )
        head_layer = model.get_classifier()
        nn.init.normal_(head_layer.weight, std=HEAD_INIT_STD)
        nn.init.zeros_(head_layer.bias)
        model.to(DEVICE)
        train_tf, eval_tf = make_transforms(student)
        tr_dl = torch.utils.data.DataLoader(
            CropDataset(tr_idx, train_tf, soft),
            batch_size=BATCH_SIZE,
            shuffle=True,
            drop_last=True,
            num_workers=NUM_WORKERS,
        )
        va_dl = torch.utils.data.DataLoader(
            CropDataset(va_idx, eval_tf), batch_size=64, num_workers=NUM_WORKERS
        )
        head = list(model.get_classifier().parameters())
        head_ids = {id(p) for p in head}
        backbone = [p for p in model.parameters() if id(p) not in head_ids]
        opt = torch.optim.AdamW(
            [{"params": backbone, "lr": LR}, {"params": head, "lr": LR * HEAD_LR_MULT}],
            weight_decay=WEIGHT_DECAY,
        )
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=[LR, LR * HEAD_LR_MULT], total_steps=EPOCHS * len(tr_dl), pct_start=0.15
        )
        hist = []
        for epoch in range(1, EPOCHS + 1):
            head_only = epoch <= HEAD_EPOCHS
            for p in backbone:
                p.requires_grad = not head_only
            if head_only:
                model.eval()
            else:
                model.train()
            running = 0.0
            for xb, yb, sb in tr_dl:
                opt.zero_grad()
                loss = loss_fn(model(xb.to(DEVICE)), yb.to(DEVICE), sb.to(DEVICE), alpha)
                loss.backward()
                opt.step()
                sched.step()
                running += loss.item()
            val_loss, probs = evaluate(model, va_dl)
            pred = probs.argmax(1)
            hist.append(
                [
                    epoch,
                    running / len(tr_dl),
                    val_loss,
                    accuracy_score(y[va_idx], pred),
                    f1_score(y[va_idx], pred, average="macro"),
                ]
            )
            if on_epoch:
                on_epoch(student, mode, fold, seed, hist[-1])
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        np.savez(path, idx=va_idx, probs=probs, hist=np.array(hist))
        return path

    return run_path, train_run


@app.cell
def _(N_SPLITS, STUDENTS, mo):
    run = mo.ui.run_button(label="Train", kind="success")
    picked = mo.ui.multiselect(list(STUDENTS), value=["mobilenetv3_large"], label="Students")
    n_folds = mo.ui.slider(1, N_SPLITS, value=N_SPLITS, label="Folds", show_value=True)
    n_seeds = mo.ui.slider(1, 5, value=3, label="Seeds per fold", show_value=True)
    source = mo.ui.dropdown(
        ["out-of-fold", "in-sample"], value="out-of-fold", label="Teacher logits"
    )
    mo.vstack(
        [
            mo.hstack([picked, source], justify="start", gap=2),
            mo.hstack([n_folds, n_seeds, run], justify="start", gap=2),
        ]
    )
    return n_folds, n_seeds, picked, run, source


@app.cell
def _(EPOCHS, mo, n_folds, n_seeds, picked, run, run_path, source, train_run):
    # Not gated with mo.stop: the analysis below also shows runs cached earlier.
    trained = 0
    if run.value:
        _jobs = [
            (_s, _m, _f, _seed)
            for _s in picked.value
            for _f in range(n_folds.value)
            for _seed in range(n_seeds.value)
            for _m in ("baseline", "distilled")
        ]
        _todo = [j for j in _jobs if not run_path(j[0], j[1], source.value, j[2], j[3]).exists()]

        def _on_epoch(student, mode, fold, seed, row):
            print(
                f"{student} {mode} fold {fold} seed {seed} epoch {row[0]:.0f}/{EPOCHS}: "
                f"train {row[1]:.3f} val {row[2]:.3f} acc {row[3]:.3f} F1 {row[4]:.3f}"
            )

        with mo.status.progress_bar(total=max(len(_todo), 1), title="Training") as _bar:
            for _s, _m, _f, _seed in _jobs:
                if (_s, _m, _f, _seed) in _todo:
                    train_run(_s, _m, source.value, _f, _seed, _on_epoch)
                    trained += 1
                    _bar.update(subtitle=f"{_s} {_m} fold {_f} seed {_seed} done")
    return (trained,)


@app.cell
def _(
    NOISE_MARGIN,
    STUDENTS,
    f1_score,
    folds,
    mo,
    np,
    pd,
    run_path,
    source,
    teacher_f1,
    trained,
    y,
):
    assert trained >= 0  # rerun after each training

    rows, hist_rows = [], []
    for _student in STUDENTS:
        for _fold in range(len(folds)):
            for _seed in range(5):
                _pb = run_path(_student, "baseline", source.value, _fold, _seed)
                _pd = run_path(_student, "distilled", source.value, _fold, _seed)
                if not (_pb.exists() and _pd.exists()):
                    continue
                _zb, _zd = np.load(_pb), np.load(_pd)
                _va = _zb["idx"]
                _f1b = f1_score(y[_va], _zb["probs"].argmax(1), average="macro")
                _f1d = f1_score(y[_va], _zd["probs"].argmax(1), average="macro")
                rows.append(
                    {
                        "student": _student,
                        "fold": _fold,
                        "seed": _seed,
                        "baseline": _f1b,
                        "distilled": _f1d,
                        "diff": _f1d - _f1b,
                    }
                )
                for _mode, _z in (("baseline", _zb), ("distilled", _zd)):
                    for _r in _z["hist"]:
                        hist_rows.append(
                            {
                                "student": _student,
                                "mode": _mode,
                                "fold": _fold,
                                "seed": _seed,
                                "epoch": _r[0],
                                "train_loss": _r[1],
                                "val_loss": _r[2],
                                "val_f1": _r[4],
                            }
                        )
    results = pd.DataFrame(rows)
    hist = pd.DataFrame(hist_rows)

    if results.empty:
        mo.output.replace(mo.md("No finished pair yet. Pick a student and press **Train**."))
        verdict = None
    else:
        results["teacher"] = results["fold"].map(teacher_f1)
        # average the seeds of a fold first: the folds, not the seeds, are the independent units
        per_fold = results.groupby(["student", "fold"])[
            ["baseline", "distilled", "diff", "teacher"]
        ].mean()
        _lines = []
        for _student, _g in per_fold.groupby("student"):
            _mean, _sd = _g["diff"].mean(), _g["diff"].std(ddof=1) if len(_g) > 1 else float("nan")
            _wins = int((_g["diff"] > 0).sum())
            if _mean >= NOISE_MARGIN:
                _call = "**a signal**: distillation helps by more than the noise margin"
            elif _mean <= -NOISE_MARGIN:
                _call = "**it hurts** by more than the noise margin"
            else:
                _call = "**no detectable effect** (inside the noise margin)"
            _lines.append(
                f"- `{_student}`: baseline {_g['baseline'].mean():.3f}, distilled "
                f"{_g['distilled'].mean():.3f}, teacher {_g['teacher'].mean():.3f}. "
                f"Mean paired difference **{_mean:+.3f}** (sd across folds {_sd:.3f}), distilled "
                f"better on {_wins}/{len(_g)} folds: {_call}."
            )
        verdict = "\n".join(_lines)
        mo.output.replace(
            mo.vstack(
                [
                    mo.md(
                        f"## Result (teacher logits: {source.value}, {results['seed'].nunique()} seed(s), "
                        f"noise margin {NOISE_MARGIN})\n\n{verdict}\n\n"
                        "Macro-F1 on the validation crops, mean over the seeds of each fold."
                    ),
                    per_fold.round(3),
                ]
            )
        )
    return hist, per_fold, results, verdict


@app.cell
def _(mo, per_fold, plt, results, sns):
    mo.stop(results.empty)
    _fig, _axes = plt.subplots(1, 2, figsize=(12, 4.2))
    _long = per_fold.reset_index().melt(
        id_vars=["student", "fold"], value_vars=["baseline", "distilled"], var_name="mode"
    )
    sns.lineplot(
        data=_long, x="mode", y="value", hue="student", units="fold", estimator=None,
        marker="o", ax=_axes[0], legend="brief",
    )  # fmt: skip
    _axes[0].set_title("Paired macro-F1 per fold (one line = one fold)")
    _axes[0].set_xlabel("")
    sns.stripplot(data=results, x="student", y="diff", hue="fold", size=7, ax=_axes[1])
    _axes[1].axhline(0, color="k", lw=1)
    _axes[1].set_title("Distilled minus baseline, per fold and seed")
    _axes[1].legend(title="fold", fontsize=8)
    _fig.tight_layout()
    mo.vstack([mo.md("## Paired comparison"), _fig])
    return


@app.cell
def _(hist, mo, plt, sns):
    mo.stop(hist.empty)
    _fig, _axes = plt.subplots(1, 2, figsize=(12, 3.8))
    sns.lineplot(data=hist, x="epoch", y="val_f1", hue="mode", style="student", ax=_axes[0])
    _axes[0].set_title("Validation macro-F1 per epoch")
    _axes[0].set_ylim(0, 1)
    sns.lineplot(data=hist, x="epoch", y="val_loss", hue="mode", style="student", ax=_axes[1])
    _axes[1].set_title("Validation loss per epoch")
    _fig.tight_layout()
    mo.vstack(
        [
            mo.md(
                "## Curves\n\nThe distilled run optimises a different loss, so compare the "
                "**validation** curves, which are computed the same way for both."
            ),
            _fig,
        ]
    )
    return


@app.cell
def _(folds, mo, np, pd, plt, sns, teacher_logits):
    # Why the in-sample teacher is a poor source of soft labels: it is almost certain on the
    # crops it was fitted on, the out-of-fold teacher is not.
    def _maxprob(logits):
        e = np.exp(logits - logits.max(1, keepdims=True))
        return (e / e.sum(1, keepdims=True)).max(1)

    _conf = pd.concat(
        [
            pd.DataFrame(
                {"max probability": _maxprob(teacher_logits(0, src)[0]), "teacher logits": src}
            )
            for src in ("in-sample", "out-of-fold")
        ]
    )
    _fig, _ax = plt.subplots(figsize=(7, 3.6))
    sns.histplot(
        data=_conf, x="max probability", hue="teacher logits", bins=20, element="step", ax=_ax
    )
    _ax.set_title(f"Teacher confidence on the training crops of fold 0 ({len(folds[0][0])} crops)")
    _fig.tight_layout()
    mo.vstack(
        [
            mo.md(
                "## Teacher confidence\n\nThe closer the in-sample curve is to 1.0 everywhere, "
                "the less the soft labels differ from the hard labels."
            ),
            _fig,
        ]
    )
    return


if __name__ == "__main__":
    app.run()
