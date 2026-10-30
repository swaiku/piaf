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
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from transformers import AutoModel

    return (
        AutoModel,
        Image,
        LogisticRegression,
        Path,
        StandardScaler,
        StratifiedGroupKFold,
        accuracy_score,
        cross_val_predict,
        f1_score,
        make_pipeline,
        mo,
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
    # Candidate teachers and students

    Compares the candidate backbones on the iNaturalist crops with a **linear probe**: frozen pretrained features, then a logistic regression, scored with 5-fold cross-validation grouped by observer.

    This is a cheap proxy, not the final accuracy. A linear probe ranks how separable the species already are in each feature space. Fine-tuning and distillation come later and will score higher. Size and latency are measured on this CPU, so read them as relative numbers, not as phone numbers.
    """)


@app.cell
def _(Path, sns, torch):
    # --- Parameters ---------------------------------------------------------
    ROOT = Path(__file__).resolve().parents[2] / "data"
    RAW_DIR = ROOT / "raw" / "inat"
    CROP_DIR = ROOT / "interim" / "inat_crops"
    FEAT_DIR = ROOT / "interim" / "features"
    REVIEW_CSV = ROOT / "curation" / "inat_review.csv"  # manual review, see 3_review_images.py
    CLASSES = ["feral_pigeon", "wood_pigeon", "collared_dove", "other"]
    # name -> (kind, hub id, role). `hf` = Hugging Face DINOv2, `timm` = timm model.
    CANDIDATES = {
        "dinov2_small": ("hf", "facebook/dinov2-small", "teacher"),
        "dinov2_base": ("hf", "facebook/dinov2-base", "teacher"),
        "efficientnet_lite0": ("timm", "tf_efficientnet_lite0.in1k", "student"),
        "mobilenetv3_large": ("timm", "mobilenetv3_large_100.ra_in1k", "student"),
        # conv variant (no attention): the hybrid ones are harder to export to TFLite
        "mobilenetv4_conv_small": ("timm", "mobilenetv4_conv_small.e2400_r224_in1k", "student"),
        "mobilenetv4_conv_medium": ("timm", "mobilenetv4_conv_medium.e500_r224_in1k", "student"),
    }
    SEED = 0
    N_SPLITS = 5
    sns.set_theme(style="whitegrid", context="notebook")
    torch.set_num_threads(8)
    # On ROCm, PyTorch reports an AMD GPU as `cuda`.
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    return (
        CANDIDATES,
        CLASSES,
        CROP_DIR,
        DEVICE,
        FEAT_DIR,
        N_SPLITS,
        RAW_DIR,
        REVIEW_CSV,
        SEED,
    )


@app.cell
def _(CLASSES, CROP_DIR, REVIEW_CSV, pd):
    meta = pd.read_csv(CROP_DIR / "metadata.csv")
    meta = meta[meta["crop"].notna()]
    # drop what the manual review rejected (feathers, other birds, bad crops)
    if REVIEW_CSV.exists():
        _review = pd.read_csv(REVIEW_CSV)
        meta = meta[~meta["file"].isin(_review.loc[_review["decision"] != "keep", "file"])]
    meta = meta.sort_values("file").reset_index(drop=True)
    y = meta["label"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    groups = meta["observer"].to_numpy()
    meta["label"].value_counts()
    return groups, meta, y


@app.cell
def _(AutoModel, CANDIDATES, DEVICE, Image, np, timm, torch):
    IMAGENET = np.array([[0.485, 0.456, 0.406], [0.229, 0.224, 0.225]], dtype=np.float32)

    def norm_for(name):
        """(mean, std) the model was pretrained with. tf_efficientnet_lite0 uses 0.5/0.5."""
        kind, hub_id, _ = CANDIDATES[name]
        if kind == "hf":
            return IMAGENET
        cfg = timm.create_model(hub_id, pretrained=False).pretrained_cfg
        return np.array([cfg["mean"], cfg["std"]], dtype=np.float32)

    def load_backbone(name, device=DEVICE):
        kind, hub_id, _ = CANDIDATES[name]
        if kind == "hf":
            m = AutoModel.from_pretrained(hub_id).eval().to(device)
            return m, lambda x: m(pixel_values=x).pooler_output
        m = timm.create_model(hub_id, pretrained=True, num_classes=0).eval().to(device)
        return m, m

    def to_tensor(paths, root, norm, size=224):
        mean, std = norm
        arr = [
            (
                np.asarray(
                    Image.open(root / p).convert("RGB").resize((size, size), Image.BICUBIC),
                    dtype=np.float32,
                )
                / 255.0
                - mean
            )
            / std
            for p in paths
        ]
        return torch.from_numpy(np.stack(arr)).permute(0, 3, 1, 2)

    return IMAGENET, load_backbone, norm_for, to_tensor


@app.cell
def _(
    CANDIDATES,
    CROP_DIR,
    DEVICE,
    FEAT_DIR,
    IMAGENET,
    RAW_DIR,
    load_backbone,
    meta,
    norm_for,
    np,
    to_tensor,
    torch,
):
    FEAT_DIR.mkdir(parents=True, exist_ok=True)

    def extract(name, files, root, tag):
        """Features for `files`, cached by file name so a changed dataset only recomputes
        the images that are new. The cache also stores the normalization it was computed
        with: a cache made with another normalization is discarded (caches written before
        this check always used the ImageNet values)."""
        norm = norm_for(name)
        cache = FEAT_DIR / f"{name}_{tag}.npz"
        known = {}
        if cache.exists():
            _z = np.load(cache, allow_pickle=False)
            _old_norm = _z["norm"] if "norm" in _z.files else IMAGENET
            if np.allclose(_old_norm, norm):
                known = dict(zip(_z["files"].tolist(), _z["feats"]))
        missing = [f for f in files if f not in known]
        if missing:
            _, fwd = load_backbone(name)
            for i in range(0, len(missing), 32):
                batch = missing[i : i + 32]
                with torch.no_grad():
                    out = fwd(to_tensor(batch, root, norm).to(DEVICE)).cpu().numpy()
                known.update(zip(batch, out))
            np.savez(
                cache,
                files=np.array(list(known)),
                feats=np.stack(list(known.values())),
                norm=norm,
            )
        return np.stack([known[f] for f in files])

    crop_files = meta["crop"].tolist()
    feats_crop = {n: extract(n, crop_files, CROP_DIR, "crop") for n in CANDIDATES}
    # control: the same images, uncropped and squashed to a square
    feats_whole = extract("dinov2_small", meta["file"].tolist(), RAW_DIR, "whole")
    {n: f.shape for n, f in feats_crop.items()}
    return feats_crop, feats_whole


@app.cell
def _(
    LogisticRegression,
    N_SPLITS,
    SEED,
    StandardScaler,
    StratifiedGroupKFold,
    accuracy_score,
    cross_val_predict,
    f1_score,
    feats_crop,
    feats_whole,
    groups,
    make_pipeline,
    pd,
    y,
):
    cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    def probe(X):
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.1))
        proba = cross_val_predict(clf, X, y, groups=groups, cv=cv, method="predict_proba")
        pred = proba.argmax(1)
        return proba, accuracy_score(y, pred), f1_score(y, pred, average="macro")

    probas, rows = {}, []
    for _n, _X in feats_crop.items():
        probas[_n], _acc, _f1 = probe(_X)
        rows.append({"model": _n, "input": "crop", "accuracy": _acc, "macro_f1": _f1})
    _, _acc, _f1 = probe(feats_whole)
    rows.append(
        {"model": "dinov2_small", "input": "whole image", "accuracy": _acc, "macro_f1": _f1}
    )
    scores = pd.DataFrame(rows)
    scores.round(3)
    return probas, scores


@app.cell
def _(mo, plt, scores, sns):
    fig1, ax1 = plt.subplots(figsize=(8, 3.8))
    sns.barplot(data=scores, y="model", x="macro_f1", hue="input", ax=ax1)
    ax1.set_title("Linear probe, macro-F1 (5-fold, grouped by observer)")
    ax1.set_xlim(0, 1)
    fig1.tight_layout()
    mo.vstack([mo.md("## Accuracy of the features"), fig1])


@app.cell
def _(CANDIDATES, CLASSES, accuracy_score, mo, plt, probas, sns, y):
    from sklearn.metrics import confusion_matrix

    best_teacher = max(
        (n for n, v in CANDIDATES.items() if v[2] == "teacher"),
        key=lambda n: accuracy_score(y, probas[n].argmax(1)),
    )
    cm = confusion_matrix(y, probas[best_teacher].argmax(1), normalize="true")
    fig2, ax2 = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        cbar=False,
        ax=ax2,
        xticklabels=CLASSES,
        yticklabels=CLASSES,
    )
    ax2.set_title(f"Confusion matrix, {best_teacher} (row-normalised)")
    ax2.tick_params(axis="x", rotation=30)
    fig2.tight_layout()
    mo.vstack([mo.md("## Where the best teacher confuses species"), fig2])
    return (best_teacher,)


@app.cell
def _(best_teacher, mo, np, pd, plt, probas, sns, y):
    # Abstention: answer `other` when the top probability is under the threshold.
    # Coverage = share of crops that keep their predicted species.
    # Precision = share of the kept answers that are right.
    p = probas[best_teacher]
    conf, pred = p.max(1), p.argmax(1)
    rows2 = []
    for t in np.linspace(0.3, 0.95, 14):
        kept = conf >= t
        rows2.append(
            {
                "threshold": t,
                "coverage": kept.mean(),
                "precision": (pred[kept] == y[kept]).mean() if kept.any() else np.nan,
            }
        )
    curve = pd.DataFrame(rows2)
    fig3, ax3 = plt.subplots(figsize=(6.5, 4))
    sns.lineplot(
        data=curve.melt("threshold"), x="threshold", y="value", hue="variable", marker="o", ax=ax3
    )
    ax3.set_title(f"Abstention trade-off, {best_teacher}")
    ax3.set_ylim(0, 1.02)
    fig3.tight_layout()
    mo.vstack([mo.md("## Abstention"), fig3])


@app.cell
def _(CANDIDATES, load_backbone, np, pd, time, torch):
    def count_params(m):
        return sum(p.numel() for p in m.parameters()) / 1e6

    cost_rows = []
    _x = torch.randn(1, 3, 224, 224)
    for _n in CANDIDATES:
        _m, _fwd = load_backbone(_n, device="cpu")  # latency is measured on the CPU
        with torch.no_grad():
            for _ in range(3):
                _fwd(_x)
            _times = []
            for _ in range(20):
                _t0 = time.perf_counter()
                _fwd(_x)
                _times.append((time.perf_counter() - _t0) * 1000)
        _mp = count_params(_m)
        cost_rows.append(
            {
                "model": _n,
                "role": CANDIDATES[_n][2],
                "params_M": _mp,
                "fp32_MB": _mp * 4,
                "int8_MB_est": _mp,
                "cpu_ms_median": float(np.median(_times)),
            }
        )
    cost = pd.DataFrame(cost_rows)
    cost.round(1)
    return (cost,)


@app.cell
def _(cost, mo, plt, scores, sns):
    best_f1 = scores[scores["input"] == "crop"].set_index("model")["macro_f1"]
    plot_df = cost.assign(macro_f1=cost["model"].map(best_f1))
    fig4, ax4 = plt.subplots(figsize=(7, 4.5))
    sns.scatterplot(
        data=plot_df,
        x="cpu_ms_median",
        y="macro_f1",
        hue="role",
        size="fp32_MB",
        sizes=(80, 500),
        ax=ax4,
    )
    for _, r in plot_df.iterrows():
        ax4.annotate(
            r["model"],
            (r["cpu_ms_median"], r["macro_f1"]),
            textcoords="offset points",
            xytext=(8, 6),
            fontsize=9,
        )
    ax4.set_xscale("log")
    ax4.set_title("Accuracy against CPU latency (bubble = fp32 size)")
    fig4.tight_layout()
    mo.vstack([mo.md("## Accuracy, size and latency"), fig4])


if __name__ == "__main__":
    app.run()
