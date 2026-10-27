import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import importlib.util
    import shutil
    import subprocess
    import sys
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
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return (
        Image,
        LogisticRegression,
        Path,
        StandardScaler,
        StratifiedGroupKFold,
        accuracy_score,
        f1_score,
        importlib,
        make_pipeline,
        mo,
        np,
        pd,
        plt,
        shutil,
        sns,
        subprocess,
        sys,
        time,
        timm,
        torch,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Export to ONNX and LiteRT

    Checks, for each student, that the model **converts**, that the converted model gives **the same answers** as PyTorch, and what **size** and **speed** it has in each format. The app runs the models with LiteRT (the new name of TensorFlow Lite; the files keep the `.tflite` extension), and the README asks for ONNX and TFLite/LiteRT.

    Formats compared: PyTorch fp32 (reference), ONNX fp32, LiteRT float32, float16, dynamic-range int8 (weights only) and full-integer int8 (weights and activations, calibrated on training crops). The conversion goes ONNX to `.tflite` with `onnx2tf`, and the models are run with the `ai-edge-litert` interpreter.

    **What is exported here is a stand-in.** The model is the pretrained backbone plus a linear head trained on its frozen features (the linear probe), because the fine-tuned weights are not saved yet. It is a real classifier, so the accuracy change after quantization is meaningful for the backbone. When a fine-tuned or distilled model exists, replace `build_model`.

    The export tools (ONNX, onnx2tf, TensorFlow, the LiteRT interpreter) are regular project dependencies. The input of every exported model is an RGB image in `[0, 1]`, and the mean and std are baked into the model, so the app only has to scale pixels to `[0, 1]`.

    Latencies are measured on this x86 CPU. Int8 is often *slower* than float on a desktop CPU and faster on a phone, so use them only to compare formats roughly, never as phone numbers.
    """)


@app.cell
def _(importlib, mo):
    _needed = ["onnx", "onnxruntime", "onnx2tf", "tensorflow", "ai_edge_litert"]
    _missing = [m for m in _needed if importlib.util.find_spec(m) is None]
    mo.stop(
        bool(_missing),
        mo.md(
            f"Missing packages: `{', '.join(_missing)}`. Run `uv sync --extra cpu` (or `rocm`, `cu128`) and reopen."
        ),
    )


@app.cell
def _(Path):
    # --- Parameters ---------------------------------------------------------
    ROOT = Path(__file__).resolve().parents[2] / "data"
    CROP_DIR = ROOT / "interim" / "inat_crops"
    FEAT_DIR = ROOT / "interim" / "features"
    EXPORT_DIR = ROOT / "interim" / "export"
    REVIEW_CSV = ROOT / "curation" / "inat_review.csv"
    CLASSES = ["feral_pigeon", "wood_pigeon", "collared_dove", "other"]
    MODELS = {
        "mobilenetv3_large": "mobilenetv3_large_100.ra_in1k",
        "efficientnet_lite0": "tf_efficientnet_lite0.in1k",
        "mobilenetv4_conv_small": "mobilenetv4_conv_small.e2400_r224_in1k",
    }
    N_CALIB = 200  # training crops used to calibrate the int8 quantization
    N_LATENCY = 50  # timed runs per format
    N_THREADS = 4
    SEED = 0
    return (
        CLASSES,
        CROP_DIR,
        EXPORT_DIR,
        FEAT_DIR,
        MODELS,
        N_CALIB,
        N_LATENCY,
        N_THREADS,
        REVIEW_CSV,
        SEED,
    )


@app.cell
def _(
    CLASSES,
    CROP_DIR,
    FEAT_DIR,
    Image,
    MODELS,
    N_CALIB,
    REVIEW_CSV,
    SEED,
    StratifiedGroupKFold,
    np,
    pd,
):
    # Same selection, ordering and first fold as the other notebooks.
    meta = pd.read_csv(CROP_DIR / "metadata.csv")
    meta = meta[meta["crop"].notna()]
    if REVIEW_CSV.exists():
        _review = pd.read_csv(REVIEW_CSV)
        meta = meta[~meta["file"].isin(_review.loc[_review["decision"] != "keep", "file"])]
    meta = meta.sort_values("file").reset_index(drop=True)
    y = meta["label"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    train_idx, val_idx = next(
        iter(
            StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(
                np.zeros(len(y)), y, meta["observer"].to_numpy()
            )
        )
    )

    def load_images(idx, size=224):
        """RGB crops as float32 NHWC in [0, 1]."""
        return np.stack(
            [
                np.asarray(
                    Image.open(CROP_DIR / meta["crop"][i]).convert("RGB").resize((size, size)),
                    dtype=np.float32,
                )
                / 255.0
                for i in idx
            ]
        )

    x_val = load_images(val_idx)
    _calib_idx = np.random.default_rng(SEED).choice(train_idx, N_CALIB, replace=False)
    x_calib = load_images(_calib_idx)

    def cached_features(name):
        _path = FEAT_DIR / f"{name}_crop.npz"
        if not _path.exists():
            return None
        _z = np.load(_path, allow_pickle=False)
        _d = dict(zip(_z["files"].tolist(), _z["feats"]))
        return np.stack([_d[f] for f in meta["crop"]])

    available = {n: h for n, h in MODELS.items() if cached_features(n) is not None}
    print(
        f"{len(train_idx)} train / {len(val_idx)} validation crops. "
        f"Models with cached features: {list(available)}"
    )
    return available, cached_features, train_idx, val_idx, x_calib, x_val, y


@app.cell
def _(
    LogisticRegression,
    StandardScaler,
    cached_features,
    make_pipeline,
    timm,
    torch,
    train_idx,
    y,
):
    class Exported(torch.nn.Module):
        """RGB in [0, 1], NCHW -> class probabilities. Normalization is inside."""

        def __init__(self, backbone, head, mean, std):
            super().__init__()
            self.backbone, self.head = backbone, head
            self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

        def forward(self, x):
            return self.head(self.backbone((x - self.mean) / self.std)).softmax(-1)

    def build_model(name, hub_id):
        """Pretrained backbone + a linear head fitted on its frozen features (train fold)."""
        backbone = timm.create_model(hub_id, pretrained=True, num_classes=0).eval()
        cfg = backbone.pretrained_cfg
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.1))
        clf.fit(cached_features(name)[train_idx], y[train_idx])
        scaler, lr = clf[0], clf[1]
        # fold the standardization into the linear layer: w.((x - m) / s) + b
        weight = lr.coef_ / scaler.scale_
        bias = lr.intercept_ - (lr.coef_ * (scaler.mean_ / scaler.scale_)).sum(1)
        head = torch.nn.Linear(weight.shape[1], weight.shape[0])
        head.weight.data = torch.tensor(weight, dtype=torch.float32)
        head.bias.data = torch.tensor(bias, dtype=torch.float32)
        return Exported(backbone, head, cfg["mean"], cfg["std"]).eval()

    return (build_model,)


@app.cell
def _(
    EXPORT_DIR,
    Image,
    N_CALIB,
    available,
    build_model,
    mo,
    np,
    shutil,
    subprocess,
    sys,
    time,
    torch,
    x_calib,
):
    from pathlib import Path as _Path

    def export_onnx(name, model):
        path = EXPORT_DIR / name / "model.onnx"
        if path.exists():
            return path
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.onnx.export(
            model,
            torch.zeros(1, 3, 224, 224),
            str(path),
            input_names=["images"],
            output_names=["probs"],
            opset_version=17,
            dynamo=False,
        )
        return path

    def export_tflite(name):
        """ONNX -> LiteRT (.tflite) variants with onnx2tf. Returns the folder with the .tflite files."""
        folder = EXPORT_DIR / name
        out = folder / "tf"
        if (out / "model_float32.tflite").exists():
            return out
        np.save(folder / "calib.npy", x_calib[:N_CALIB])
        # onnx2tf looks for this sample file in its working directory and, if missing,
        # downloads a pickled one from GitHub that numpy 2 refuses to load. Give it a plain
        # float32 array made from our own crops.
        np.save(
            folder / "calibration_image_sample_data_20x128x128x3_float32.npy",
            np.stack(
                [
                    np.asarray(
                        Image.fromarray((x * 255).astype(np.uint8)).resize((128, 128)),
                        dtype=np.float32,
                    )
                    / 255.0
                    for x in x_calib[:20]
                ]
            ),
        )
        exe = shutil.which("onnx2tf") or str(_Path(sys.executable).parent / "onnx2tf")
        res = subprocess.run(
            [
                exe, "-i", "model.onnx", "-o", "tf", "-oiqt",
                "-cind", "images", "calib.npy", "[[[[0.,0.,0.]]]]", "[[[[1.,1.,1.]]]]",
                "-n",
            ],
            capture_output=True,
            text=True,
            cwd=str(folder),
        )  # fmt: skip
        if res.returncode:
            raise RuntimeError(
                f"onnx2tf failed for {name}:\n{res.stdout[-1500:]}\n{res.stderr[-1500:]}"
            )
        return out

    # name -> (torch model, onnx path, folder of tflite files, seconds spent converting)
    exports, failures = {}, {}
    for _name, _hub in mo.status.progress_bar(list(available.items()), title="Exporting"):
        _t0 = time.perf_counter()
        try:
            _model = build_model(_name, _hub)
            _onnx = export_onnx(_name, _model)
            _tf = export_tflite(_name)
            exports[_name] = (_model, _onnx, _tf, time.perf_counter() - _t0)
        except Exception as _e:  # noqa: BLE001 - a model that does not convert is a result
            failures[_name] = str(_e)[:600]
    mo.md(
        f"Exported: **{', '.join(exports) or 'none'}**."
        + "".join(f"\n\n**Failed** `{k}`: `{v}`" for k, v in failures.items())
    )
    return exports, failures


@app.cell
def _(N_LATENCY, N_THREADS, exports, mo, np, time, torch, x_val):
    import onnxruntime as ort
    from ai_edge_litert.interpreter import Interpreter

    torch.set_num_threads(N_THREADS)

    def run_torch(model, x):
        with torch.no_grad():
            return np.concatenate(
                [
                    model(torch.from_numpy(x[i : i + 1]).permute(0, 3, 1, 2)).numpy()
                    for i in range(len(x))
                ]
            )

    def run_onnx(path, x):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = N_THREADS
        sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        return lambda one: sess.run(None, {"images": one.transpose(0, 3, 1, 2)})[0]

    def tflite_runner(path):
        it = Interpreter(model_path=str(path), num_threads=N_THREADS)
        it.allocate_tensors()
        i, o = it.get_input_details()[0], it.get_output_details()[0]

        def run(one):
            if i["dtype"] != np.float32:  # int8 input: quantize with the model's scale
                scale, zero = i["quantization"]
                info = np.iinfo(i["dtype"])
                one = np.clip(np.round(one / scale + zero), info.min, info.max).astype(i["dtype"])
            it.set_tensor(i["index"], one)
            it.invoke()
            out = it.get_tensor(o["index"])
            if o["dtype"] != np.float32:
                scale, zero = o["quantization"]
                out = (out.astype(np.float32) - zero) * scale
            return out

        return run, it

    def evaluate(runner, x):
        """Probabilities on all of x, and the median time of one image in ms."""
        probs = np.concatenate([runner(x[i : i + 1]) for i in range(len(x))])
        times = []
        for k in range(N_LATENCY):
            t0 = time.perf_counter()
            runner(x[k % len(x) : k % len(x) + 1])
            times.append((time.perf_counter() - t0) * 1000)
        return probs, float(np.median(times))

    TFLITE_VARIANTS = {
        "litert float32": "model_float32.tflite",
        "litert float16": "model_float16.tflite",
        "litert int8 weights": "model_dynamic_range_quant.tflite",
        "litert int8 full": "model_integer_quant.tflite",
        "litert int8 full, int8 I/O": "model_full_integer_quant.tflite",
    }

    results, ops_by_model = {}, {}
    for _name, (_model, _onnx, _tf, _) in mo.status.progress_bar(
        list(exports.items()), title="Evaluating formats"
    ):
        _runners = {
            "pytorch fp32": lambda one, m=_model: run_torch(m, one),
            "onnx fp32": run_onnx(_onnx, x_val),
        }
        _sizes = {"pytorch fp32": None, "onnx fp32": _onnx.stat().st_size / 1e6}
        for _label, _file in TFLITE_VARIANTS.items():
            _runner, _it = tflite_runner(_tf / _file)
            _runners[_label] = _runner
            _sizes[_label] = (_tf / _file).stat().st_size / 1e6
            if _label == "litert float32":
                ops_by_model[_name] = sorted({d["op_name"] for d in _it._get_ops_details()})
        for _label, _runner in _runners.items():
            _probs, _ms = evaluate(_runner, x_val)
            results[(_name, _label)] = (_probs, _ms, _sizes[_label])
    return TFLITE_VARIANTS, ops_by_model, results


@app.cell
def _(accuracy_score, f1_score, mo, np, pd, results, val_idx, y):
    _rows = []
    for (_name, _fmt), (_probs, _ms, _mb) in results.items():
        _ref = results[(_name, "pytorch fp32")][0]
        _pred = _probs.argmax(1)
        _rows.append(
            {
                "model": _name,
                "format": _fmt,
                "size_MB": _mb,
                "ms_per_image": _ms,
                "macro_F1": f1_score(y[val_idx], _pred, average="macro"),
                "accuracy": accuracy_score(y[val_idx], _pred),
                "agree_with_torch": float((_pred == _ref.argmax(1)).mean()),
                "max_prob_diff": float(np.abs(_probs - _ref).max()),
            }
        )
    table = pd.DataFrame(_rows)
    mo.vstack(
        [
            mo.md(
                "## Results\n\n`agree_with_torch` is the share of images with the same predicted "
                "class as PyTorch. `max_prob_diff` is the largest gap in a class probability. "
                "`macro_F1` is on the validation crops of fold 0."
            ),
            table.round(3),
        ]
    )
    return (table,)


@app.cell
def _(mo, plt, sns, table):
    _fig, _axes = plt.subplots(1, 3, figsize=(15, 4.2))
    sns.barplot(data=table, y="format", x="macro_F1", hue="model", ax=_axes[0])
    _axes[0].set_xlim(0, 1)
    _axes[0].set_title("Macro-F1 by format")
    sns.barplot(
        data=table.dropna(subset=["size_MB"]), y="format", x="size_MB", hue="model", ax=_axes[1]
    )
    _axes[1].set_title("File size (MB)")
    _axes[1].legend_.remove()
    sns.barplot(data=table, y="format", x="ms_per_image", hue="model", ax=_axes[2])
    _axes[2].set_title("ms per image (this CPU)")
    _axes[2].legend_.remove()
    for _ax in _axes[1:]:
        _ax.set_ylabel("")
        _ax.set_yticklabels([])
    _fig.tight_layout()
    mo.vstack([mo.md("## Accuracy, size and speed by format"), _fig])


@app.cell
def _(mo, ops_by_model, pd):
    _all = sorted({op for ops in ops_by_model.values() for op in ops})
    _ops = pd.DataFrame(
        {m: [op in ops for op in _all] for m, ops in ops_by_model.items()}, index=_all
    )
    _flex = [op for op in _all if "flex" in op.lower() or "custom" in op.lower()]
    mo.vstack(
        [
            mo.md(
                "## Operations in the LiteRT float32 model\n\n"
                + (
                    f"**Flex or custom operations found: {_flex}.** They need extra runtime libraries on the phone."
                    if _flex
                    else "No Flex or custom operation: everything is a built-in LiteRT operation."
                )
                + " `DELEGATE` is the XNNPACK CPU delegate that the interpreter applied here."
            ),
            _ops,
        ]
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## How to read this

    - **Converts, and `agree_with_torch` is 1.0 and `max_prob_diff` near 0 for ONNX and LiteRT float32:** the conversion itself is exact. Anything else is a conversion bug.
    - **float16:** half the size, usually the same answers.
    - **int8:** a quarter of the size. Here the accuracy can drop: that is the "at most 2 points lost" target of the README. Compare `macro_F1` to the PyTorch row. With ~125 validation crops one image is ~0.8 point, so differences under 2 points are noise.
    - **"int8 full" has float input and output** (the app sends a float image). "int8 I/O" has int8 input and output, which needs the app to quantize the image itself.
    - Size and speed only matter among models that keep their accuracy after conversion.
    """)


if __name__ == "__main__":
    app.run()
