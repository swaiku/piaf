"""Export the distilled student to LiteRT and check it against PyTorch (stage `export_student`).

The exported model follows the contract (contracts/README.md, Classifier): input 1 x 224 x 224 x 3,
RGB in [0, 1], channels last, float32; the backbone's normalization and the softmax are inside.
Variants, all post-training: float32 (the plain conversion), float16 and dynamic-range int8 (int8
weights, float activations). The full-integer model is left out: it takes an int8 image, and the
manifest and the app take a float one.

For each variant, on valid and on the frozen test set: the share of crops with the same class as
PyTorch, the largest probability gap, accuracy and macro-F1, and the file size. The limits are in
params.yaml (`export_student`). Nothing is chosen here: the test set only reports.

Writes outputs/export/*.tflite and metrics/export_student.json, and logs one MLflow run.

Run: uv run dvc repro export_student
"""

import json
import sys
from pathlib import Path

import mlflow
import numpy as np
import timm
import torch
import yaml
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from utils.species import CLASSES, CROP_DIR, load_crops
from utils.tracking import init_mlflow, lineage

STUDENT_DIR = ROOT / "outputs" / "distill"
OUT_DIR = ROOT / "outputs" / "export"
METRICS_JSON = ROOT / "metrics" / "export_student.json"
VARIANTS = ("float32", "float16", "int8_weights")
FLOAT_VARIANTS = ("float32", "float16")  # the probability limit of the contract is for float models


class Exported(torch.nn.Module):
    """RGB in [0, 1], NCHW -> class probabilities, with the backbone's normalization inside."""

    def __init__(self, model, mean, std):
        super().__init__()
        self.model = model
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, x):
        return self.model((x - self.mean) / self.std).softmax(-1)


def load_student(name):
    model = timm.create_model(name, pretrained=False, num_classes=len(CLASSES))
    model.load_state_dict(torch.load(STUDENT_DIR / "model.pt", map_location="cpu"))
    cfg = model.pretrained_cfg
    return Exported(model.eval(), cfg["mean"], cfg["std"]).eval()


def to_float16(src, dst):
    """Cast the weights of a float32 .tflite to float16; input and output stay float32."""
    from ai_edge_quantizer import algorithm_manager, qtyping, quantizer

    q = quantizer.Quantizer(str(src))
    q.add_weight_only_config(
        ".*",
        qtyping.TFLOperationName.ALL_SUPPORTED,
        16,
        algorithm_key=algorithm_manager.AlgorithmName.FLOAT_CASTING,
    )
    q.quantize(serialize_to_path=str(dst), enable_progress_report=False)


def export(model, out_dir):
    """The float32 conversion with NHWC input, then the quantized variants made from it."""
    import litert_torch
    from ai_edge_quantizer import quantizer, recipe

    paths = {v: out_dir / f"student_{v}.tflite" for v in VARIANTS}
    nhwc = litert_torch.to_channel_last_io(model, args=[0]).eval()
    litert_torch.convert(nhwc, (torch.zeros(1, 224, 224, 3),)).export(str(paths["float32"]))
    to_float16(paths["float32"], paths["float16"])
    q = quantizer.Quantizer(str(paths["float32"]))
    q.load_quantization_recipe(recipe.dynamic_wi8_afp32())
    q.quantize(serialize_to_path=str(paths["int8_weights"]), enable_progress_report=False)
    return paths


def load_images(crops):
    """The crops as the app gives them to the model: 1 x 224 x 224 x 3, RGB in [0, 1]."""
    return np.stack(
        [np.asarray(Image.open(CROP_DIR / c).convert("RGB"), np.float32) / 255 for c in crops]
    )


@torch.no_grad()
def run_torch(model, x):
    return np.concatenate(
        [
            model(torch.from_numpy(x[i : i + 32]).permute(0, 3, 1, 2)).numpy()
            for i in range(0, len(x), 32)
        ]
    )


def run_tflite(path, x):
    from ai_edge_litert.interpreter import Interpreter

    it = Interpreter(model_path=str(path))
    it.allocate_tensors()
    i, o = it.get_input_details()[0], it.get_output_details()[0]
    assert i["dtype"] == np.float32 and tuple(i["shape"]) == (1, 224, 224, 3), i
    out = []
    for one in x:
        it.set_tensor(i["index"], one[None])
        it.invoke()
        out.append(it.get_tensor(o["index"])[0].copy())
    return np.stack(out)


def scores(probs, y):
    pred = probs.argmax(1)
    return {"accuracy": accuracy_score(y, pred), "macro_f1": f1_score(y, pred, average="macro")}


def parity(ref, probs, y):
    """How far an exported model is from PyTorch on the same crops, and its own scores."""
    return {
        "same_class": float((ref.argmax(1) == probs.argmax(1)).mean()),
        "max_prob_diff": float(np.abs(ref - probs).max()),
        **scores(probs, y),
    }


def passes(variant, part, ref_scores, limits):
    """The contract's parity limits, and at most `max_accuracy_drop` lost against PyTorch."""
    ok = part["same_class"] >= limits["same_class_min"]
    ok &= ref_scores["accuracy"] - part["accuracy"] <= limits["max_accuracy_drop"]
    if variant in FLOAT_VARIANTS:
        ok &= part["max_prob_diff"] < limits["max_prob_diff"]
    return bool(ok)


def main():
    params = yaml.safe_load((ROOT / "params.yaml").read_text())
    limits = params["export_student"]
    df = load_crops(params["classifier"]["valid_fold"])
    parts = {p: df[df["part"] == p] for p in ("valid", "test")}
    x = {p: load_images(parts[p]["crop"]) for p in parts}
    y = {p: parts[p]["y"].to_numpy() for p in parts}
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    model = load_student(params["train_student"]["distill"]["student"])
    ref = {p: run_torch(model, x[p]) for p in parts}
    # same probabilities as the training stage: the wrapper adds nothing but the normalization
    trained = np.load(STUDENT_DIR / "probs.npz")
    assert np.allclose(ref["test"], trained["test"], atol=1e-3), "wrapper and student disagree"
    paths = export(model, OUT_DIR)

    out = {"pytorch": {p: scores(ref[p], y[p]) for p in parts}}
    for v, path in paths.items():
        res = {p: parity(ref[p], run_tflite(path, x[p]), y[p]) for p in parts}
        out[v] = {
            "size_mb": path.stat().st_size / 1e6,
            **res,
            "parity_ok": all(passes(v, res[p], out["pytorch"][p], limits) for p in parts),
        }
    out = json.loads(json.dumps(out), parse_float=lambda s: round(float(s), 4))
    METRICS_JSON.write_text(json.dumps(out, indent=2) + "\n")

    init_mlflow("piaf-classifier")
    with mlflow.start_run(run_name="export_student"):
        mlflow.set_tags(
            {
                "stage": "export_student",
                **lineage("prepare_species_data", "crop_species", "distill_student"),
            }
        )
        mlflow.log_params(limits)
        flat = {
            f"{v}_{p}_{k}": val for v in VARIANTS for p in parts for k, val in out[v][p].items()
        }
        mlflow.log_metrics(flat | {f"{v}_size_mb": out[v]["size_mb"] for v in VARIANTS})
        mlflow.log_artifacts(str(OUT_DIR), artifact_path="export")
    print(
        json.dumps(
            {v: {"size_mb": out[v]["size_mb"], "parity_ok": out[v]["parity_ok"]} for v in VARIANTS}
        )
    )


if __name__ == "__main__":
    main()
