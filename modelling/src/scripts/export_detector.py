"""Export the fine-tuned detector to LiteRT and check it against PyTorch (stage `export_detector`).

Ultralytics exports YOLO26n with litert_torch (no TensorFlow), in float32. Input 1 x 3 x 512 x 512
(NCHW, RGB in [0, 1], letterboxed); raw output 1 x 5 x 5376 (box and score per anchor), so the app runs
an NMS. The float16 variant casts the weights the same way as the classifier
(`export_student.to_float16`). Static int8 is not tried.

Each variant runs on valid and the frozen test set through the same Ultralytics prediction as
eval_detector, at the threshold chosen by choose_threshold. Parity with PyTorch: the share of photos
with the same count, and the share of boxes found by both at an IoU of at least `box_iou`. Also the
counting metrics and the file size. Limits in params.yaml (`export_detector`); the test set only reports.

Writes outputs/export_detector/*.tflite and metrics/export_detector.json, and logs one MLflow run.

Run: uv run dvc repro export_detector
"""

import json
import os
import shutil
import zipfile

import mlflow
import yaml
from export_student import to_float16
from train_detector import EXPERIMENT, ROOT, evaluate, lineage, predict_split
from ultralytics import YOLO

from metrics.counting import match_boxes  # importable once train_detector has set sys.path

MODEL_DIR = ROOT / "outputs" / "detector"
OUT_DIR = ROOT / "outputs" / "export_detector"
METRICS_JSON = ROOT / "metrics" / "export_detector.json"
SPLITS = ("valid", "test")


def export(out_dir, imgsz):
    """detector_float32.tflite from Ultralytics, then detector_float16.tflite with the same metadata."""
    shutil.copy(
        MODEL_DIR / "best.pt", out_dir / "detector.pt"
    )  # Ultralytics writes next to the weights
    # The default (nms=None) exports the head that eval_detector scores: raw output 1 x 5 x 5376,
    # so the app runs an NMS. nms=False would export YOLO26's NMS-free head (1 x 300 x 6), but that
    # head finds fewer boxes with this fine-tuned model (box recall 0.83 against 0.91 on test).
    exported = YOLO(str(out_dir / "detector.pt")).export(format="litert", imgsz=imgsz)
    (out_dir / "detector.pt").unlink()
    paths = {
        "float32": out_dir / "detector_float32.tflite",
        "float16": out_dir / "detector_float16.tflite",
    }
    shutil.move(exported, paths["float32"])
    to_float16(paths["float32"], paths["float16"])
    # Ultralytics reads the class names and the input size from a zip entry appended to the file
    with zipfile.ZipFile(paths["float32"]) as src, zipfile.ZipFile(paths["float16"], "a") as dst:
        dst.writestr("metadata.json", src.read("metadata.json"))
    return paths


def kept(img, threshold):
    pairs = [(b, s) for b, s in zip(img["pred_boxes"], img["pred_scores"]) if s >= threshold]
    return [b for b, _ in pairs], [s for _, s in pairs]


def parity(ref, other, threshold, box_iou):
    """Same count per photo, and the boxes both models find, against the larger of the two sets."""
    same, matched, total = 0, 0, 0
    for a, b in zip(ref, other, strict=True):
        boxes_a, _ = kept(a, threshold)
        boxes_b, scores_b = kept(b, threshold)
        same += len(boxes_a) == len(boxes_b)
        matched += match_boxes(boxes_a, boxes_b, scores_b, box_iou)[0]
        total += max(len(boxes_a), len(boxes_b))
    return {"same_count": same / len(ref), "box_agreement": matched / total if total else 1.0}


def passes(part, limits):
    return (
        part["same_count"] >= limits["same_count_min"]
        and part["box_agreement"] >= limits["box_agreement_min"]
    )


def main():
    limits = yaml.safe_load((ROOT / "params.yaml").read_text())["export_detector"]
    info = json.loads((MODEL_DIR / "model.json").read_text())
    threshold, imgsz = info["conf_threshold"], info["imgsz"]
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    torch_model = YOLO(str(MODEL_DIR / "best.pt"))
    ref = {s: predict_split(torch_model, s, imgsz, "cpu") for s in SPLITS}
    out = {"conf_threshold": threshold, "imgsz": imgsz}
    out["pytorch"] = {s: evaluate(ref[s], threshold) for s in SPLITS}
    for v, path in export(OUT_DIR, imgsz).items():
        model = YOLO(str(path), task="detect")
        pred = {s: predict_split(model, s, imgsz, "cpu") for s in SPLITS}
        res = {
            s: {
                **parity(ref[s], pred[s], threshold, limits["box_iou"]),
                **evaluate(pred[s], threshold),
            }
            for s in SPLITS
        }
        out[v] = {
            "size_mb": path.stat().st_size / 1e6,
            **res,
            "parity_ok": all(passes(res[s], limits) for s in SPLITS),
        }
    out = json.loads(json.dumps(out), parse_float=lambda s: round(float(s), 4))
    METRICS_JSON.write_text(json.dumps(out, indent=2) + "\n")

    os.environ.setdefault("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}")
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name="export_detector"):
        mlflow.set_tags(
            {"stage": "export_detector", "train_run_id": info["mlflow_run_id"], **lineage()}
        )
        mlflow.log_params(limits)
        mlflow.log_metrics(
            {
                f"{v}_{s}_{k}": val
                for v in ("float32", "float16")
                for s in SPLITS
                for k, val in out[v][s].items()
                if isinstance(val, (int, float))
            }
            | {f"{v}_size_mb": out[v]["size_mb"] for v in ("float32", "float16")}
        )
        mlflow.log_artifacts(str(OUT_DIR), artifact_path="export_detector")
    print(
        json.dumps(
            {
                v: {"size_mb": out[v]["size_mb"], "parity_ok": out[v]["parity_ok"]}
                for v in ("float32", "float16")
            }
        )
    )


if __name__ == "__main__":
    main()
