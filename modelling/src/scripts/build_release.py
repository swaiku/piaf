"""Build a release: the shipped detector and classifier, and their manifest (stage `build_release`).

Writes outputs/release/<version>/ in the layout pigeon-api serves (contracts/README.md):
detector.tflite, classifier.tflite, manifest.json, plus lineage.json. Settings in params.yaml
(`build_release`): the version, the oldest app that can read it, the API base URL of the file URLs,
and which exported variant of each model ships.

Everything in the manifest is read from the pipeline, never typed by hand: the class order of the
classifier, the detector's input size (train_detector) and threshold (choose_threshold), the abstention threshold
(eval_classifier) and the NMS IoU that eval_detector used (Ultralytics' default). Both models take
RGB in [0, 1]; the classifier's normalization is inside the model.

The release is refused if a shipped variant drifts from PyTorch (metrics of export_student and
export_detector), or if the manifest does not validate against contracts/model-manifest.schema.json.
lineage.json traces the release to its commit, the DVC versions of the models and data, and the
MLflow runs. It sits next to the manifest because the manifest schema has no field for it.

Run: uv run dvc repro build_release
"""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import yaml
from jsonschema import Draft202012Validator, FormatChecker

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from utils.species import CLASSES

SCHEMA = ROOT.parent / "contracts" / "model-manifest.schema.json"
OUT_DIR = ROOT / "outputs" / "release"
EXPORTS = {  # role -> (export folder, file prefix, metrics of the export stage)
    "detector": ("export_detector", "detector", "export_detector.json"),
    "classifier": ("export", "student", "export_student.json"),
}
# the stages whose outputs a release is made of, traced in lineage.json
TRACED = (
    "prepare_detection_data",
    "train_detector",
    "choose_threshold",
    "export_detector",
    "prepare_species_data",
    "crop_species",
    "train_teacher",
    "label_app_photos",
    "distill_student",
    "export_student",
)
UNIT_RANGE = {"scale": 1 / 255, "mean": [0, 0, 0], "std": [1, 1, 1]}  # pixels / 255, nothing else


def check_exports(role, variant, metrics, limits):
    """A variant ships if it passes the parity limits of its export stage.

    The detector may also ship if it counts no worse than PyTorch on valid and test: one box at the
    threshold can tip a photo either way (float16, contracts/README.md). Likewise the classifier
    may ship below `same_class_min` when no probability moved by `max_prob_diff` or more and it
    loses at most `max_accuracy_drop` of accuracy: the crops that changed class were near-ties.
    """
    m = metrics[variant]
    if m["parity_ok"]:
        return
    parts = ("valid", "test")
    if role == "detector" and all(
        m[s]["count_mae"] <= metrics["pytorch"][s]["count_mae"] for s in parts
    ):
        return
    if role == "classifier" and all(
        m[s]["max_prob_diff"] < limits["max_prob_diff"]
        and metrics["pytorch"][s]["accuracy"] - m[s]["accuracy"] <= limits["max_accuracy_drop"]
        for s in parts
    ):
        return
    raise ValueError(f"{role} {variant} drifts from PyTorch: {m}")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest(cfg, files, detector, abstention, nms_iou, created_at):
    """The manifest of one release. `files`: role -> path of the model in the release folder."""
    base = cfg["base_url"].rstrip("/")
    return {
        "schema_version": "1.0.0",
        "version": cfg["version"],
        "created_at": created_at,
        "min_app_version": cfg["min_app_version"],
        "files": [
            {
                "name": path.name,
                "role": role,
                "format": "litert",
                "url": f"{base}/releases/{cfg['version']}/{path.name}",
                "sha256": sha256(path),
                "size_bytes": path.stat().st_size,
            }
            for role, path in files.items()
        ],
        "classes": [c.replace("_", " ") for c in CLASSES],
        "input": {
            "detector": {
                "width_px": detector["imgsz"],
                "height_px": detector["imgsz"],
                "color_space": "RGB",
                "normalization": UNIT_RANGE,
            },
            "classifier": {
                "width_px": 224,
                "height_px": 224,
                "color_space": "RGB",
                "normalization": UNIT_RANGE,
            },
        },
        "thresholds": {
            "detection": detector["conf_threshold"],
            "abstention": abstention,
            "nms_iou": nms_iou,
        },
    }


def validate(doc):
    schema = json.loads(SCHEMA.read_text())
    Draft202012Validator(schema, format_checker=FormatChecker()).validate(doc)
    json.dumps(doc, allow_nan=False)  # the app parses strict JSON


def lineage(cfg, files):
    def git(*args):
        out = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False)
        return out.stdout.strip()

    code = ["src", "params.yaml", "dvc.yaml", "pyproject.toml", "uv.lock"]
    locked = yaml.safe_load((ROOT / "dvc.lock").read_text())["stages"]
    detector = json.loads((ROOT / "outputs" / "detector" / "model.json").read_text())
    classifier = json.loads((ROOT / "outputs" / "distill" / "model.json").read_text())
    return {
        "version": cfg["version"],
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain", "--", *code)),
        "shipped": {role: f"{EXPORTS[role][1]}_{cfg['variants'][role]}.tflite" for role in files},
        "dvc": {s: {o["path"]: o["md5"] for o in locked[s]["outs"]} for s in TRACED},
        # Older releases recorded the app crop hash even when the model did not use those crops.
        "n_train_app": classifier.get("n_train_app"),
        "mlflow": {
            "detector_run_id": detector["mlflow_run_id"],
            "classifier_run_id": classifier["run_id"],
            "classifier_model_id": classifier["model_id"],
        },
    }


def main():
    from ultralytics.cfg import DEFAULT_CFG

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version")
    parser.add_argument("--base-url")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    params = yaml.safe_load((ROOT / "params.yaml").read_text())
    cfg = params["build_release"]
    if args.version:
        cfg["version"] = args.version
    if args.base_url:
        cfg["base_url"] = args.base_url
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.+-]{0,127}", cfg["version"]):
        parser.error("Unsafe release version")
    output = args.output or OUT_DIR
    folder = output / cfg["version"]
    if args.output is None and output.exists():
        shutil.rmtree(output)  # one release per DVC run; the bucket keeps older ones
    folder.mkdir(parents=True)

    files = {}
    for role, (export_dir, prefix, metrics_file) in EXPORTS.items():
        variant = cfg["variants"][role]
        metrics = json.loads((ROOT / "metrics" / metrics_file).read_text())
        check_exports(role, variant, metrics, params["export_student"])
        files[role] = folder / f"{role}.tflite"
        shutil.copy(ROOT / "outputs" / export_dir / f"{prefix}_{variant}.tflite", files[role])

    detector = json.loads((ROOT / "outputs" / "detector" / "model.json").read_text())
    evaluation = json.loads((ROOT / "metrics" / "eval_classifier.json").read_text())
    abstention = evaluation["models"]["distill"]["abstention_threshold"]
    doc = manifest(cfg, files, detector, abstention, DEFAULT_CFG.iou, datetime.now(UTC).isoformat())
    validate(doc)
    (folder / "manifest.json").write_text(json.dumps(doc, indent=2) + "\n")
    (folder / "lineage.json").write_text(json.dumps(lineage(cfg, files), indent=2) + "\n")
    print(json.dumps(doc, indent=2))


if __name__ == "__main__":
    main()
