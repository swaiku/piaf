"""Box every bird of each iNaturalist photo with a COCO detector (stage `pseudo_label_inat`).

Settings in params.yaml. The boxes are pseudo-labels: no person checked them. They teach our
detector the birds RoverPi never showed (doves, `other`). Writes one YOLO label file per photo
(class 0 = bird) to data/interim/inat_pseudo/, same path as the photo with a `.txt` suffix, and a
report to metrics/pseudo_label_inat.json. A photo without a box gets an empty file.

Run: uv run dvc repro pseudo_label_inat
"""

import json
import shutil
from pathlib import Path

import pandas as pd
import torch
import yaml
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForObjectDetection

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw" / "inat"
OUT_DIR = ROOT / "data" / "interim" / "inat_pseudo"
METRICS_JSON = ROOT / "metrics" / "pseudo_label_inat.json"


def pick_device():
    if torch.cuda.is_available():  # also AMD GPUs on ROCm
        return "cuda"
    if torch.backends.mps.is_available():  # Apple GPU
        return "mps"
    return "cpu"


def yolo_lines(boxes, width, height):
    """YOLO label lines `0 cx cy w h`, normalized, from pixel boxes [x0, y0, x1, y1]."""
    return [
        f"0 {(x0 + x1) / 2 / width:.6f} {(y0 + y1) / 2 / height:.6f} "
        f"{(x1 - x0) / width:.6f} {(y1 - y0) / height:.6f}"
        for x0, y0, x1, y1 in boxes
    ]


def main():
    cfg = yaml.safe_load((ROOT / "params.yaml").read_text())["pseudo_label_inat"]
    device = pick_device()
    processor = AutoImageProcessor.from_pretrained(cfg["detector"])
    model = AutoModelForObjectDetection.from_pretrained(cfg["detector"]).eval().to(device)
    meta = pd.read_csv(RAW_DIR / "metadata.csv")

    shutil.rmtree(OUT_DIR, ignore_errors=True)
    n_boxes = []
    for file in meta["file"]:
        img = Image.open(RAW_DIR / file).convert("RGB")
        with torch.no_grad():
            out = model(**processor(images=img, return_tensors="pt").to(device))
        res = processor.post_process_object_detection(
            out, threshold=cfg["min_score"], target_sizes=[img.size[::-1]]
        )[0]
        boxes = [
            b
            for b, label in zip(res["boxes"].tolist(), res["labels"].tolist())
            if label == cfg["bird_class"]
        ]
        dest = (OUT_DIR / file).with_suffix(".txt")
        dest.parent.mkdir(parents=True, exist_ok=True)
        lines = yolo_lines(boxes, *img.size)
        dest.write_text("".join(f"{line}\n" for line in lines))
        n_boxes.append(len(boxes))

    meta["n_boxes"] = n_boxes
    by_class = meta.groupby("label")["n_boxes"]
    report = {
        "photos": len(meta),
        "boxes": int(meta["n_boxes"].sum()),
        "no_box": int((meta["n_boxes"] == 0).sum()),
        "no_box_per_class": {
            k: int(v) for k, v in by_class.apply(lambda s: (s == 0).sum()).items()
        },
    }
    METRICS_JSON.parent.mkdir(parents=True, exist_ok=True)
    METRICS_JSON.write_text(json.dumps(report, indent=2) + "\n")
    print(f"device: {device}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
