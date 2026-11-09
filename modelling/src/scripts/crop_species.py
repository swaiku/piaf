"""Crop one bird out of each iNaturalist photo for the species classifier (stage `crop_species`).

Settings in params.yaml, the format agreed with P2: a COCO-pretrained detector (class `bird`), the most confident box, a margin, a square crop resized to the classifier input. Writes the crops and their metadata.csv to data/interim/inat_crops/ and a report to metrics/crop_species.json.

Run: uv run dvc repro crop_species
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
CROP_DIR = ROOT / "data" / "interim" / "inat_crops"
METRICS_JSON = ROOT / "metrics" / "crop_species.json"


def square_crop(img, box, margin, size):
    """Square on the box's longest side plus a margin, resized to `size`.

    PIL pads with black when the square goes past the image border.
    """
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    side = max(x1 - x0, y1 - y0) * (1 + 2 * margin)
    left, top = round(cx - side / 2), round(cy - side / 2)
    return img.crop((left, top, left + int(side), top + int(side))).resize(
        (size, size), Image.BICUBIC
    )


def best_bird(scores, labels, boxes, bird_class, min_score):
    """(number of birds, (score, box) of the most confident one or None)."""
    birds = [
        (float(s), list(b))
        for s, label, b in zip(scores, labels, boxes)
        if int(label) == bird_class and float(s) >= min_score
    ]
    return len(birds), max(birds, default=None)


def pick_device():
    if torch.cuda.is_available():  # also AMD GPUs on ROCm
        return "cuda"
    if torch.backends.mps.is_available():  # Apple GPU
        return "mps"
    return "cpu"


def main():
    cfg = yaml.safe_load((ROOT / "params.yaml").read_text())["crop_species"]
    device = pick_device()
    processor = AutoImageProcessor.from_pretrained(cfg["detector"])
    model = AutoModelForObjectDetection.from_pretrained(cfg["detector"]).eval().to(device)
    meta = pd.read_csv(RAW_DIR / "metadata.csv")

    # replace the whole folder: the crops always match the current photos and settings
    shutil.rmtree(CROP_DIR, ignore_errors=True)
    CROP_DIR.mkdir(parents=True)

    records = []
    for file in meta["file"]:
        img = Image.open(RAW_DIR / file).convert("RGB")
        with torch.no_grad():
            out = model(**processor(images=img, return_tensors="pt").to(device))
        res = processor.post_process_object_detection(
            out, threshold=cfg["min_score"], target_sizes=[img.size[::-1]]
        )[0]
        n_birds, best = best_bird(
            res["scores"].tolist(),
            res["labels"].tolist(),
            res["boxes"].tolist(),
            cfg["bird_class"],
            cfg["min_score"],
        )
        rec = {"file": file, "n_birds": n_birds, "crop": None}
        if best:
            score, box = best
            dest = CROP_DIR / file
            dest.parent.mkdir(parents=True, exist_ok=True)
            square_crop(img, box, cfg["margin"], cfg["crop_size"]).save(dest, quality=92)
            area = (box[2] - box[0]) * (box[3] - box[1]) / (img.size[0] * img.size[1])
            rec.update(crop=file, score=score, box_area=area)
        records.append(rec)

    crops = meta.merge(pd.DataFrame(records), on="file")
    crops.to_csv(CROP_DIR / "metadata.csv", index=False)

    by_class = crops.groupby("label")
    report = {
        "photos": len(crops),
        "crops": int(crops["crop"].notna().sum()),
        "no_bird": int((crops["n_birds"] == 0).sum()),
        "several_birds": int((crops["n_birds"] > 1).sum()),
        "crops_per_class": {k: int(v) for k, v in by_class["crop"].count().items()},
        "no_bird_per_class": {
            k: int(v) for k, v in by_class["n_birds"].apply(lambda s: (s == 0).sum()).items()
        },
    }
    METRICS_JSON.parent.mkdir(parents=True, exist_ok=True)
    METRICS_JSON.write_text(json.dumps(report, indent=2) + "\n")
    print(f"device: {device}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
