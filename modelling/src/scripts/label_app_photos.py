"""Turn app photos into training crops with reviewed labels or teacher predictions.

Reviewed photos use human-verified boxes and species from data/curation/app_species_review.csv.
On other photos (stage `download_app_photos`) we only have the user's pigeon count. A photo
is used only when our detector (the one the app runs, at its threshold) finds as many birds as the
user counted, so its boxes are the birds the user saw. Every box becomes a crop in the format of
`crop_species`. The teacher (outputs/teacher/probes.npz: the mean of its out-of-fold probes) labels
each crop; crops below `min_teacher_prob` are left out, as too unsure to teach.

The crops only join the distilled student's training part (train_student.py): valid and the frozen
test set stay iNaturalist, so the promotion gate still compares releases on the same photos.

Writes data/interim/app_crops/ (crops, metadata.csv, logits.npz) and metrics/label_app_photos.json.

Run: uv run dvc repro label_app_photos
"""

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image
from scipy.special import softmax

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).parent))
from crop_species import best_bird, pick_device, square_crop
from resolve_app_feedback import training_reviews, verify_feedback_crops

from utils.species import CLASSES

RAW_DIR = ROOT / "data" / "raw" / "app"
OUT_DIR = ROOT / "data" / "interim" / "app_crops"
METRICS_JSON = ROOT / "metrics" / "label_app_photos.json"
REVIEW_CSV = ROOT / "data" / "curation" / "app_species_review.csv"
BOX_COLUMNS = ["xmin", "ymin", "xmax", "ymax"]


def reviewed_boxes(path, feedback=()):
    """Read reviewed boxes, normalized to the consented JPEG's oriented dimensions."""
    reviews = pd.read_csv(path)
    if feedback:
        reviews = pd.concat([reviews, pd.DataFrame(feedback)], ignore_index=True)
    reviews[BOX_COLUMNS] = reviews[BOX_COLUMNS].apply(pd.to_numeric, errors="coerce")
    if feedback:
        # The same verified box may already exist in the legacy hand-written review.
        reviews = reviews.drop_duplicates(["file", *BOX_COLUMNS, "label"], keep="last")
    boxes = reviews[BOX_COLUMNS]
    valid = (
        boxes.ge(0).all(axis=1)
        & boxes.le(1).all(axis=1)
        & boxes["xmin"].lt(boxes["xmax"])
        & boxes["ymin"].lt(boxes["ymax"])
        & reviews["label"].isin(CLASSES)
    )
    if not valid.all() or reviews.duplicated(["file", *BOX_COLUMNS]).any():
        raise ValueError("Invalid or duplicate box in app species review")
    ordered = reviews.sort_values(BOX_COLUMNS)
    return {file: group for file, group in ordered.groupby("file", sort=False)}


def agreeing_boxes(boxes, scores, min_score, user_count):
    """The boxes at the threshold, or [] when their number is not the user's count."""
    n, _ = best_bird(scores, boxes, min_score)
    if n == 0 or n != user_count:
        return []
    return [b for s, b in zip(scores, boxes) if s >= min_score]


def teacher_logits(x, probes):
    """The mean logits of the teacher's out-of-fold probes: none of them saw an app crop."""
    return np.mean(np.einsum("nf,kcf->knc", x, probes["w"]) + probes["b"][:, None], axis=0)


def main():
    if (RAW_DIR / "TEST_ONLY").exists():
        raise ValueError(
            "Drawn simulator fixtures cannot train the bird model; use reviewed real JPEGs"
        )
    from train_teacher import features
    from ultralytics import YOLO

    params = yaml.safe_load((ROOT / "params.yaml").read_text())
    crop_cfg, cfg = params["crop_species"], params["label_app_photos"]
    info = json.loads((ROOT / crop_cfg["detector"]).with_name("model.json").read_text())
    imgsz, min_score = info["imgsz"], info["conf_threshold"]
    detector, device = YOLO(str(ROOT / crop_cfg["detector"])), pick_device()

    shutil.rmtree(OUT_DIR, ignore_errors=True)  # a deleted photo (consent withdrawn) leaves no crop
    OUT_DIR.mkdir(parents=True)
    meta = pd.read_csv(RAW_DIR / "metadata.csv")
    reviewed = reviewed_boxes(REVIEW_CSV, training_reviews(RAW_DIR))
    # a photo hidden by moderation has a count of 0 and label_source `moderation`
    meta = meta[(meta["label_source"] == "user") & (meta["pigeon_count"] > 0)]

    rows, agreeing = [], 0
    for photo in meta.itertuples():
        img = Image.open(RAW_DIR / photo.file).convert("RGB")
        if photo.file in reviewed:
            review = reviewed[photo.file]
            boxes = review[BOX_COLUMNS].to_numpy() * [img.width, img.height, img.width, img.height]
            labels = review["label"].tolist()
        else:
            res = detector.predict(img, imgsz=imgsz, conf=min_score, device=device, verbose=False)[
                0
            ]
            boxes = agreeing_boxes(
                res.boxes.xyxy.tolist(), res.boxes.conf.tolist(), min_score, photo.pigeon_count
            )
            agreeing += bool(boxes)
            labels = [None] * len(boxes)
        for k, (box, label) in enumerate(zip(boxes, labels, strict=True)):
            name = f"{Path(photo.file).stem}_{k}.jpg"
            square_crop(img, box, crop_cfg["margin"], crop_cfg["crop_size"]).save(
                OUT_DIR / name, quality=92
            )
            provenance = {}
            if photo.file in reviewed:
                source = review.iloc[k]
                provenance = {
                    key: source.get(key, "")
                    for key in ("event_id", "image_id", "object_id", "image_sha256")
                }
            rows.append({"file": photo.file, "crop": name, "label": label, **provenance})

    crops = pd.DataFrame(
        rows,
        columns=[
            "file",
            "crop",
            "label",
            "event_id",
            "image_id",
            "object_id",
            "image_sha256",
        ],
    )
    logits = np.zeros((0, len(CLASSES)), np.float32)
    if len(crops):
        probes = np.load(ROOT / "outputs" / "teacher" / "probes.npz")
        x = features(
            [str(OUT_DIR / c) for c in crops["crop"]], params["train_teacher"]["model"], 32
        )
        logits = teacher_logits(x, probes).astype(np.float32)
    probs = softmax(logits, axis=1)
    human = crops["label"].notna()
    crops["label"] = crops["label"].where(human, [CLASSES[i] for i in probs.argmax(1)])
    crops["teacher_prob"] = probs.max(1).round(4) if len(crops) else []
    crops["reviewed"] = human  # train_student keeps the teacher off these crops
    keep = (human | (crops["teacher_prob"] >= cfg["min_teacher_prob"])).to_numpy()
    for name in crops.loc[~keep, "crop"]:
        (OUT_DIR / name).unlink()
    crops, logits = crops[keep].reset_index(drop=True), logits[keep]
    crops.to_csv(OUT_DIR / "metadata.csv", index=False)
    np.savez(OUT_DIR / "logits.npz", crop=crops["crop"].to_numpy().astype(str), logits=logits)

    report = {
        "photos": len(meta),
        "photos_count_agrees": agreeing,
        "crops": len(keep),
        "crops_kept": len(crops),
        "reviewed_crops_kept": int(human.sum()),
        # a typo, a withdrawn consent or a moderated photo: the review row trains nothing
        "reviewed_photos_unused": len(reviewed.keys() - set(meta["file"])),
        "crops_per_class": {c: int((crops["label"] == c).sum()) for c in CLASSES},
        **verify_feedback_crops(RAW_DIR, OUT_DIR),
    }
    METRICS_JSON.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
