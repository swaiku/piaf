import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    > **⚠️ This notebook is not used any more. It is kept as documentation only.**
    >
    > The crops are now made by a pipeline stage, with the same format (the one agreed with P2) and the same `data/interim/inat_crops/metadata.csv`.
    >
    > **Use instead:**
    >
    > | | |
    > |---|---|
    > | Code | `src/scripts/crop_species.py` |
    > | Settings | `params.yaml`, section `crop_species`: the same detector, class, threshold, margin and size as below |
    > | Run | `uv run dvc repro crop_species` (stage `crop_species` in `dvc.yaml`), or `uv run dvc pull` |
    >
    > Unlike this notebook, the stage crops every photo again on each run, so the crops always match the photos and the settings. Changing this notebook has no effect on the pipeline.
    """)


@app.cell
def _():
    from pathlib import Path

    import marimo as mo
    import pandas as pd
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModelForObjectDetection

    return (
        AutoImageProcessor,
        AutoModelForObjectDetection,
        Image,
        Path,
        mo,
        pd,
        torch,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Crop birds from the iNaturalist photos

    Whole iNaturalist photos are a poor training set for a classifier that will see **crops**: the bird is often tiny, there are flocks, hands, backgrounds. We crop with a COCO-pretrained detector (class `bird`), keep the most confident box, add a margin and save a square crop.

    This is a stand-in for P1's fine-tuned detector. The crop format (margin, size) is the interface to agree on with P1.
    """)


@app.cell
def _(Path):
    # --- Parameters ---------------------------------------------------------
    ROOT = Path(__file__).resolve().parents[2] / "data"
    RAW_DIR = ROOT / "raw" / "inat"
    CROP_DIR = ROOT / "interim" / "inat_crops"
    DETECTOR = "PekingU/rtdetr_r18vd"
    BIRD_ID = 14  # COCO class `bird`
    MIN_SCORE = 0.3  # keep a box only above this confidence
    MARGIN = 0.15  # extra context around the box, as a fraction of the box side
    CROP_SIZE = 224  # saved square crops
    return BIRD_ID, CROP_DIR, CROP_SIZE, DETECTOR, MARGIN, MIN_SCORE, RAW_DIR


@app.cell
def _(
    AutoImageProcessor,
    AutoModelForObjectDetection,
    BIRD_ID,
    CROP_DIR,
    CROP_SIZE,
    DETECTOR,
    Image,
    MARGIN,
    MIN_SCORE,
    RAW_DIR,
    mo,
    pd,
    torch,
):
    torch.set_num_threads(8)
    # On ROCm, PyTorch reports an AMD GPU as `cuda`.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoImageProcessor.from_pretrained(DETECTOR)
    model = AutoModelForObjectDetection.from_pretrained(DETECTOR).eval().to(device)
    meta = pd.read_csv(RAW_DIR / "metadata.csv")

    # Incremental: keep the crops already made, process only new images, and delete the
    # crops of images that left the dataset.
    CROP_DIR.mkdir(parents=True, exist_ok=True)
    prev_path = CROP_DIR / "metadata.csv"
    prev_cols = ["file", "n_birds", "crop", "score", "box_area"]
    prev = (
        pd.read_csv(prev_path)[prev_cols] if prev_path.exists() else pd.DataFrame(columns=prev_cols)
    )
    for _f in prev.loc[~prev["file"].isin(meta["file"]), "crop"].dropna():
        (CROP_DIR / _f).unlink(missing_ok=True)
    prev = prev[prev["file"].isin(meta["file"])]
    todo = meta[~meta["file"].isin(prev["file"])]

    def square_crop(img, box):
        x0, y0, x1, y1 = box
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        side = max(x1 - x0, y1 - y0) * (1 + 2 * MARGIN)
        left, top = round(cx - side / 2), round(cy - side / 2)
        # PIL pads with black when the square goes past the image border
        return img.crop((left, top, left + int(side), top + int(side))).resize(
            (CROP_SIZE, CROP_SIZE), Image.BICUBIC
        )

    records = []
    with mo.status.progress_bar(
        total=len(todo), title="Cropping birds", subtitle=f"device: {device}"
    ) as bar:
        for row in todo.itertuples():
            img = Image.open(RAW_DIR / row.file).convert("RGB")
            inputs = processor(images=img, return_tensors="pt").to(device)
            with torch.no_grad():
                out = model(**inputs)
            res = processor.post_process_object_detection(
                out, threshold=MIN_SCORE, target_sizes=[img.size[::-1]]
            )[0]
            birds = [
                (s.item(), b.tolist())
                for s, lab, b in zip(res["scores"], res["labels"], res["boxes"])
                if lab.item() == BIRD_ID
            ]
            rec = {"file": row.file, "n_birds": len(birds), "crop": None}
            if birds:
                score, box = max(birds)
                area = (box[2] - box[0]) * (box[3] - box[1]) / (img.size[0] * img.size[1])
                dest = CROP_DIR / row.file
                dest.parent.mkdir(parents=True, exist_ok=True)
                square_crop(img, box).save(dest, quality=92)
                rec.update(crop=row.file, score=score, box_area=area)
            records.append(rec)
            bar.update(subtitle=f"device: {device} | {len(records)}/{len(todo)} | {row.file}")

    crops = pd.concat([prev, pd.DataFrame(records)], ignore_index=True)
    meta.merge(crops, on="file").to_csv(prev_path, index=False)
    print(
        f"device: {device}"
        + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else " (no GPU found)")
        + f"\n{len(todo)} images processed, {crops['crop'].notna().sum()}/{len(crops)} with a bird box"
    )


if __name__ == "__main__":
    app.run()
