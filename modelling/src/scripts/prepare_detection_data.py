"""Clean the RoverPi photos and split them for the detector (stage `prepare_detection_data`).

Settings in params.yaml. Also adds the iNaturalist photos boxed by `pseudo_label_inat` to the train split (not the classifier's test or valid photos), so one `bird` class covers doves and `other` too. Keeps the real photo out of each Roboflow mosaic set, removes duplicates, groups near-copies (the same web photo under several names, burst shots) so a group never spans two splits, splits train/valid/test by pigeon count with a frozen test set, and writes data/processed/detection/ in YOLO format.

Run once, to freeze the test set:
uv run python src/scripts/prepare_detection_data.py --freeze-test
uv run dvc repro prepare_detection_data
"""

import argparse
import itertools
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image
from prepare_species_data import dhash, find_duplicates
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw" / "roverpi"
ORIGINALS_CSV = ROOT / "data" / "curation" / "roverpi_originals.csv"
TEST_CSV = ROOT / "data" / "curation" / "detection_test_set.csv"
OUT_DIR = ROOT / "data" / "processed" / "detection"
INAT_DIR = ROOT / "data" / "raw" / "inat"
PSEUDO_DIR = ROOT / "data" / "interim" / "inat_pseudo"
SPECIES_SPLIT_CSV = ROOT / "data" / "processed" / "species" / "split.csv"
SPLITS = ("train", "valid", "test")


def source_name(file):
    """Roboflow names each copy `<source>.rf.<hash>.jpg`."""
    return re.sub(r"\.rf\.[0-9a-f]+\.jpg$", "", Path(file).name)


def seam_score(img, margin=4):
    """How strongly the image is cut by a full-height AND a full-width straight line.

    Per column (row), the median jump between neighbouring pixels over the whole
    height (width). A mosaic has a high value in both directions; a letterboxed photo
    has at most one direction (its black bars).
    """
    a = np.asarray(img.convert("L"), dtype=np.float32)
    cols = np.median(np.abs(np.diff(a, axis=1)), axis=0)[margin:-margin]
    rows = np.median(np.abs(np.diff(a, axis=0)), axis=1)[margin:-margin]
    return float(min(cols.max(), rows.max()))


def load_coco(raw_dir):
    """One row per image of the export: split, file, source, size and boxes."""
    rows = []
    for split in SPLITS:
        coco = json.loads((raw_dir / split / "_annotations.coco.json").read_text())
        boxes = {}
        for a in coco["annotations"]:  # every category is a pigeon
            boxes.setdefault(a["image_id"], []).append(a["bbox"])
        for im in coco["images"]:
            rows.append(
                {
                    "orig_split": split,
                    "file": f"{split}/{im['file_name']}",
                    "source": source_name(im["file_name"]),
                    "width": im["width"],
                    "height": im["height"],
                    "boxes": boxes.get(im["id"], []),
                }
            )
    return pd.DataFrame(rows)


def pick_originals(images, raw_dir, overrides, min_gap):
    """Keep one copy per source. Returns (picked rows, sources where the pick is unsure)."""
    picked, unsure = [], []
    for source, group in images.groupby("source", sort=True):
        if source in overrides:
            pick = group[group["file"] == overrides[source]]
            if pick.empty:
                sys.exit(f"{ORIGINALS_CSV.name}: {overrides[source]} is not a copy of {source}")
        elif len(group) == 1:
            pick = group
        else:
            scores = [seam_score(Image.open(raw_dir / f)) for f in group["file"]]
            order = np.argsort(scores)
            pick = group.iloc[[order[0]]]
            if scores[order[1]] - scores[order[0]] < min_gap:
                unsure.append(source)
        picked.append(pick)
    return pd.concat(picked, ignore_index=True), unsure


def clean_boxes(boxes, width, height, min_size):
    """Clip COCO boxes [x, y, w, h] to the image and drop the tiny ones."""
    kept = []
    for x, y, w, h in boxes:
        x0, y0 = max(x, 0), max(y, 0)
        x1, y1 = min(x + w, width), min(y + h, height)
        if x1 - x0 >= min_size and y1 - y0 >= min_size:
            kept.append([x0, y0, x1 - x0, y1 - y0])
    return kept


def to_yolo(boxes, width, height):
    """YOLO label lines: `class cx cy w h`, normalized to [0, 1]."""
    return [
        f"0 {(x + w / 2) / width:.6f} {(y + h / 2) / height:.6f} {w / width:.6f} {h / height:.6f}"
        for x, y, w, h in boxes
    ]


def clean(images, raw_dir, cfg):
    """Quality checks on the picked images. Returns (clean rows, excluded rows)."""
    excluded, rows, hashes = [], [], []
    for r in images.to_dict("records"):
        try:
            with Image.open(raw_dir / r["file"]) as img:
                img.verify()
            with Image.open(raw_dir / r["file"]) as img:
                h = dhash(img)
        except (OSError, SyntaxError):
            excluded.append({"source": r["source"], "reason": "corrupt"})
            continue
        boxes = clean_boxes(r["boxes"], r["width"], r["height"], cfg["min_box_size"])
        r["n_boxes_dropped"] = len(r["boxes"]) - len(boxes)
        r["boxes"], r["n_pigeons"] = boxes, len(boxes)
        if not boxes:
            excluded.append({"source": r["source"], "reason": "no_box"})
            continue
        rows.append(r)
        hashes.append(h)
    df = pd.DataFrame(rows)
    dup_of = find_duplicates(df["source"].tolist(), hashes, cfg["dup_distance"])
    excluded += [{"source": s, "reason": f"duplicate_of:{d}"} for s, d in dup_of.items()]
    return df[~df["source"].isin(dup_of)].reset_index(drop=True), excluded


def embed(paths, model_name, batch_size=32):
    """L2-normalized image features: close for crops and letterboxed copies of one photo."""
    import timm
    import torch

    model = timm.create_model(model_name, pretrained=True, num_classes=0).eval()
    transform = timm.data.create_transform(**timm.data.resolve_data_config({}, model=model))
    features = []
    with torch.no_grad():
        for i in range(0, len(paths), batch_size):
            batch = [transform(Image.open(p).convert("RGB")) for p in paths[i : i + batch_size]]
            features.append(model(torch.stack(batch)).numpy())
    features = np.concatenate(features)
    return features / np.linalg.norm(features, axis=1, keepdims=True)


def near_duplicate_groups(features, min_similarity):
    """Group id per photo: photos linked by a chain of similarities >= min_similarity."""
    _, labels = connected_components(csr_matrix(features @ features.T >= min_similarity))
    return labels


def drop_test_copies(df, frozen):
    """In each group holding a frozen test photo, keep only the largest test photo.

    Its train and valid copies would leak into the scores, and its other test copies
    would count one photo twice. Returns (kept rows, excluded rows).
    """
    is_test = df["source"].isin(frozen["source"])
    excluded, drop = [], set()
    for _, members in df[df["group"].isin(df.loc[is_test, "group"])].groupby("group"):
        tests = members[members["source"].isin(frozen["source"])]
        tests = tests.assign(pixels=tests["width"] * tests["height"])
        keep = tests.sort_values(["pixels", "source"], ascending=[False, True])["source"].iloc[0]
        for s in members["source"]:
            if s != keep:
                drop.add(s)
                excluded.append({"source": s, "reason": f"near_duplicate_of:{keep}"})
    return df[~df["source"].isin(drop)].reset_index(drop=True), excluded


def max_cross_split_similarity(features, splits):
    """Highest similarity between two photos in different splits."""
    splits = np.asarray(splits)
    sim = features @ features.T
    return float(sim[splits[:, None] != splits[None, :]].max(initial=-1.0))


def count_bin(n, edges):
    """Stratification bin: edges [1, 2, 5] gives `1`, `2-4`, `5+`."""
    label = f"{edges[-1]}+"
    for lo, hi in itertools.pairwise(edges):
        if lo <= n < hi:
            label = str(lo) if hi - lo == 1 else f"{lo}-{hi - 1}"
    return label


def assign_split(df, cfg, frozen=None):
    """Add `split`: test (frozen if given), valid and train, stratified by count bin.

    Splits whole groups of near-copies (column `group`, one group per photo if absent),
    so a group never spans two splits. A group's bin is that of its largest count.
    """
    df = df.sort_values("source").reset_index(drop=True)
    edges = cfg["count_bins"]
    # name each group after its first photo, so the split does not depend on group ids
    key = df.groupby("group")["source"].transform("min") if "group" in df else df["source"]
    df["group"] = key
    groups = df.groupby("group")["n_pigeons"].max().apply(count_bin, edges=edges)
    names, bins = groups.index, groups.to_numpy()
    seed, f_test, f_valid = cfg["seed"], cfg["test_fraction"], cfg["valid_fraction"]
    if frozen is None:
        rest, test = train_test_split(
            np.arange(len(names)), test_size=f_test, stratify=bins, random_state=seed
        )
    else:
        is_test = names.isin(df.loc[df["source"].isin(frozen["source"]), "group"])
        rest, test = np.flatnonzero(~is_test), np.flatnonzero(is_test)
    _train, valid = train_test_split(
        rest, test_size=f_valid / (1 - f_test), stratify=bins[rest], random_state=seed
    )
    df["split"] = "train"
    df.loc[df["group"].isin(names[valid]), "split"] = "valid"
    df.loc[df["group"].isin(names[test]), "split"] = "test"
    df["count_bin"] = df["n_pigeons"].apply(count_bin, edges=edges)
    return df


def write_yolo(df, raw_dir, out_dir):
    shutil.rmtree(out_dir / "images", ignore_errors=True)
    shutil.rmtree(out_dir / "labels", ignore_errors=True)
    for split in SPLITS:
        (out_dir / "images" / split).mkdir(parents=True)
        (out_dir / "labels" / split).mkdir(parents=True)
    for r in df.itertuples():
        shutil.copyfile(raw_dir / r.file, out_dir / "images" / r.split / f"{r.source}.jpg")
        lines = to_yolo(r.boxes, r.width, r.height)
        (out_dir / "labels" / r.split / f"{r.source}.txt").write_text("\n".join(lines) + "\n")
    # no `path`: Ultralytics then resolves the splits next to this file, so pass it the
    # absolute path of data.yaml
    data = {"train": "images/train", "val": "images/valid", "test": "images/test"}
    data["names"] = {0: "bird"}
    (out_dir / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False))


def inat_candidates(species_split, pseudo_dir, valid_fold):
    """iNaturalist photos of the classifier's train part that have a box.

    Its test and valid photos stay out of the detector: seen by it, their crops would be
    cleaner than the phone's, and the classifier's scores too good. train_detector also
    chooses its threshold on the valid photos. Returns the `file` and its pseudo-boxes
    (YOLO label lines).
    """
    s = species_split
    rows = []
    for file in s.loc[(s["split"] != "test") & (s["fold"] != valid_fold), "file"]:
        lines = (pseudo_dir / file).with_suffix(".txt").read_text().split()
        # 5 numbers per box: `class cx cy w h`
        boxes = [" ".join(lines[i : i + 5]) for i in range(0, len(lines), 5)]
        if boxes:
            rows.append({"file": file, "boxes": boxes})
    return pd.DataFrame(rows, columns=["file", "boxes"])


def add_inat(cfg, valid_fold, roverpi_features, out_dir):
    """Copy the pseudo-labelled iNaturalist photos into the train split.

    A photo too close to a RoverPi photo is skipped: it could be a copy of a valid or test
    photo. Returns (metadata rows, report).
    """
    cand = inat_candidates(pd.read_csv(SPECIES_SPLIT_CSV), PSEUDO_DIR, valid_fold)
    features = embed([INAT_DIR / f for f in cand["file"]], cfg["embed_model"])
    close = (features @ roverpi_features.T).max(axis=1) >= cfg["min_similarity"]
    kept = cand[~close]
    rows = []
    for r in kept.itertuples():
        source = "inat_" + r.file.replace("/", "_").removesuffix(".jpg")
        shutil.copyfile(INAT_DIR / r.file, out_dir / "images" / "train" / f"{source}.jpg")
        (out_dir / "labels" / "train" / f"{source}.txt").write_text("\n".join(r.boxes) + "\n")
        n = len(r.boxes)
        rows.append(
            {
                "source": source,
                "file": r.file,
                "split": "train",
                "group": source,
                "n_pigeons": n,
                "count_bin": count_bin(n, cfg["count_bins"]),
                "n_boxes_dropped": 0,
            }
        )
    report = {
        "candidates": len(cand),
        "near_roverpi_dropped": int(close.sum()),
        "photos": len(kept),
        "boxes": sum(r["n_pigeons"] for r in rows),
    }
    return pd.DataFrame(rows), report


def quality_report(df, excluded, n_images, n_sources, unsure, missing_test, cross_sim):
    per_split = df.groupby("split").agg(photos=("source", "size"), pigeons=("n_pigeons", "sum"))
    bins = df.groupby(["split", "count_bin"]).size().unstack(fill_value=0)
    reasons = pd.Series([e["reason"].split(":")[0] for e in excluded], dtype=str)
    return {
        "export": {"images": n_images, "photos": n_sources},
        "kept": {"photos": len(df), "pigeons": int(df["n_pigeons"].sum())},
        "per_split": {
            s: {
                "photos": int(per_split.loc[s, "photos"]),
                "pigeons": int(per_split.loc[s, "pigeons"]),
                "by_count": {b: int(n) for b, n in bins.loc[s].items()},
            }
            for s in SPLITS
            if s in per_split.index
        },
        "excluded_by_reason": {k: int(n) for k, n in reasons.value_counts().items()},
        "boxes_dropped": int(df["n_boxes_dropped"].sum()),
        "unsure_picks": len(unsure),
        "near_duplicate_groups": int((df.groupby("group").size() > 1).sum()),
        "max_cross_split_similarity": round(cross_sim, 4),
        "test_set_missing": len(missing_test),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--freeze-test", action="store_true", help="create data/curation/detection_test_set.csv"
    )
    args = parser.parse_args(argv)
    params = yaml.safe_load((ROOT / "params.yaml").read_text())
    cfg, valid_fold = params["prepare_detection_data"], params["classifier"]["valid_fold"]

    images = load_coco(RAW_DIR)
    overrides = (
        pd.read_csv(ORIGINALS_CSV).set_index("source")["file"].to_dict()
        if ORIGINALS_CSV.exists()
        else {}
    )
    picked, unsure = pick_originals(images, RAW_DIR, overrides, cfg["min_seam_gap"])
    if unsure:
        print(f"warning: {len(unsure)} unsure mosaic picks, check them and add the right copy")
        print(f"to {ORIGINALS_CSV.name}: {', '.join(unsure)}")
    df, excluded = clean(picked, RAW_DIR, cfg)
    features = dict(zip(df["source"], embed([RAW_DIR / f for f in df["file"]], cfg["embed_model"])))
    df["group"] = near_duplicate_groups(np.stack(list(features.values())), cfg["min_similarity"])

    if args.freeze_test:
        if TEST_CSV.exists():
            sys.exit(f"{TEST_CSV} exists: the test set is frozen. Delete it only on purpose.")
        split = assign_split(df, cfg)
        test = split.loc[split["split"] == "test", ["source", "n_pigeons"]]
        test.to_csv(TEST_CSV, index=False)
        print(f"froze {len(test)} test photos ({test['n_pigeons'].sum()} pigeons) in {TEST_CSV}")
        return

    if not TEST_CSV.exists():
        sys.exit(f"{TEST_CSV} is missing: run this script once with --freeze-test")
    frozen = pd.read_csv(TEST_CSV)
    df, copies = drop_test_copies(df, frozen)
    excluded += copies
    df = assign_split(df, cfg, frozen)
    missing_test = sorted(set(frozen["source"]) - set(df["source"]))
    if missing_test:
        print(f"warning: {len(missing_test)} frozen test photos are excluded or gone:")
        print("  " + ", ".join(missing_test))

    cross_sim = max_cross_split_similarity(
        np.stack([features[s] for s in df["source"]]), df["split"]
    )
    report = quality_report(
        df, excluded, len(images), images["source"].nunique(), unsure, missing_test, cross_sim
    )
    if cross_sim >= cfg["min_similarity"]:
        sys.exit(f"two splits share a near-copy (similarity {cross_sim:.3f})")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_yolo(df, RAW_DIR, OUT_DIR)
    rover = np.stack([features[s] for s in df["source"]])
    inat, report["inat"] = add_inat(cfg, valid_fold, rover, OUT_DIR)
    cols = ["source", "file", "split", "group", "n_pigeons", "count_bin", "n_boxes_dropped"]
    pd.concat([df[cols], inat], ignore_index=True).to_csv(OUT_DIR / "metadata.csv", index=False)
    pd.DataFrame(excluded, columns=["source", "reason"]).to_csv(
        OUT_DIR / "excluded.csv", index=False
    )
    (OUT_DIR / "quality.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
