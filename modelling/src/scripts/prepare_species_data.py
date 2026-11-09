"""Clean the iNaturalist photos and split them by photographer (stage `prepare_species_data`).

Settings in params.yaml. Excludes the photos rejected in the review, corrupt or too small files, and duplicates. Splits by photographer, so one person is never in both train and test. The test set is frozen in data/curation/test_set.csv and never changes. Writes data/processed/species/.

Run once, to freeze the test set:
uv run python src/scripts/prepare_species_data.py --freeze-test
uv run dvc repro prepare_species_data
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw" / "inat"
REVIEW_CSV = ROOT / "data" / "curation" / "inat_review.csv"
TEST_CSV = ROOT / "data" / "curation" / "test_set.csv"
OUT_DIR = ROOT / "data" / "processed" / "species"


def dhash(img, size=8):
    """64-bit difference hash: survives resizing and recompression, not cropping."""
    small = np.asarray(img.convert("L").resize((size + 1, size), Image.LANCZOS), dtype=np.int16)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int(sum(1 << i for i, b in enumerate(bits) if b))


def check_images(meta, raw_dir, min_side):
    """Open every image. Returns (meta with a `hash` column, excluded rows)."""
    hashes, excluded = {}, []
    for f in meta["file"]:
        try:
            with Image.open(raw_dir / f) as img:
                img.verify()  # verify() leaves the image unusable, so open it again
            with Image.open(raw_dir / f) as img:
                if min(img.size) < min_side:
                    excluded.append({"file": f, "reason": "too_small"})
                    continue
                hashes[f] = dhash(img)
        except (OSError, SyntaxError):
            excluded.append({"file": f, "reason": "corrupt"})
    ok = meta[meta["file"].isin(hashes)].copy()
    ok["hash"] = ok["file"].map(hashes)
    return ok, excluded


def find_duplicates(files, hashes, max_distance):
    """Map each duplicate to the first photo it copies, in the given order."""
    h = np.array(hashes, dtype=np.uint64)
    dup_of, kept = {}, []
    for i, f in enumerate(files):
        if kept:
            dist = np.bitwise_count(h[kept] ^ h[i])
            j = int(np.argmin(dist))
            if dist[j] <= max_distance:
                dup_of[f] = files[kept[j]]
                continue
        kept.append(i)
    return dup_of


def group_folds(df, n_folds, seed):
    """Fold number per row, grouped by observer and stratified by label."""
    folds = np.zeros(len(df), dtype=int)
    cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for k, (_, idx) in enumerate(cv.split(df, df["label"], df["observer"])):
        folds[idx] = k
    return folds


def assign_split(df, n_folds, seed, frozen=None):
    """Add `split` and `fold` columns. Returns (split df, excluded rows).

    Without `frozen`, fold 0 becomes the test set. With `frozen` (the frozen test
    files and observers), those files are the test set and other photos of the same
    observers are excluded.
    """
    df = df.sort_values("file").reset_index(drop=True)
    excluded = []
    if frozen is None:
        is_test = group_folds(df, n_folds, seed) == 0
    else:
        is_test = df["file"].isin(frozen["file"]).to_numpy()
        leak = ~is_test & df["observer"].isin(frozen["observer"]).to_numpy()
        excluded = [{"file": f, "reason": "test_observer"} for f in df.loc[leak, "file"]]
        df, is_test = df[~leak].reset_index(drop=True), is_test[~leak]
    df["split"] = np.where(is_test, "test", "train")
    df["fold"] = -1
    train = df["split"] == "train"
    df.loc[train, "fold"] = group_folds(df[train], n_folds, seed)
    return df, excluded


def clean(meta, review, raw_dir, cfg):
    """All the quality checks. Returns (clean meta, excluded rows)."""
    rejected = review[(review["decision"] != "keep") & review["file"].isin(meta["file"])]
    excluded = [{"file": f, "reason": d} for f, d in zip(rejected["file"], rejected["decision"])]
    meta = meta[~meta["file"].isin(rejected["file"])].sort_values("file")

    meta, bad = check_images(meta, raw_dir, cfg["min_side"])
    excluded += bad

    dup_of = find_duplicates(meta["file"].tolist(), meta["hash"].tolist(), cfg["dup_distance"])
    excluded += [{"file": f, "reason": f"duplicate_of:{d}"} for f, d in dup_of.items()]
    return meta[~meta["file"].isin(dup_of)].drop(columns="hash"), excluded


def quality_report(split, excluded, n_raw, missing_test):
    test_obs = set(split.loc[split["split"] == "test", "observer"])
    train_obs = set(split.loc[split["split"] == "train", "observer"])
    per_class = split.groupby(["label", "split"]).size().unstack(fill_value=0)
    reasons = pd.Series([e["reason"].split(":")[0] for e in excluded], dtype=str)
    counts = split["label"].value_counts()
    return {
        "images": {"raw": n_raw, "kept": len(split), "excluded": len(excluded)},
        "per_class": {k: {s: int(n) for s, n in v.items()} for k, v in per_class.T.items()},
        "excluded_by_reason": {k: int(n) for k, n in reasons.value_counts().items()},
        "imbalance_ratio": round(float(counts.max() / counts.min()), 3),
        "shared_observers": len(test_obs & train_obs),
        "test_set_missing": len(missing_test),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--freeze-test", action="store_true", help="create data/curation/test_set.csv (once)"
    )
    args = parser.parse_args(argv)

    cfg = yaml.safe_load((ROOT / "params.yaml").read_text())["prepare_species_data"]
    meta = pd.read_csv(RAW_DIR / "metadata.csv")
    review = (
        pd.read_csv(REVIEW_CSV)
        if REVIEW_CSV.exists()
        else pd.DataFrame(columns=["file", "decision"])
    )
    clean_meta, excluded = clean(meta, review, RAW_DIR, cfg)

    if args.freeze_test:
        if TEST_CSV.exists():
            sys.exit(f"{TEST_CSV} exists: the test set is frozen. Delete it only on purpose.")
        split, _ = assign_split(clean_meta, cfg["n_folds"], cfg["seed"])
        test = split.loc[split["split"] == "test", ["file", "label", "observer"]]
        test.to_csv(TEST_CSV, index=False)
        print(f"froze {len(test)} test images in {TEST_CSV}")
        print(test["label"].value_counts().to_string())
        return

    if not TEST_CSV.exists():
        sys.exit(f"{TEST_CSV} is missing: run this script once with --freeze-test")
    frozen = pd.read_csv(TEST_CSV)
    split, leak = assign_split(clean_meta, cfg["n_folds"], cfg["seed"], frozen)
    excluded += leak
    missing_test = sorted(set(frozen["file"]) - set(split["file"]))
    if missing_test:
        print(f"warning: {len(missing_test)} frozen test images are excluded or gone:")
        print("  " + ", ".join(missing_test))

    report = quality_report(split, excluded, len(meta), missing_test)
    if report["shared_observers"]:
        sys.exit(f"{report['shared_observers']} observers are in both train and test")
    no_test = set(split["label"]) - set(split.loc[split["split"] == "test", "label"])
    if no_test:
        sys.exit(f"no test images for {sorted(no_test)}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cols = ["file", "label", "taxon", "observer", "split", "fold"]
    split[cols].to_csv(OUT_DIR / "split.csv", index=False)
    pd.DataFrame(excluded, columns=["file", "reason"]).sort_values("file").to_csv(
        OUT_DIR / "excluded.csv", index=False
    )
    (OUT_DIR / "quality.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
