"""The species crops, split into train, valid and test."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CROP_DIR = ROOT / "data" / "interim" / "inat_crops"  # stage crop_species
SPLIT_CSV = ROOT / "data" / "processed" / "species" / "split.csv"  # stage prepare_species_data
CLASSES = ["feral_pigeon", "wood_pigeon", "collared_dove", "other"]


def load_crops(valid_fold, crop_dir=CROP_DIR, split_csv=SPLIT_CSV):
    """Crops with a `part` column and a `y` class index.

    The crops (a photo with no bird has none) are joined to the split by photo. The split keeps only
    the photos that passed the cleaning, so the crops of the others are left out.
    test: the frozen test set (never used to train or to choose anything).
    valid: the cross-validation fold `valid_fold` of the training photos.
    train: the other folds. The folds are grouped by photographer, so no photographer is in two parts.
    """
    crops = pd.read_csv(Path(crop_dir) / "metadata.csv", usecols=["file", "crop"])
    df = pd.read_csv(split_csv).merge(crops, on="file")
    df = df[df["crop"].notna()].sort_values("file").reset_index(drop=True)
    df["part"] = np.where(
        df["split"] == "test", "test", np.where(df["fold"] == valid_fold, "valid", "train")
    )
    df["y"] = df["label"].map({c: i for i, c in enumerate(CLASSES)})
    return df
