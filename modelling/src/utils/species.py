"""The species crops, split into train, valid and test."""

import numpy as np
import pandas as pd

CLASSES = ["feral_pigeon", "wood_pigeon", "collared_dove", "other"]


def load_crops(crops_csv, valid_fold):
    """Crops with a `part` column and a `y` class index.

    test: the frozen test set (never used to train or to choose anything).
    valid: the cross-validation fold `valid_fold` of the training photos.
    train: the other folds. The folds are grouped by photographer, so no photographer is in two parts.
    """
    df = pd.read_csv(crops_csv)
    df = df[df["crop"].notna()].sort_values("file").reset_index(drop=True)
    df["part"] = np.where(
        df["split"] == "test", "test", np.where(df["fold"] == valid_fold, "valid", "train")
    )
    df["y"] = df["label"].map({c: i for i, c in enumerate(CLASSES)})
    return df
