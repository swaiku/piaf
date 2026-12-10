"""Measure what the `other` class brings (run by hand, not a pipeline stage).

Trains the student alone (`train_student.baseline`) twice per seed: with the `other` crops in train,
and without them. Without them the head keeps its 4 outputs but never sees an `other` label, so only
the 3 pigeon columns are read (renormalized). Both models then face the same frozen test set, which
still holds `other` birds, as the phone will. The abstention threshold is chosen on valid as in
`eval_classifier` (`eval_classifier.coverage`).

On test, per model:
- pigeon_macro_f1: macro-F1 over the 3 pigeon species, on the pigeon crops only;
- other_answered_as_pigeon: share of the `other` crops answered (not abstained) with a pigeon species;
- answered_precision: share of right answers among the answered crops, an `other` bird named as a
  pigeon counting as wrong. What a user sees.

Writes metrics/other_class.json (mean and every seed).

Run: uv run python src/scripts/measure_other_class.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from train_student import Crops, fit, predict

from utils.device import pick_device
from utils.species import CLASSES, load_crops

OUT = ROOT / "metrics" / "other_class.json"
OTHER = CLASSES.index("other")
PIGEONS = [i for i in range(len(CLASSES)) if i != OTHER]
N_SEEDS = 3


def pigeon_only(probs):
    """The 3 pigeon columns, renormalized, padded back to the class order with a 0 for `other`."""
    p = probs.copy()
    p[:, OTHER] = 0
    return p / p.sum(1, keepdims=True)


def scores(valid_probs, test_probs, y, coverage):
    threshold = float(np.quantile(valid_probs.max(1), 1 - coverage))
    pred, answered = test_probs.argmax(1), test_probs.max(1) >= threshold
    pigeon, other = y != OTHER, y == OTHER
    pigeon_pred = test_probs[:, PIGEONS].argmax(1)  # species among pigeons, `other` aside
    return {
        "pigeon_macro_f1": f1_score(
            y[pigeon], np.array(PIGEONS)[pigeon_pred[pigeon]], average="macro"
        ),
        "pigeons_called_other": float((pred[pigeon] == OTHER).mean()),
        "other_answered_as_pigeon": float((answered[other] & (pred[other] != OTHER)).mean()),
        "answered_precision": float((pred[answered] == y[answered]).mean()),
        "coverage": float(answered.mean()),
        "abstention_threshold": threshold,
    }


def main():
    params = yaml.safe_load((ROOT / "params.yaml").read_text())
    cfg, seed0 = params["train_student"]["baseline"], params["classifier"]["seed"]
    coverage = params["eval_classifier"]["coverage"]
    df = load_crops(params["classifier"]["valid_fold"])
    without = df[(df["part"] != "train") | (df["y"] != OTHER)].reset_index(drop=True)
    device = pick_device()

    runs = {"with_other": [], "without_other": []}
    for seed in range(seed0, seed0 + N_SEEDS):
        for name, data in (("with_other", df), ("without_other", without)):
            model, eval_tf, valid_probs = fit(cfg, seed, data, None, device)
            test = data[data["part"] == "test"]
            test_probs = predict(
                model, torch.utils.data.DataLoader(Crops(test, eval_tf), batch_size=64), device
            )
            if name == "without_other":
                valid_probs, test_probs = pigeon_only(valid_probs), pigeon_only(test_probs)
            runs[name].append(
                {"seed": seed} | scores(valid_probs, test_probs, test["y"].to_numpy(), coverage)
            )
            print(name, runs[name][-1], flush=True)

    report = {
        "n_seeds": N_SEEDS,
        "n_test": int((df["part"] == "test").sum()),
        "n_test_other": int(((df["part"] == "test") & (df["y"] == OTHER)).sum()),
        "n_train_other": int(((df["part"] == "train") & (df["y"] == OTHER)).sum()),
    }
    for name, rows in runs.items():
        keys = [k for k in rows[0] if k != "seed"]
        report[name] = {
            "mean": {k: round(float(np.mean([r[k] for r in rows])), 4) for k in keys},
            "seeds": rows,
        }
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {k: v["mean"] if isinstance(v, dict) else v for k, v in report.items()}, indent=2
        )
    )


if __name__ == "__main__":
    main()
