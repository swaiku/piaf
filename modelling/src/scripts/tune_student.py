"""Search the student's hyperparameters (run by hand, not a pipeline stage).

Settings in params.yaml (`tune_student`). Random search, for the student alone and for the distilled student: each trial trains a student on `train` with the sampled values and is scored by the macro-F1 on `valid` after its last epoch. The first trial of each mode uses the current values, as the reference to beat. The test set is never read.

Every trial is an MLflow run, nested in one run per mode. Writes outputs/tuning/best_<mode>.json and prints what to copy into params.yaml (`train_student.<mode>`): the stage then trains with it.

Run: uv run python src/scripts/tune_student.py [baseline|distill]   (both by default)
"""

import json
import sys
import time
from pathlib import Path

import mlflow
import yaml
from scipy.stats import loguniform
from sklearn.model_selection import ParameterSampler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from train_student import fit, pick_device, teacher_logits
from utils.species import load_crops
from utils.tracking import init_mlflow, lineage

OUT_DIR = ROOT / "outputs" / "tuning"


def sampler(space, n, seed):
    """`n` random draws: a list is sampled uniformly, {log: [low, high]} log-uniformly."""
    dist = {k: loguniform(*v["log"]) if isinstance(v, dict) else v for k, v in space.items()}
    return [
        {k: float(f"{v:.3g}") if hasattr(v, "dtype") else v for k, v in t.items()}
        for t in ParameterSampler(dist, n, random_state=seed)
    ]


def tune(mode, params, df, soft, device):
    tcfg = params["tune_student"]
    base = params["train_student"][mode]
    # the distilled student has two more knobs: its recipe already has `alpha` and `temperature`
    space = tcfg["space"] | (tcfg["distill_space"] if "alpha" in base else {})
    # the reference first, then the draws
    trials = [{}] + sampler(space, tcfg["n_trials"], tcfg["seed"])

    results = []
    with mlflow.start_run(run_name=f"tune_{mode}"):
        mlflow.set_tags({"stage": f"tune_{mode}", **lineage("crop_species")})
        mlflow.log_params({"n_trials": len(trials), "space": json.dumps(space)})
        for i, trial in enumerate(trials):
            cfg = {**base, **trial}
            last = {}
            with mlflow.start_run(run_name=f"{mode}_trial_{i}", nested=True):
                mlflow.set_tags({"stage": f"tune_{mode}", "trial": i, "reference": str(i == 0)})
                mlflow.log_params({f"cfg_{k}": v for k, v in cfg.items()})
                start = time.time()
                fit(
                    cfg,
                    mode,
                    params["classifier"]["seed"],
                    df,
                    soft,
                    device,
                    on_epoch=lambda e, m: (mlflow.log_metrics(m, step=e), last.update(m)),
                )
                mlflow.log_metrics(
                    {
                        "final_valid_macro_f1": last["valid_macro_f1"],
                        "train_minutes": (time.time() - start) / 60,
                    }
                )
            results.append({"trial": i, "valid_macro_f1": last["valid_macro_f1"], "changed": trial})
            print(
                f"{mode} trial {i}: valid macro-F1 {last['valid_macro_f1']:.4f} {trial}", flush=True
            )

        best = max(
            results, key=lambda r: r["valid_macro_f1"]
        )  # a tie keeps the earliest, the reference
        summary = {
            "mode": mode,
            "reference_valid_macro_f1": results[0]["valid_macro_f1"],
            "best_valid_macro_f1": best["valid_macro_f1"],
            "best_trial": best["trial"],
            "params": best["changed"],
            "trials": results,
        }
        mlflow.log_metrics(
            {k: summary[k] for k in ("reference_valid_macro_f1", "best_valid_macro_f1")}
        )
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        (OUT_DIR / f"best_{mode}.json").write_text(json.dumps(summary, indent=2) + "\n")
        mlflow.log_artifact(str(OUT_DIR / f"best_{mode}.json"))
    print(
        f"\nCopy into params.yaml, under train_student.{mode}:\n{yaml.safe_dump(best['changed'])}"
    )


def main(modes):
    params = yaml.safe_load((ROOT / "params.yaml").read_text())
    df = load_crops(params["classifier"]["valid_fold"])
    init_mlflow("piaf-classifier-tuning")
    for mode in modes:
        tune(mode, params, df, teacher_logits(df) if mode == "distill" else None, pick_device())


if __name__ == "__main__":
    if len(sys.argv) > 2 or (len(sys.argv) == 2 and sys.argv[1] not in ("baseline", "distill")):
        sys.exit("usage: tune_student.py [baseline|distill]")
    main(sys.argv[1:] or ["baseline", "distill"])
