"""Search the student's hyperparameters with Optuna (run by hand, not a pipeline stage).

Settings in params.yaml (`tune_student`). One Optuna study per mode, for the student alone and for the distilled student, with the same budget. Each trial trains a student on `train` with the sampled values and is scored by the macro-F1 on `valid` after its last epoch. Trials that fall behind the median of the others on `valid` are stopped early. The first trial of each mode is the current `train_student` recipe, the reference to beat. The test set is never read.

Every trial is an MLflow run, nested in one run per mode (experiment `piaf-classifier-tuning`). The studies are stored in outputs/tuning/optuna.db, so an interrupted search resumes where it stopped (delete the file to start over, e.g. after changing the search space). Writes outputs/tuning/best_<mode>.json (with how much each setting mattered) and prints what to copy into params.yaml (`train_student.<mode>`): the stage then trains with it.

Run: uv run python src/scripts/tune_student.py [baseline|distill]   (both by default)
"""

import json
import sys
import time
from pathlib import Path

import mlflow
import optuna
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from train_student import fit, teacher_logits

from utils.device import pick_device
from utils.species import load_crops
from utils.tracking import init_mlflow, lineage

OUT_DIR = ROOT / "outputs" / "tuning"


def suggest(trial, space):
    """Sample every setting: a list is a choice, {log: [low, high]} a log-uniform float."""
    values = {
        k: trial.suggest_float(k, *v["log"], log=True)
        if isinstance(v, dict)
        else trial.suggest_categorical(k, v)
        for k, v in space.items()
    }
    # 3 significant digits, so the best values read well in params.yaml
    return {k: float(f"{v:.3g}") if isinstance(v, float) else v for k, v in values.items()}


def tune(mode, params, df, soft, device):
    tcfg = params["tune_student"]
    base = params["train_student"][mode]
    # the distilled student has two more knobs: its recipe already has `alpha` and `temperature`
    space = tcfg["space"] | (tcfg["distill_space"] if "alpha" in base else {})

    study = optuna.create_study(
        study_name=f"tune_{mode}",
        storage=f"sqlite:///{OUT_DIR / 'optuna.db'}",
        load_if_exists=True,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=tcfg["seed"], n_startup_trials=5),
        # the first trials are never stopped; the others stop below the median of the finished ones
        pruner=optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=4),
    )
    if not study.trials:
        study.enqueue_trial({k: base[k] for k in space})  # the reference first

    def objective(trial):
        cfg = {**base, **suggest(trial, space)}
        last, pruned = {}, False

        def on_epoch(epoch, metrics):
            mlflow.log_metrics(metrics, step=epoch)
            last.update(metrics)
            trial.report(metrics["valid_macro_f1"], epoch)
            if trial.should_prune():
                raise optuna.TrialPruned

        with mlflow.start_run(run_name=f"{mode}_trial_{trial.number}", nested=True):
            mlflow.set_tags(
                {
                    "stage": f"tune_{mode}",
                    "trial": trial.number,
                    "reference": str(trial.number == 0),
                }
            )
            mlflow.log_params({f"cfg_{k}": v for k, v in cfg.items()})
            start = time.time()
            try:
                fit(cfg, params["classifier"]["seed"], df, soft, device, on_epoch=on_epoch)
            except optuna.TrialPruned:
                pruned = True
            mlflow.set_tag("pruned", str(pruned))
            mlflow.log_metrics(
                {
                    "final_valid_macro_f1": last["valid_macro_f1"],
                    "train_minutes": (time.time() - start) / 60,
                }
            )
        if pruned:
            raise optuna.TrialPruned
        return last["valid_macro_f1"]

    with mlflow.start_run(run_name=f"tune_{mode}"):
        mlflow.set_tags(
            {"stage": f"tune_{mode}", **lineage("prepare_species_data", "crop_species")}
        )
        mlflow.log_params({"n_trials": tcfg["n_trials"], "space": json.dumps(space)})
        study.optimize(objective, n_trials=max(tcfg["n_trials"] - len(study.trials), 0))

        done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        best = study.best_trial  # a tie keeps the earliest, the reference
        summary = {
            "mode": mode,
            "reference_valid_macro_f1": study.trials[0].value,
            "best_valid_macro_f1": best.value,
            "best_trial": best.number,
            "params": {
                k: float(f"{v:.3g}") if isinstance(v, float) else v for k, v in best.params.items()
            },
            "completed": len(done),
            "pruned": len(study.trials) - len(done),
        }
        mlflow.log_metrics(
            {k: summary[k] for k in ("reference_valid_macro_f1", "best_valid_macro_f1")}
        )
        if len(done) >= 2:  # which settings moved the score (PED-ANOVA): what to keep tuning
            summary["importances"] = {
                k: round(v, 3) for k, v in optuna.importance.get_param_importances(study).items()
            }
            mlflow.log_metrics({f"importance_{k}": v for k, v in summary["importances"].items()})
        (OUT_DIR / f"best_{mode}.json").write_text(json.dumps(summary, indent=2) + "\n")
        mlflow.log_artifact(str(OUT_DIR / f"best_{mode}.json"))
    print(
        f"\nCopy into params.yaml, under train_student.{mode}:\n{yaml.safe_dump(summary['params'])}"
    )


def main(modes):
    params = yaml.safe_load((ROOT / "params.yaml").read_text())
    df = load_crops(params["classifier"]["valid_fold"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    init_mlflow("piaf-classifier-tuning")
    for mode in modes:
        tune(mode, params, df, teacher_logits(df) if mode == "distill" else None, pick_device())


if __name__ == "__main__":
    if len(sys.argv) > 2 or (len(sys.argv) == 2 and sys.argv[1] not in ("baseline", "distill")):
        sys.exit("usage: tune_student.py [baseline|distill]")
    main(sys.argv[1:] or ["baseline", "distill"])
