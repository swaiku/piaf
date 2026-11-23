"""MLflow setup and run lineage, shared by the pipeline scripts."""

import os
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # figures go to MLflow, no window
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import yaml
from dotenv import load_dotenv
from sklearn.metrics import classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parents[2]


def init_mlflow(experiment):
    """Point MLflow at MLFLOW_TRACKING_URI and select the experiment.

    The variable comes from the shell or from `.env` (ignored by Git, see `.env.example`).
    Without it, runs go to the local `mlflow.db`.
    """
    load_dotenv(ROOT / ".env")
    uri = os.environ.get("MLFLOW_TRACKING_URI") or f"sqlite:///{ROOT / 'mlflow.db'}"
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment)
    mlflow.enable_system_metrics_logging()  # CPU, memory and GPU use during the run


def lineage(*stages):
    """Git commit and DVC version of the outputs of `stages`, to trace a model to its code and data."""

    def git(*args):
        out = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False)
        return out.stdout.strip()

    # only the files that change a run: dvc repro rewrites dvc.lock and metrics/ as it goes
    code = ["src", "params.yaml", "dvc.yaml", "pyproject.toml", "uv.lock"]
    dirty = bool(git("status", "--porcelain", "--", *code))
    tags = {"git_commit": git("rev-parse", "HEAD"), "git_dirty": str(dirty)}
    locked = yaml.safe_load((ROOT / "dvc.lock").read_text())["stages"]
    for stage in stages:
        lock = locked.get(stage)
        if lock:  # absent until the stage has run once under dvc
            tags.update({f"dvc_{Path(o['path']).name}": o["md5"] for o in lock["outs"]})
    return tags


def dataset(df, name, source):
    """An MLflow dataset for one part of the crops, so metrics can be linked to it."""
    cols = ["file", "crop", "label", "observer", "fold"]
    return mlflow.data.from_pandas(df[cols], source=str(source), name=name, targets="label")


def log_data_stats(df, classes):
    """Size of every part, in total and per class, as params (to see what a run was trained on)."""
    counts = df.groupby(["part", "label"]).size()
    params = {f"n_{part}": int((df["part"] == part).sum()) for part in ("train", "valid", "test")}
    params |= {
        f"n_{part}_{c}": int(counts.get((part, c), 0))
        for part in ("train", "valid", "test")
        for c in classes
    }
    mlflow.log_params(params)


def log_scores(prefix, y, probs, classes, model_id=None, dataset=None):
    """Log accuracy, macro-F1, per-class precision, recall and F1, and the confusion matrix.

    With `model_id` and `dataset` the metrics are linked to that logged model and that data.
    """
    pred = probs.argmax(1)
    labels = range(len(classes))
    rep = classification_report(
        y, pred, labels=labels, target_names=classes, output_dict=True, zero_division=0
    )
    metrics = {
        f"{prefix}_accuracy": rep["accuracy"],
        f"{prefix}_macro_f1": rep["macro avg"]["f1-score"],
        f"{prefix}_n": len(y),
    }
    for c in classes:
        for key, name in (("precision", "precision"), ("recall", "recall"), ("f1-score", "f1")):
            metrics[f"{prefix}_{name}_{c}"] = rep[c][key]
    mlflow.log_metrics(metrics, model_id=model_id, dataset=dataset)

    cm = confusion_matrix(y, pred, labels=labels)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(labels, classes, rotation=45, ha="right")
    ax.set_yticks(labels, classes)
    ax.set(xlabel="predicted", ylabel="true", title=f"{prefix} confusion matrix")
    for i, j in np.ndindex(cm.shape):
        ax.text(j, i, cm[i, j], ha="center", va="center")
    fig.tight_layout()
    mlflow.log_figure(fig, f"confusion_matrix_{prefix}.png")
    plt.close(fig)
    return metrics


def tag_model(info, tags, description):
    """Ids of the logged model just created, and tags on it, so its page says what it is.

    There is no MLflow registry: the release manifest is the registry (contracts/README.md).
    A logged model is found by its `model_id`.
    """
    run_id = mlflow.active_run().info.run_id
    mlflow.set_logged_model_tags(
        info.model_id, {**{k: str(v) for k, v in tags.items()}, "description": description}
    )
    mlflow.set_tags({"model_id": info.model_id})
    return {"model_id": info.model_id, "run_id": run_id}
