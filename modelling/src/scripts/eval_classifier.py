"""Compare the teacher and the students (stage `eval_classifier`).

Settings in params.yaml. The teacher, the student alone (`baseline`) and the distilled student (`distill`). For each model: accuracy and macro-F1 on valid and on the frozen test set, and the abstention. The abstention threshold is chosen on valid so the model answers `coverage` of the photos; the test set only reports what that threshold gives.

It also checks the iteration 2 criteria of the root README:
- accuracy on the 80% of test photos the model is most sure about: the distilled student must reach 85% of the teacher's (90% as a stretch goal);
- the distilled student must beat the same student trained alone by 2 points of macro-F1.

Writes metrics/eval_classifier.json and logs one MLflow run with a child run per model.

Run: uv run dvc repro eval_classifier
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import yaml
from mlflow.exceptions import MlflowException
from scipy.special import softmax
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from utils.species import CLASSES, CROP_DIR, load_crops
from utils.tracking import dataset, init_mlflow, lineage, log_scores

METRICS_JSON = ROOT / "metrics" / "eval_classifier.json"
TOP_SHARE = 0.8  # the iteration 2 metric: the 80% of photos the model is most sure about
RATIO_TARGET, RATIO_STRETCH, F1_GAIN_TARGET = 0.85, 0.90, 0.02
KEYS = ("test_accuracy", "test_macro_f1", "test_top80_accuracy")


def top_share_accuracy(probs, y, share=TOP_SHARE):
    """Accuracy on the `share` of photos with the highest top probability."""
    kept = np.argsort(-probs.max(1))[: int(np.ceil(share * len(y)))]
    return accuracy_score(y[kept], probs[kept].argmax(1))


def abstention(probs, y, threshold):
    """Share of photos answered (top probability >= threshold) and accuracy of those answers."""
    kept = probs.max(1) >= threshold
    return {
        "coverage": kept.mean(),
        "precision": accuracy_score(y[kept], probs[kept].argmax(1)) if kept.any() else float("nan"),
    }


def abstention_curve(probs, y):
    """Coverage and precision when the threshold moves over every top probability."""
    rows = [{"threshold": t, **abstention(probs, y, t)} for t in np.unique(probs.max(1))]
    return pd.DataFrame(rows)


def evaluate(m, coverage):
    # the threshold that keeps `coverage` of valid: the (1 - coverage) quantile of its top probabilities
    threshold = float(np.quantile(m["valid"].max(1), 1 - coverage))
    out = {"abstention_threshold": threshold}
    for name in ("valid", "test"):
        p, y = m[name], m[f"{name}_y"]
        out[name] = {
            "accuracy": accuracy_score(y, p.argmax(1)),
            "macro_f1": f1_score(y, p.argmax(1), average="macro"),
            "top80_accuracy": top_share_accuracy(p, y),
            **abstention(p, y, threshold),
            "n": len(y),
        }
    out["test"]["confusion_matrix"] = confusion_matrix(
        m["test_y"], m["test"].argmax(1), labels=range(len(CLASSES))
    ).tolist()
    return out


def load_models(df):
    """Probabilities on valid and test of every model, with the id of its logged model."""
    out_dir = ROOT / "outputs"
    logits = np.load(out_dir / "teacher" / "logits.npz", allow_pickle=False)["logits"]
    teacher = {}
    for part in ("valid", "test"):
        rows = (df["part"] == part).to_numpy()
        teacher[part] = softmax(logits[rows], axis=1)
        teacher[f"{part}_y"] = df["y"].to_numpy()[rows]
    models = {"teacher": teacher}
    for name in ("baseline", "distill"):
        models[name] = dict(np.load(out_dir / name / "probs.npz"))
    for name, m in models.items():
        m["model_id"] = json.loads((out_dir / name / "model.json").read_text())["model_id"]
    return models


def criteria(report):
    """The iteration 2 criteria of the root README."""
    top = {n: r["test"]["top80_accuracy"] for n, r in report.items()}
    gain = report["distill"]["test"]["macro_f1"] - report["baseline"]["test"]["macro_f1"]
    ratio = top["distill"] / top["teacher"]
    return {
        "top80_ratio_to_teacher": ratio,
        "top80_ratio_ok": bool(ratio >= RATIO_TARGET),
        "top80_ratio_stretch_ok": bool(ratio >= RATIO_STRETCH),
        "f1_gain_over_student_alone": gain,
        "f1_gain_ok": bool(gain >= F1_GAIN_TARGET),
    }


def log_to_mlflow(report, models, df, coverage):
    """One run for the stage, a child run per model, and the comparison on the parent."""
    init_mlflow("piaf-classifier")
    with mlflow.start_run(run_name="eval_classifier"):
        mlflow.set_tags(
            {"stage": "eval_classifier", **lineage("prepare_species_data", "crop_species")}
        )
        mlflow.log_param("coverage", coverage)
        test = dataset(df[df["part"] == "test"], "species_test", CROP_DIR / "metadata.csv")
        curves, rows = {}, []
        for name, m in models.items():
            r = report[name]
            # one child run per model, with the same metric names in each: MLflow can compare
            # them (select the children, click Compare)
            with mlflow.start_run(run_name=f"eval_{name}", nested=True):
                source_model_id = m["model_id"]
                model_id = source_model_id
                try:
                    mlflow.get_logged_model(source_model_id)
                except MlflowException as error:
                    if error.error_code != "RESOURCE_DOES_NOT_EXIST":
                        raise
                    # DVC can restore models registered on a different tracking server.
                    model_id = None
                mlflow.set_tags(
                    {"stage": "eval_classifier", "model": name, "model_id": source_model_id}
                )
                mlflow.log_input(test, context="testing")
                # linked to the logged model and to the test set
                scores = log_scores("test", m["test_y"], m["test"], CLASSES, model_id, test)
                scores |= log_scores("valid", m["valid_y"], m["valid"], CLASSES, model_id)
                extra = {
                    "abstention_threshold": r["abstention_threshold"],
                    "test_coverage": r["test"]["coverage"],
                    "test_precision": r["test"]["precision"],
                    "test_top80_accuracy": r["test"]["top80_accuracy"],
                }
                mlflow.log_metrics(extra, model_id=model_id, dataset=test)
                curves[name] = abstention_curve(m["test"], m["test_y"])
                mlflow.log_table(curves[name], "abstention_curve_test.json")
            rows.append({"model": name, **scores, **extra})

        table = pd.DataFrame(rows).sort_values("test_macro_f1", ascending=False)
        mlflow.log_table(table, "comparison.json")
        # the iteration 2 criteria as metrics, so they show in the charts
        mlflow.log_metrics({f"iteration2_{k}": float(v) for k, v in criteria(report).items()})

        fig, ax = plt.subplots(figsize=(6, 4))
        width = 0.25
        for i, key in enumerate(KEYS):
            ax.bar(np.arange(len(table)) + i * width, table[key], width, label=key)
        ax.set_xticks(np.arange(len(table)) + width, table["model"])
        ax.set(ylim=(0, 1), title="Test set (best macro-F1 first)")
        ax.legend(fontsize=7)
        fig.tight_layout()
        mlflow.log_figure(fig, "comparison.png")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(5, 4))
        for name, curve in curves.items():
            ax.plot(curve["coverage"], curve["precision"], label=name)
        ax.set(
            xlabel="coverage (share of photos answered)",
            ylabel="precision of the answers",
            title="Abstention, test set",
        )
        ax.legend()
        fig.tight_layout()
        mlflow.log_figure(fig, "abstention_curves_test.png")
        plt.close(fig)
        mlflow.log_artifact(str(METRICS_JSON))


def main():
    params = yaml.safe_load((ROOT / "params.yaml").read_text())
    df = load_crops(params["classifier"]["valid_fold"])
    coverage = params["eval_classifier"]["coverage"]
    models = load_models(df)

    report = {n: evaluate(m, coverage) for n, m in models.items()}
    out = {"models": report, "roadmap_iteration_2": criteria(report)}
    # NaN (a model that answers no photo) becomes null: DVC cannot read NaN
    out = json.loads(
        json.dumps(out), parse_float=lambda s: round(float(s), 4), parse_constant=lambda c: None
    )
    METRICS_JSON.write_text(json.dumps(out, indent=2) + "\n")

    log_to_mlflow(report, models, df, coverage)
    for name, r in report.items():
        t = r["test"]
        print(
            f"{name:9s} test acc {t['accuracy']:.3f}  F1 {t['macro_f1']:.3f}  "
            f"top80 {t['top80_accuracy']:.3f}  answers {t['coverage']:.0%} at {t['precision']:.3f}"
        )
    print(json.dumps(criteria(report), indent=2))


if __name__ == "__main__":
    main()
