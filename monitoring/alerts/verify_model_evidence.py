"""Verify the evidence downloaded from a PIAF model iteration."""

import argparse
import hashlib
import re
import subprocess
from functools import reduce
from operator import getitem
from pathlib import Path

from model_iteration import (
    ROOT,
    candidate_version,
    comparison_checks,
    evaluation_inputs,
    read,
)

APP_STAGES = ("download_app_photos", "label_app_photos")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def hashes(stage, entries):
    return {item["path"]: item["md5"] for item in stage[entries]}


def verify_isolation(folder):
    before = read(folder / "normal-api-before.json")
    after = read(folder / "normal-api-after.json")
    require(before == after, "The normal API release changed during simulation")
    return f"normal API unchanged ({after['version']})"


def verify(folder, *, comparison_only=False, distillation_only=False):
    import yaml

    run = read(folder / "run.json")
    proof = read(folder / "distillation.json")
    version = run["candidate"]
    sha = run["github_sha"]
    require(re.fullmatch(r"[0-9a-f]{40}", sha), "Invalid Git SHA")
    before = read(folder / "api-before.json")
    require(
        version == candidate_version(before["version"], run["taken_versions"]),
        "Candidate is not the next free version after the active one",
    )
    require(
        (proof["observed_version"], proof["candidate_version"])
        == (run["observed_version"], version),
        "Iteration versions differ from the run inputs",
    )
    student = read(folder / "model.json")
    require(proof["mlflow_run_id"] == student["run_id"], "MLflow run IDs differ")
    require(digest(folder / "model.pt") == proof["checkpoint_sha256"], "Wrong weights")
    initial = (folder / "input.lock").read_bytes()
    committed = yaml.safe_load(
        subprocess.check_output(["git", "show", f"{sha}:modelling/dvc.lock"], cwd=ROOT)
    )["stages"]
    used = yaml.safe_load(initial)["stages"]
    # the workflow refreshes the app photos at every run; everything else comes from the commit
    require(
        {k: v for k, v in used.items() if k not in APP_STAGES}
        == {k: v for k, v in committed.items() if k not in APP_STAGES},
        "Input lock differs from the Git commit",
    )
    original = yaml.safe_load(initial)["stages"]["distill_student"]
    trained = yaml.safe_load((folder / "distillation.lock").read_bytes())["stages"][
        "distill_student"
    ]
    # the app crops come from this run's refresh, not from the commit's distill_student entry
    locked_inputs = hashes(original, "deps") | hashes(used["label_app_photos"], "outs")
    actual_inputs = hashes(trained, "deps")
    for path in (
        "data/interim/inat_crops",
        "data/processed/species/split.csv",
        "outputs/teacher",
        "data/interim/app_crops",
    ):
        require(actual_inputs[path] == locked_inputs[path], f"Unlocked input: {path}")
    training_counts = folder / "student-training.json"
    n_train_app = None
    if training_counts.exists():
        app = read(folder / "app-data.json")
        n_train_app = read(training_counts)["n_train_app"]
        require(
            n_train_app == app["crops_kept"] == student["n_train_app"],
            "The student's training crop count differs from the app dataset report",
        )
        simulator_lot = folder / "simulator-lot.json"
        if simulator_lot.exists():
            lot = read(simulator_lot)
            require(
                app.get("feedback_crops_verified") == lot["birds"],
                "The simulated corrections did not all reach verified training crops",
            )
    settings = trained["params"]["params.yaml"]

    def at_commit(path):
        return yaml.safe_load(
            subprocess.check_output(["git", "show", f"{sha}:{path}"], cwd=ROOT)
        )

    params = at_commit("modelling/params.yaml")
    # the stage's own parameter list, so a parameter added in dvc.yaml is checked too
    keys = at_commit("modelling/dvc.yaml")["stages"]["distill_student"]["params"]
    expected = {key: reduce(getitem, key.split("."), params) for key in keys}
    require(settings == expected, "Distillation settings differ from the Git commit")
    epochs = settings["train_student.distill"]["epochs"]
    if distillation_only:
        return f"distillation verified ({epochs} epochs)"

    training = read(folder / "training.json")
    candidate = folder / version
    manifest = read(candidate / "manifest.json")
    lineage = read(candidate / "lineage.json")
    if n_train_app is not None:
        require(
            lineage.get("n_train_app") == n_train_app,
            "Wrong app crop count in release lineage",
        )
    require(
        {k: training[k] for k in proof} == proof, "Training and distillation differ"
    )
    require(
        manifest["version"] == lineage["version"] == version, "Wrong release version"
    )
    require(
        lineage["git_commit"] == sha and lineage["git_dirty"] is False,
        "Wrong export code",
    )
    require(
        lineage["mlflow"]["classifier_run_id"] == proof["mlflow_run_id"],
        "Wrong export run",
    )
    require(
        training["artifacts"] == manifest["files"], "Training and manifest files differ"
    )
    require(
        {f["role"] for f in manifest["files"]} == {"classifier", "detector"},
        "Missing model",
    )
    for artifact in manifest["files"]:
        name = artifact["name"]
        require(Path(name).name == name, "Invalid artifact filename")
        path = candidate / name
        require(path.stat().st_size == artifact["size_bytes"], f"Wrong size: {name}")
        require(digest(path) == artifact["sha256"], f"Wrong SHA-256: {name}")

    stages = yaml.safe_load((folder / "comparison.lock").read_bytes())["stages"]
    require(
        stages["distill_student"] == trained, "Distillation lock changed during export"
    )
    classifier_deps = hashes(stages["export_student"], "deps")
    require(
        classifier_deps["outputs/distill"]
        == hashes(trained, "outs")["outputs/distill"],
        "Classifier export did not use the distilled model",
    )
    require(
        all(
            hashes(stages[stage], "outs") == outputs
            for stage, outputs in lineage["dvc"].items()
        ),
        "Export lineage differs from the DVC lock",
    )
    report = read(folder / "comparison.json")
    new, old = report["candidate"], report["active"]
    require(new["model_version"] == version, "Wrong candidate in comparison")
    require(
        old["model_version"] == before["version"], "Wrong active version in comparison"
    )
    for metrics, files in ((new, manifest["files"]), (old, before["files"])):
        require(
            metrics["size_bytes"] == sum(f["size_bytes"] for f in files),
            "Wrong compared size",
        )
    benchmark = read(candidate / "benchmark.json")
    require(
        all(new[k] == value for k, value in benchmark.items()),
        "Candidate benchmark differs",
    )
    expected_inputs = evaluation_inputs(stages)
    require(
        new["evaluation_inputs"] == expected_inputs, "Wrong locked evaluation inputs"
    )
    checks = comparison_checks(new, old)
    passed = all(checks.values())
    require(
        report["checks"] == checks and report["passed"] is passed,
        "Wrong comparison decision",
    )
    decision = "approved" if passed else "rejected"
    if comparison_only:
        return decision

    publication = (folder / "publication.txt").read_text().strip()
    if run["piaf_target"] == "test":
        verify_isolation(folder)
    after = read(folder / "api-after.json")
    if passed:
        require(publication in ("success", "failure"), "Missing publication outcome")
        expected = manifest if publication == "success" else before
        require(after == expected, "API manifest differs from publication outcome")
    else:
        require(publication == "skipped", "Publication was attempted after refusal")
        require(after == before, "API response changed after refusal")
    return f"{decision}, publication={publication}, active={after['version']}, epochs={epochs}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--comparison", action="store_true")
    mode.add_argument("--distillation", action="store_true")
    mode.add_argument("--isolation", action="store_true")
    args = parser.parse_args()
    print(
        verify_isolation(args.folder)
        if args.isolation
        else verify(
            args.folder,
            comparison_only=args.comparison,
            distillation_only=args.distillation,
        )
    )
