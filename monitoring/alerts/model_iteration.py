"""Train and compare a PIAF candidate against the active release on one runner."""

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
from contextlib import closing, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, perf_counter, sleep
from urllib.request import urlopen
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
MODELLING = ROOT / "modelling"
MODEL_SIZE_BUDGET_BYTES = 20_000_000  # detector + classifier, decimal MB
LATENCY_BUDGET_MS = (
    2000  # a photo must be answered within 2 s; size and F1 guard the model itself
)
DISTILLATION_INPUTS = (
    "data/interim/inat_crops",
    "data/processed/species/split.csv",
    "outputs/teacher",
    "data/interim/app_crops",
)
DISTILLATION_METRICS = Path("metrics/train_student_distill.json")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, document):
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")


def candidate_version(active, taken=()):
    """The next free patch after the active release: 0.3.1 -> 0.3.2.

    `taken`: the versions already in the release store. A publication that was rolled back leaves
    its files there, so its version is skipped rather than overwritten.
    """
    core = lambda version: version.split("+", 1)[0].split("-", 1)[0]
    major, minor, patch = map(int, core(active).split("."))
    used = {core(version) for version in taken}
    patch += 1
    while f"{major}.{minor}.{patch}" in used:
        patch += 1
    return f"{major}.{minor}.{patch}"


def run_modelling(*args):
    subprocess.run(["uv", "run", "--no-sync", *args], cwd=MODELLING, check=True)


def distill():
    # Actions passes launcher credentials so the GPU VM trains; local runs train here.
    if os.environ.get("PIAF_LAUNCHER_CREDENTIALS"):
        subprocess.run(
            [
                ROOT / "infra" / "cloud" / "train-on-gpu.sh",
                os.environ["PIAF_INPUT_LOCK"],
            ],
            check=True,
        )
    else:
        run_modelling("dvc", "repro", "--force", "--single-item", "distill_student")


def train(version, base_url, output, *, observed_version=None, resume=None):
    if resume:
        restore_distillation(resume)
    else:
        distill()
    if observed_version is not None:
        output.mkdir(parents=True, exist_ok=True)
        write(
            output / "distillation.json",
            distillation_evidence(observed_version, version),
        )
        shutil.copyfile(MODELLING / "dvc.lock", output / "distillation.lock")
        shutil.copyfile(
            MODELLING / DISTILLATION_METRICS, output / "student-training.json"
        )
        for name in ("model.pt", "model.json"):
            shutil.copyfile(MODELLING / "outputs" / "distill" / name, output / name)
        shutil.copytree(
            MODELLING / "outputs" / "distill", output / "checkpoint", dirs_exist_ok=True
        )
        print(
            f"distillation=completed evidence={output / 'distillation.json'}",
            flush=True,
        )
    export_candidate(version, base_url, output)


def restore_distillation(source):
    """Restore a paid checkpoint, refusing changed data, code or training settings."""
    import yaml

    run = read(source / "run.json")
    if (run["observed_version"], run["piaf_target"]) != (
        os.environ["OBSERVED_VERSION"],
        os.environ["PIAF_TARGET"],
    ):
        raise ValueError("Recovery requires the original observed_version and target")
    sha = run["github_sha"]
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise ValueError("Invalid recovery commit")
    # The code that produces and consumes the checkpoint must still be identical.
    subprocess.run(
        [
            "git",
            "diff",
            "--exit-code",
            sha,
            "HEAD",
            "--",
            "modelling/src",
            "modelling/params.yaml",
            "modelling/dvc.yaml",
            "modelling/pyproject.toml",
            "modelling/uv.lock",
            "contracts/model-manifest.schema.json",
        ],
        cwd=ROOT,
        check=True,
    )
    proof = read(source / "distillation.json")
    with (source / "model.pt").open("rb") as stream:
        if (
            hashlib.file_digest(stream, "sha256").hexdigest()
            != proof["checkpoint_sha256"]
        ):
            raise ValueError("Recovery checkpoint checksum differs")
    if read(source / "model.json")["run_id"] != proof["mlflow_run_id"]:
        raise ValueError("Recovery MLflow run differs")
    if (proof["observed_version"], proof["candidate_version"]) != (
        run["observed_version"],
        run["candidate"],
    ):
        raise ValueError("Recovery evidence identifies a different iteration")
    metrics = source / "student-training.json"
    if not metrics.is_file():
        raise ValueError(
            "Recovery requires student-training.json from the original run"
        )
    initial = yaml.safe_load((source / "input.lock").read_text())["stages"]
    committed = yaml.safe_load(
        subprocess.check_output(["git", "show", "HEAD:modelling/dvc.lock"], cwd=ROOT)
    )["stages"]
    app_stages = {"download_app_photos", "label_app_photos"}
    if {k: v for k, v in initial.items() if k not in app_stages} != {
        k: v for k, v in committed.items() if k not in app_stages
    }:
        raise ValueError("Recovery input lock differs from this checkout")
    saved_lock = source / "distillation.lock"
    saved_stage = yaml.safe_load(saved_lock.read_text())["stages"]["distill_student"]
    shutil.copyfile(saved_lock, MODELLING / "dvc.lock")
    run_modelling("dvc", "pull", *DISTILLATION_INPUTS)
    destination = MODELLING / "outputs" / "distill"
    if (source / "checkpoint").is_dir():
        if destination.exists():
            shutil.rmtree(destination)
        shutil.copytree(source / "checkpoint", destination)
    else:
        run_modelling("dvc", "pull", "outputs/distill")
    (MODELLING / DISTILLATION_METRICS).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(metrics, MODELLING / DISTILLATION_METRICS)
    run_modelling("dvc", "commit", "--force", "distill_student")
    restored_stage = yaml.safe_load((MODELLING / "dvc.lock").read_text())["stages"][
        "distill_student"
    ]
    if restored_stage != saved_stage:
        raise ValueError("Restored distillation differs from the saved DVC lock")
    restored = distillation_evidence(run["observed_version"], run["candidate"])
    if restored != proof:
        raise ValueError("DVC restored a different distillation checkpoint")
    print(
        f"distillation=reused source_run={run['github_run_id']} gpu_started=false",
        flush=True,
    )


def check_cpu_path(version, api, output, active, image):
    """Exercise conversion and release building with the existing student, without training."""
    require_compatible_baseline(active)
    verify(
        os.environ.get("PIAF_VERIFY_API") or api,
        read(active / "manifest.json")["version"],
        image,
    )
    if os.environ.get("PIAF_TARGET") == "cloud":
        from urllib.parse import urlsplit

        from google.cloud import storage

        location = urlsplit(os.environ["PIAF_RELEASE_BUCKET"])
        if (
            location.scheme != "gs"
            or not location.netloc
            or location.query
            or location.fragment
        ):
            raise ValueError("Use a gs:// bucket URL")
        bucket = storage.Client().bucket(location.netloc)
        needed = {
            "storage.objects.get",
            "storage.objects.list",
            "storage.objects.create",
            "storage.objects.delete",
        }
        if set(bucket.test_iam_permissions(sorted(needed))) != needed:
            raise ValueError(
                "The publisher cannot read, create and replace release objects"
            )
        pointer = bucket.blob(f"{location.path.strip('/')}/current.json".lstrip("/"))
        if (
            json.loads(pointer.download_as_bytes())["version"]
            != read(active / "manifest.json")["version"]
        ):
            raise ValueError("The bucket and API active versions differ")
    # Use the same dotenv configuration as the stage scripts; reject local tracking fallback.
    from dotenv import load_dotenv

    load_dotenv(MODELLING / ".env")
    tracking = os.environ.get("MLFLOW_TRACKING_URI", "")
    if not tracking.startswith(("http://", "https://")):
        raise ValueError("Set the remote MLFLOW_TRACKING_URI before GPU training")
    with urlopen(f"{tracking.rstrip('/')}/health", timeout=30) as response:
        if response.read().strip() != b"OK":
            raise ValueError("MLflow health check failed")
    # Force conversion: a cached export cannot prove that today's runner can export the next model.
    export_candidate(version, api, output, force=True)
    compare(output / version, active, image, output / "comparison.json")
    write(
        output / "check.json",
        {"passed": True, "gpu_started": False, "published": False},
    )
    print(
        "preflight=passed cpu_export=true gpu_started=false published=false", flush=True
    )


def export_candidate(version, base_url, output, *, force=False):
    # Freeze the inputs already prepared by DVC, including the teacher and detector.
    for stage in ("eval_classifier", "export_student", "export_detector"):
        run_modelling(
            "dvc", "repro", *(["--force"] if force else []), "--single-item", stage
        )
    run_modelling(
        "python",
        "src/scripts/build_release.py",
        "--version",
        version,
        "--base-url",
        base_url,
        "--output",
        str(output.resolve()),
    )
    benchmark(output / version)
    print(f"candidate={output / version}", flush=True)


def distillation_evidence(observed_version, candidate_version):
    checkpoint = MODELLING / "outputs" / "distill" / "model.pt"
    model = read(checkpoint.with_name("model.json"))
    with checkpoint.open("rb") as stream:
        checkpoint_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "observed_version": observed_version,
        "candidate_version": candidate_version,
        "mlflow_run_id": model["run_id"],
        "checkpoint_sha256": checkpoint_hash,
    }


def record_training(output, observed_version, candidate_version):
    receipt = distillation_evidence(observed_version, candidate_version)
    manifest = read(output / candidate_version / "manifest.json")
    receipt["artifacts"] = manifest["files"]
    write(output / "training.json", receipt)
    print(
        f"iteration=trained mlflow_run_id={receipt['mlflow_run_id']} evidence={output / 'training.json'}",
        flush=True,
    )


def benchmark(folder):
    import yaml

    params = yaml.safe_load((MODELLING / "params.yaml").read_text(encoding="utf-8"))
    variants = params["build_release"]["variants"]
    manifest = read(folder / "manifest.json")
    exports = {
        "classifier": ("export", "student"),
        "detector": ("export_detector", "detector"),
    }
    for artifact in manifest["files"]:
        role = artifact["role"]
        directory, prefix = exports[role]
        export = MODELLING / "outputs" / directory / f"{prefix}_{variants[role]}.tflite"
        if (folder / artifact["name"]).read_bytes() != export.read_bytes():
            raise ValueError(f"Evaluation exports do not match the release's {role}")
    metrics = MODELLING / "metrics"
    write(
        folder / "benchmark.json",
        {
            "model_version": manifest["version"],
            "evaluation_inputs": evaluation_inputs(),
            "macro_f1": read(metrics / "export_student.json")[variants["classifier"]][
                "test"
            ]["macro_f1"],
            "count_mae": read(metrics / "export_detector.json")[variants["detector"]][
                "test"
            ]["count_mae"],
        },
    )


def species_test_digest():
    # Only the frozen test rows and their crops: new training photos keep the evaluation comparable.
    crops_dir = MODELLING / "data" / "interim" / "inat_crops"
    with (MODELLING / "data" / "processed" / "species" / "split.csv").open() as stream:
        tests = sorted(
            (row["file"], row["label"])
            for row in csv.DictReader(stream)
            if row["split"] == "test"
        )
    with (crops_dir / "metadata.csv").open() as stream:
        crops = {row["file"]: row["crop"] for row in csv.DictReader(stream)}
    digest = hashlib.sha256()
    for file, label in tests:
        crop = crops.get(file) or ""
        digest.update(f"{file},{label},{crop}\n".encode())
        if crop:
            digest.update((crops_dir / crop).read_bytes())
    return digest.hexdigest()


def evaluation_inputs(stages=None):
    if stages is None:
        import yaml

        lock = (MODELLING / "dvc.lock").read_text(encoding="utf-8")
        stages = yaml.safe_load(lock)["stages"]
    tests = {
        "data/processed/detection/images/test",
        "data/processed/detection/labels/test",
    }
    datasets = {
        dep["path"]: dep["md5"]
        for dep in stages["export_detector"]["deps"]
        if dep["path"] in tests
    }
    if len(datasets) != 2:
        raise ValueError(
            "The DVC lock must identify the detection test images and labels"
        )
    return {**datasets, "species_test": species_test_digest()}


# What distill_student learns from: retraining on the same files cannot bring anything new.
TRAINING_DATA = {
    "prepare_species_data": "data/processed/species/split.csv",
    "crop_species": "data/interim/inat_crops",
    "label_app_photos": "data/interim/app_crops",  # consented app photos, teacher-labelled
}


def locked_outputs():
    import yaml

    stages = yaml.safe_load((MODELLING / "dvc.lock").read_text(encoding="utf-8"))[
        "stages"
    ]
    return {
        stage: {o["path"]: o["md5"] for o in stages[stage]["outs"]}
        for stage in TRAINING_DATA
    }


def has_new_training_data(release):
    lineage = release / "lineage.json"
    if not lineage.exists():
        return True  # unknown origin: train rather than skip
    previous = read(lineage)
    trained_on = previous["dvc"]
    locked = locked_outputs()
    if any(
        trained_on.get(stage, {}).get(path) != locked[stage][path]
        for stage, path in TRAINING_DATA.items()
    ):
        return True
    app_crops = read(MODELLING / "metrics" / "label_app_photos.json")["crops_kept"]
    return (previous.get("n_train_app") or 0) != app_crops


def require_compatible_baseline(folder):
    benchmark = read(folder / "benchmark.json")
    if benchmark["evaluation_inputs"] != evaluation_inputs():
        raise ValueError(
            "The active release uses different evaluation inputs. "
            "Install a baseline built and evaluated with this checkout's DVC inputs."
        )


def predict(folder, manifest, image_path, repeats):
    import numpy as np
    from ai_edge_litert.interpreter import Interpreter
    from PIL import Image

    image = Image.open(image_path).convert("RGB")
    runtimes = []
    for artifact in manifest["files"]:
        model = Interpreter(model_path=str(folder / artifact["name"]), num_threads=1)
        model.allocate_tensors()
        input_tensor = model.get_input_details()[0]
        shape = tuple(input_tensor["shape"])
        if len(shape) != 4 or shape[0] != 1 or input_tensor["dtype"] != np.float32:
            raise ValueError("Expected the project's RGB float32 model input")
        if shape[1] == 3:
            height, width = shape[2:]
        elif shape[3] == 3:
            height, width = shape[1:3]
        else:
            raise ValueError("Expected three RGB channels")
        pixels = np.asarray(image.resize((width, height)), dtype=np.float32)[None] / 255
        if shape[1] == 3:
            pixels = pixels.transpose(0, 3, 1, 2)
        model.set_tensor(input_tensor["index"], pixels)
        model.invoke()
        runtimes.append(model)
    elapsed = []
    for _ in range(repeats):
        start = perf_counter()
        for model in runtimes:
            model.invoke()
        elapsed.append(1000 * (perf_counter() - start))
    for model in runtimes:
        for tensor in model.get_output_details():
            if not np.isfinite(model.get_tensor(tensor["index"])).all():
                raise ValueError("Model produced non-finite predictions")
    return float(np.median(elapsed))


def compare(candidate, active, image, report):
    versions = {}
    for name, folder in (("candidate", candidate), ("active", active)):
        manifest = read(folder / "manifest.json")
        benchmark = read(folder / "benchmark.json")
        if benchmark["model_version"] != manifest["version"]:
            raise ValueError(f"{name}: benchmark version differs from the manifest")
        metrics = {
            **benchmark,
            "size_bytes": sum(
                (folder / file["name"]).stat().st_size for file in manifest["files"]
            ),
            # worst of three runs, so a passing candidate is not one lucky measurement
            "latency_ms": max(predict(folder, manifest, image, 10) for _ in range(3)),
        }
        versions[name] = metrics
    checks = comparison_checks(versions["candidate"], versions["active"])
    passed = all(checks.values())
    write(
        report,
        {
            **versions,
            "checks": checks,
            "passed": passed,
            "limits": {
                "size_bytes": MODEL_SIZE_BUDGET_BYTES,
                "latency_ms": LATENCY_BUDGET_MS,
            },
        },
    )
    print(f"report={report} passed={str(passed).lower()}", flush=True)
    return passed


def comparison_checks(new, old):
    import math

    for metrics in (new, old):
        for field in ("macro_f1", "count_mae", "latency_ms", "size_bytes"):
            if not math.isfinite(metrics[field]):
                raise ValueError(f"Non-finite metric: {field}")
    return {
        "same_evaluation_inputs": new["evaluation_inputs"] == old["evaluation_inputs"],
        "macro_f1": new["macro_f1"] >= old["macro_f1"],
        "count_mae": new["count_mae"] <= old["count_mae"],
        "size_bytes": new["size_bytes"] <= MODEL_SIZE_BUDGET_BYTES,
        "latency_ms": new["latency_ms"] < LATENCY_BUDGET_MS,
    }


def latest(api):
    with urlopen(f"{api}/models/latest?app_version=0.3.0", timeout=30) as response:
        return json.load(response)


def verify(api, version, image):
    import hashlib

    api = api.rstrip("/")
    manifest = latest(api)
    if manifest["version"] != version:
        raise ValueError(f"Expected {version}, API returned {manifest['version']}")
    with TemporaryDirectory() as temporary:
        folder = Path(temporary)
        for artifact in manifest["files"]:
            name = artifact["name"]
            if Path(name).name != name:
                raise ValueError("Invalid artifact name")
            with urlopen(f"{api}/releases/{version}/{name}", timeout=30) as response:
                data = response.read()
            if (
                len(data) != artifact["size_bytes"]
                or hashlib.sha256(data).hexdigest() != artifact["sha256"]
            ):
                raise ValueError(f"Download failed verification: {name}")
            (folder / name).write_bytes(data)
        print(
            f"model_version={version} inference_ms={predict(folder, manifest, image, 1):.2f}"
        )


def preflight(active, api, container, image, verify_api):
    """Check the test deployment before spending anything on GPU training."""
    if not api.rstrip("/").endswith("/simulation") or not verify_api.rstrip(
        "/"
    ).endswith("/simulation"):
        raise ValueError("Preflight requires the simulation API paths")
    help_text = subprocess.check_output(
        [
            "docker",
            "exec",
            container,
            "/app/pigeon-api/.venv/bin/python",
            "-m",
            "pigeon_api.release_admin",
            "--help",
        ],
        text=True,
    )
    if any(option not in help_text for option in ("--expected-active", "--restore")):
        raise ValueError("The deployed API is outdated: update it before GPU training")
    manifest = read(active / "manifest.json")
    if latest(verify_api) != manifest:
        raise ValueError("The API release differs from the local baseline")
    require_compatible_baseline(active)
    subprocess.run(
        [
            "docker",
            "exec",
            container,
            "/app/pigeon-api/.venv/bin/python",
            "-c",
            "from tempfile import TemporaryDirectory\nwith TemporaryDirectory(dir='/app/data/simulation/releases'): pass",
        ],
        check=True,
    )
    verify(verify_api, manifest["version"], image)
    print("preflight=passed gpu_started=false", flush=True)


@contextmanager
def claim(database, version, *, require_review):
    # Use a separate SQLite file so feedback reviews stay writable during training.
    with closing(sqlite3.connect(str(database) + ".guard.db", timeout=0)) as lock:
        try:
            lock.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError as error:
            if error.sqlite_errorcode != sqlite3.SQLITE_BUSY:
                raise
            raise ValueError(
                "Another model iteration is running; retry later"
            ) from None
        with closing(sqlite3.connect(database)) as connection, connection:
            if require_review:
                row = connection.execute(
                    "SELECT status FROM reviews WHERE model_version = ?", (version,)
                ).fetchone()
                if row != ("pending",):
                    raise ValueError(f"{version}: expected a pending feedback review")
            connection.execute(
                "CREATE TABLE IF NOT EXISTS iterations (version TEXT PRIMARY KEY)"
            )
            completed = (
                connection.execute(
                    "SELECT 1 FROM iterations WHERE version = ?", (version,)
                ).fetchone()
                is not None
            )
        yield not completed
        if not completed:
            with closing(sqlite3.connect(database)) as connection, connection:
                connection.execute("INSERT INTO iterations VALUES (?)", (version,))


def publish(candidate, report, api, container, image, verify_api=None, bucket=None):
    document = read(report)
    new = read(candidate / "manifest.json")["version"]
    old = document["active"]["model_version"]
    if document["passed"] is not True or document["candidate"]["model_version"] != new:
        raise ValueError("Publication requires a passing report for this candidate")
    if bucket:
        publish_through_bucket(bucket, candidate, old, new, verify_api or api, image)
        return
    if not container:
        raise ValueError("Set the API container when publishing directly")
    staging = f"/app/data/.p4-{uuid4().hex}"
    root = (
        "/app/data/simulation/releases"
        if api.rstrip("/").endswith("/simulation")
        else "/app/data/releases"
    )

    def admin(*args):
        subprocess.run(
            [
                "docker",
                "exec",
                container,
                "/app/pigeon-api/.venv/bin/python",
                "-m",
                "pigeon_api.release_admin",
                "--root",
                root,
                *args,
            ],
            check=True,
        )

    try:
        subprocess.run(
            ["docker", "cp", str(candidate.resolve()), f"{container}:{staging}"],
            check=True,
        )
        admin(
            "--source",
            staging,
            "--version",
            new,
            "--base-url",
            api,
            "--expected-active",
            old,
        )
        try:
            verify(verify_api or api, new, image)
        except Exception as error:
            try:
                admin("--restore", "--version", old, "--expected-active", new)
                print(f"restored={old}", flush=True)
            except (OSError, subprocess.CalledProcessError) as rollback_error:
                error.add_note(f"Could not restore {old}: {rollback_error!r}")
            raise
    finally:
        subprocess.run(
            ["docker", "exec", "--user", "0", container, "rm", "-rf", "--", staging],
            check=False,
        )


def publish_through_bucket(bucket_url, candidate, old, new, api, image):
    from urllib.parse import urlsplit

    from google.api_core.exceptions import GoogleAPIError, PreconditionFailed
    from google.cloud import storage

    location = urlsplit(bucket_url)
    if (
        location.scheme != "gs"
        or not location.netloc
        or location.query
        or location.fragment
    ):
        raise ValueError("Use a gs:// bucket URL")
    bucket = storage.Client().bucket(location.netloc)

    def blob(name):
        return bucket.blob(f"{location.path.strip('/')}/{name}".lstrip("/"))

    pointer = blob("current.json")
    pointer.reload()
    generation = int(pointer.generation)
    original = pointer.download_as_bytes(if_generation_match=generation)
    if json.loads(original)["version"] != old or latest(api)["version"] != old:
        raise ValueError("The active release changed since validation")
    for file in candidate.iterdir():
        artifact = blob(f"releases/{new}/{file.name}")
        try:
            artifact.upload_from_filename(str(file), if_generation_match=0)
        except PreconditionFailed:
            if artifact.download_as_bytes() != file.read_bytes():
                raise ValueError(f"Existing artifact differs: {file.name}") from None
    pointer.upload_from_string(
        json.dumps({"version": new}),
        content_type="application/json",
        if_generation_match=generation,
    )
    new_generation = int(pointer.generation)
    try:
        wait_for_release(api, new)
        verify(api, new, image)
    except Exception as error:
        try:
            pointer.upload_from_string(
                original,
                content_type="application/json",
                if_generation_match=new_generation,
            )
            wait_for_release(api, old)
            print(f"restored={old}", flush=True)
        except (OSError, ValueError, KeyError, GoogleAPIError) as rollback_error:
            error.add_note(
                f"Could not confirm restoration of {old}: {rollback_error!r}"
            )
        raise


def wait_for_release(api, version):
    from urllib.error import URLError

    deadline = monotonic() + 180
    while monotonic() < deadline:
        try:
            if latest(api)["version"] == version:
                return
        except (URLError, TimeoutError):
            pass
        sleep(5)
    raise TimeoutError(f"The API did not serve {version} within 180 seconds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("version")
    training.add_argument("base_url")
    training.add_argument("output", type=Path)
    recovery = commands.add_parser("restore")
    recovery.add_argument("source", type=Path)
    checks = commands.add_parser("check")
    checks.add_argument("version")
    checks.add_argument("api")
    for name in ("output", "active", "image"):
        checks.add_argument(name, type=Path)
    baseline = commands.add_parser("benchmark")
    baseline.add_argument("release", type=Path)
    validation = commands.add_parser("compare")
    for name in ("candidate", "active", "image", "report"):
        validation.add_argument(name, type=Path)
    fresh = commands.add_parser("has-new-data")
    fresh.add_argument("release", type=Path)
    smoke = commands.add_parser("verify")
    smoke.add_argument("api")
    smoke.add_argument("version")
    smoke.add_argument("image", type=Path)
    readiness = commands.add_parser("preflight")
    readiness.add_argument("active", type=Path)
    readiness.add_argument("api")
    readiness.add_argument("container")
    readiness.add_argument("image", type=Path)
    readiness.add_argument("verify_api")
    iteration = commands.add_parser("run")
    iteration.add_argument("observed_version")
    iteration.add_argument("candidate_version")
    iteration.add_argument("api")
    for name in ("database", "output", "active", "image"):
        iteration.add_argument(name, type=Path)
    iteration.add_argument(
        "--cloud", action="store_true", help="Accept a validated alert dispatch"
    )
    iteration.add_argument("--prometheus-url", default="http://127.0.0.1:19090")
    publication = commands.add_parser("publish")
    publication.add_argument("candidate", type=Path)
    publication.add_argument("report", type=Path)
    publication.add_argument("api")
    publication.add_argument("container")
    publication.add_argument("image", type=Path)
    publication.add_argument("--verify-api")
    publication.add_argument("--bucket")
    args = parser.parse_args()
    if args.command == "train":
        train(args.version, args.base_url, args.output)
    elif args.command == "restore":
        restore_distillation(args.source)
    elif args.command == "check":
        check_cpu_path(args.version, args.api, args.output, args.active, args.image)
    elif args.command == "benchmark":
        benchmark(args.release)
    elif args.command == "compare":
        raise SystemExit(
            0 if compare(args.candidate, args.active, args.image, args.report) else 1
        )
    elif args.command == "has-new-data":
        print(f"new_data={str(has_new_training_data(args.release)).lower()}")
    elif args.command == "verify":
        verify(args.api, args.version, args.image)
    elif args.command == "preflight":
        preflight(args.active, args.api, args.container, args.image, args.verify_api)
    elif args.command == "run":
        if not args.cloud:
            from review_request import check_review

            if (
                check_review(args.prometheus_url, args.database, args.observed_version)
                == "none"
            ):
                print(
                    f"iteration=not_triggered observed_version={args.observed_version}"
                )
                parser.exit()
        with claim(
            args.database, args.observed_version, require_review=not args.cloud
        ) as acquired:
            resume = os.environ.get("PIAF_RESUME")
            if acquired or resume:
                require_compatible_baseline(args.active)
                print(
                    f"iteration=started observed_version={args.observed_version} "
                    f"candidate_version={args.candidate_version}",
                    flush=True,
                )
                train(
                    args.candidate_version,
                    args.api,
                    args.output,
                    observed_version=args.observed_version,
                    resume=Path(resume) if resume else None,
                )
                record_training(
                    args.output, args.observed_version, args.candidate_version
                )
                candidate = args.output / args.candidate_version
                passed = compare(
                    candidate,
                    args.active,
                    args.image,
                    args.output / "comparison.json",
                )
        if acquired or resume:
            raise SystemExit(0 if passed else 1)
        print(f"iteration=already_exists observed_version={args.observed_version}")
        if args.cloud:
            raise SystemExit(3)
    else:
        publish(
            args.candidate,
            args.report,
            args.api,
            args.container,
            args.image,
            verify_api=args.verify_api,
            bucket=args.bucket,
        )
