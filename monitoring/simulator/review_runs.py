"""Read Actions runs correlated to a specific test replay."""

import hashlib
import json
import math
import re
from collections import defaultdict
from datetime import UTC, datetime
from functools import lru_cache
from io import BytesIO
from os import environ
from pathlib import Path
from urllib.request import Request, urlopen
from uuid import uuid4
from zipfile import BadZipFile, ZipFile

import requests


def alertmanager_connected(prometheus):
    with urlopen(f"{prometheus.rstrip('/')}/api/v1/alertmanagers", timeout=5) as response:
        return bool(json.load(response)["data"]["activeAlertmanagers"])


def github_token(token_file):
    return (
        Path(token_file).read_text().strip()
        if token_file
        else environ.get("PIAF_REVIEW_GITHUB_TOKEN")
    )


def dispatch_training(repository, token_file=None):
    """Start one automatic training scenario on develop with the VM's existing token."""
    token = github_token(token_file)
    if not token:
        raise ValueError("Le jeton GitHub déjà utilisé sur la VM est manquant.")
    version = f"0.0.0-sim-auto-30-6-{uuid4().hex}"
    request = Request(
        f"https://api.github.com/repos/{repository}/actions/workflows/model-iteration.yml/dispatches",
        json.dumps(
            {
                "ref": "develop",
                "inputs": {"observed_version": version, "target": "test", "force": False},
            }
        ).encode(),
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
    )
    with urlopen(request, timeout=10) as response:
        if response.status != 204:
            raise ValueError("GitHub n’a pas confirmé le lancement du réentraînement.")
    return version


def github_json(repository, endpoint, token_file):
    headers = {"Accept": "application/vnd.github+json"}
    token = github_token(token_file)
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = Request(
        f"https://api.github.com/repos/{repository}/actions/{endpoint}", headers=headers
    )
    with urlopen(request, timeout=5) as response:
        return json.load(response)


def test_runs(repository, token_file=None, *, event="workflow_dispatch"):
    matches = defaultdict(list)
    page = 1
    while True:
        result = github_json(
            repository,
            f"workflows/model-iteration.yml/runs?{f'event={event}&' if event else ''}per_page=100&page={page}",
            token_file,
        )
        for run in result["workflow_runs"]:
            # Match the target and version even when a historical run used another prefix.
            key = " · ".join(run["display_title"].rsplit(" · ", 2)[-2:])
            matches[key].append(run)
        if page * 100 >= result["total_count"]:
            return matches
        if not result["workflow_runs"]:
            raise ValueError("GitHub did not return the complete run list")
        page += 1


def require_idle_training(repository, token_file=None):
    """Reject another launch while a model iteration is queued or running."""
    for runs in test_runs(repository, token_file, event=None).values():
        if any(run["status"] != "completed" for run in runs):
            raise ValueError(
                "Un workflow modèle est déjà en attente ou en cours. Aucun nouveau lancement envoyé."
            )


def evidence_url(repository, run, token_file=None):
    name = f"model-evidence-{run['id']}-{run['run_attempt']}"
    artifacts = github_json(repository, f"runs/{run['id']}/artifacts?per_page=100", token_file)
    for artifact in artifacts["artifacts"]:
        if artifact["name"] == name and not artifact["expired"]:
            return f"{run['html_url']}/artifacts/{artifact['id']}"
    return None


@lru_cache(maxsize=32)
def workflow_evidence(repository, run_id, attempt, token_file=None):
    """Read each completed attempt's existing evidence once; never change history."""
    result = github_json(repository, f"runs/{run_id}/artifacts?per_page=100", token_file)
    artifact = next(
        (
            a
            for a in result["artifacts"]
            if a["name"] == f"model-evidence-{run_id}-{attempt}" and not a["expired"]
        ),
        None,
    )
    if artifact is None:
        return None
    headers = {"Accept": "application/vnd.github+json"}
    token = github_token(token_file)
    if token:
        headers["Authorization"] = f"Bearer {token}"
    limit = 64_000_000
    # requests drops GitHub credentials when redirected to the signed storage URL.
    with requests.get(
        f"https://api.github.com/repos/{repository}/actions/artifacts/{artifact['id']}/zip",
        headers=headers,
        stream=True,
        timeout=20,
    ) as response:
        response.raise_for_status()
        content = response.raw.read(limit + 1)
    if len(content) > limit:
        raise ValueError("L’archive de preuves dépasse 64 Mo ; utiliser le lien GitHub.")
    try:
        with ZipFile(BytesIO(content)) as archive:

            def read(name, *, text=False):
                if name not in archive.namelist():
                    return None
                if archive.getinfo(name).file_size > 256_000:
                    raise ValueError(f"Rapport trop volumineux : {name}")
                value = archive.read(name).decode("utf-8")
                return value.strip() if text else json.loads(value)

            run = read("run.json")
            if run is None:  # preparation failed before a candidate was selected
                return None
            if (run["github_run_id"], run["github_run_attempt"]) != (str(run_id), str(attempt)):
                raise ValueError("Les preuves appartiennent à une autre tentative.")
            if run["piaf_target"] != "test":
                raise ValueError("Les preuves ne concernent pas la simulation de test.")
            candidate = run["candidate"]
            distillation = read("distillation.json")
            trained = False
            if distillation and "model.pt" in archive.namelist():
                if archive.getinfo("model.pt").file_size > limit:
                    raise ValueError("Checkpoint trop volumineux pour la vérification.")
                with archive.open("model.pt") as checkpoint:
                    digest = hashlib.file_digest(checkpoint, "sha256").hexdigest()
                trained = (
                    distillation["candidate_version"] == candidate
                    and distillation["observed_version"] == run["observed_version"]
                    and distillation["checkpoint_sha256"] == digest
                )
                if not trained:
                    raise ValueError("Le checkpoint ne correspond pas à la preuve d’entraînement.")
            comparison = read("comparison.json")
            stages = read("steps.json")
            if comparison:
                checks = comparison["checks"]
                if (
                    comparison["candidate"]["model_version"] != candidate
                    or not checks
                    or not all(isinstance(v, bool) for v in checks.values())
                    or comparison["passed"] is not all(checks.values())
                ):
                    raise ValueError("Rapport de comparaison incohérent.")
                for field in ("macro_f1", "count_mae", "size_bytes", "latency_ms"):
                    if not isinstance(checks[field], bool) or not all(
                        isinstance(comparison[role][field], (int, float))
                        and math.isfinite(comparison[role][field])
                        for role in ("active", "candidate")
                    ):
                        raise ValueError("Mesures de comparaison invalides.")
            publication = read("publication.txt", text=True)
            after, before = read("api-after.json"), read("api-before.json")
            if publication == "success" and (
                not after or after != read(f"{candidate}/manifest.json")
            ):
                publication = "inconsistent"
            counts = read("student-training.json") or read("model.json") or {}
            return {
                "preflight": bool(
                    run.get("check_only") is True
                    and (read("preflight/check.json") or {}).get("passed") is True
                    and stages
                    and all(
                        stages.get(key) == "success"
                        for key in ("PREPARE", "PREFLIGHT", "RECORD", "ISOLATION")
                    )
                    and after
                    and before
                    and after == before
                ),
                "observed_version": run["observed_version"],
                "candidate": candidate,
                "trained": trained,
                "n_train_app": counts.get("n_train_app") if trained else None,
                "comparison": comparison,
                "decision_confirmed": not stages or stages.get("VALIDATE") == "success",
                "publication": publication,
                "served": after.get("version") if after else None,
                "retained": bool(after and before and after == before),
                "proof": f"https://github.com/{repository}/actions/runs/{run_id}/artifacts/{artifact['id']}",
            }
    except BadZipFile as error:
        raise ValueError("Archive de preuves illisible.") from error
    except (KeyError, TypeError) as error:
        raise ValueError("Preuves incomplètes ou incompatibles.") from error


def failure_logs(repository, run_id, attempt, token_file=None):
    """Keep only error lines from the exact attempt, including continued failures."""
    headers = {"Accept": "application/vnd.github+json"}
    token = github_token(token_file)
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = Request(
        f"https://api.github.com/repos/{repository}/actions/runs/{run_id}/attempts/{attempt}/logs",
        headers=headers,
    )
    limit = 8_000_000
    with urlopen(request, timeout=10) as response:
        archive = response.read(limit + 1)
    if len(archive) > limit:
        raise ValueError("Les journaux dépassent la limite de lecture de 8 Mo.")
    errors = {}
    with ZipFile(BytesIO(archive)) as logs:
        for entry in logs.infolist():
            match = re.fullmatch(r"iterate/(\d+)_[^/]+\.txt", entry.filename)
            if not match or entry.file_size > limit:
                continue
            with logs.open(entry) as stream:
                lines = stream.read(limit + 1).decode("utf-8", errors="replace").splitlines()
            selected = []
            for line in lines:
                # Do not display the command/environment dump at the top of each step.
                if re.search(r"##\[error\]|unexpected EOF|^[^ ]+ [\w.]*(?:Error|Exception):", line):
                    line = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", line)
                    line = re.sub(r"^\S+\s+", "", line).replace("##[error]", "")
                    selected.append(line[:1500])
            if selected:
                errors[int(match[1])] = "\n".join(selected[:8])
    return errors


def workflow_failure(repository, run, token_file=None):
    """Link errors to steps even when continue-on-error marks a step successful."""
    result = github_json(
        repository, f"runs/{run['id']}/attempts/{run['run_attempt']}/jobs?per_page=100", token_file
    )
    jobs = [job for job in result["jobs"] if job["name"] == "iterate"]
    if len(jobs) != 1:
        raise ValueError("Le job d’itération est absent ou ambigu.")
    job = jobs[0]
    warning = None
    try:
        errors = failure_logs(repository, run["id"], run["run_attempt"], token_file)
    except (OSError, ValueError, BadZipFile) as error:
        errors = {}
        warning = f"Extrait du journal indisponible : {error}"
    failures = []
    for step in job["steps"]:
        number = step["number"]
        if number in errors or step["conclusion"] in {"failure", "cancelled", "timed_out"}:
            failures.append(
                {
                    "name": step["name"],
                    "url": f"{job['html_url']}#step:{number}:1",
                    "excerpt": errors.get(number),
                }
            )
    return {"steps": failures, "warning": warning}


def validate_workflow(repository, run, token_file=None, *, details=False):
    """A green job alone is insufficient: this workflow continues after failed steps."""
    if run["status"] != "completed" or run["conclusion"] != "success":
        raise ValueError("Le workflow n’a pas terminé avec succès.")
    result = github_json(
        repository,
        f"runs/{run['id']}/attempts/{run['run_attempt']}/jobs?per_page=100",
        token_file,
    )
    jobs = [job for job in result["jobs"] if job["name"] == "iterate"]
    if len(jobs) != 1:
        raise ValueError("Le job d’itération est absent ou ambigu.")
    steps = {step["name"]: step["conclusion"] for step in jobs[0]["steps"]}
    if (
        steps.get("Check the complete CPU path before GPU training") == "success"
        and steps.get("Train and compare") == "skipped"
    ):
        raise ValueError(
            "Précontrôles terminés sans GPU. Le dernier entraînement exige check_only=false dans GitHub Actions."
        )
    for name, message in (
        (
            "Train and compare",
            "L’entraînement et la comparaison n’ont pas été exécutés avec succès.",
        ),
        (
            "Record the API response after the decision",
            "La preuve et la version servie n’ont pas été validées.",
        ),
        (
            "Verify the normal API stayed unchanged",
            "La stabilité du modèle normal n’a pas été vérifiée.",
        ),
    ):
        if steps.get(name) != "success":
            raise ValueError(message)
    if steps.get("Publish, verify inference, restore on failure") not in {"success", "skipped"}:
        raise ValueError("La publication a échoué. Vérifier le retour à la version précédente.")
    proof = evidence_url(repository, run, token_file)
    if not proof:
        raise ValueError("L’artefact de preuve est absent ou expiré.")
    if details:
        return {
            "proof": proof,
            "publication": steps["Publish, verify inference, restore on failure"],
            "checked_at": datetime.now(UTC).isoformat(),
            "run": run,
            "steps": steps,
        }
    return proof
