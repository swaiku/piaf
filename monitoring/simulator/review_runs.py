"""Read Actions runs correlated to a specific test replay."""

import json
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


def test_runs(repository, token_file=None):
    matches = defaultdict(list)
    page = 1
    while True:
        result = github_json(
            repository,
            f"workflows/model-iteration.yml/runs?event=workflow_dispatch&per_page=100&page={page}",
            token_file,
        )
        for run in result["workflow_runs"]:
            matches[run["display_title"]].append(run)
        if page * 100 >= result["total_count"]:
            return matches
        if not result["workflow_runs"]:
            raise ValueError("GitHub did not return the complete run list")
        page += 1


def evidence_url(repository, run, token_file=None):
    name = f"model-evidence-{run['id']}-{run['run_attempt']}"
    artifacts = github_json(repository, f"runs/{run['id']}/artifacts?per_page=100", token_file)
    for artifact in artifacts["artifacts"]:
        if artifact["name"] == name and not artifact["expired"]:
            return f"{run['html_url']}/artifacts/{artifact['id']}"
    return None


@lru_cache(maxsize=32)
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
                if re.search(r"##\[error\]|unexpected EOF|^[^ ]+ (?:\w*Error|\w*Exception):", line):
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
        warning = (
            "Extrait indisponible : les journaux GitHub sont inaccessibles, expirés ou trop volumineux. "
            "Pour un dépôt privé, le jeton de la VM doit avoir le droit Actions: read. "
            f"Détail : {error}"
        )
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
    return {"steps": failures, "warning": warning, "job_url": job["html_url"]}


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
