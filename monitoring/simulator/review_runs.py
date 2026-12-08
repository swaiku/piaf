"""Read Actions runs correlated to a specific test replay."""

import json
from collections import defaultdict
from os import environ
from pathlib import Path
from urllib.request import Request, urlopen


def alertmanager_connected(prometheus):
    with urlopen(f"{prometheus.rstrip('/')}/api/v1/alertmanagers", timeout=5) as response:
        return bool(json.load(response)["data"]["activeAlertmanagers"])


def github_json(repository, endpoint, token_file):
    headers = {"Accept": "application/vnd.github+json"}
    token = Path(token_file).read_text().strip() if token_file else environ.get("PIAF_REVIEW_GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = Request(f"https://api.github.com/repos/{repository}/actions/{endpoint}", headers=headers)
    with urlopen(request, timeout=5) as response:
        return json.load(response)


def test_runs(repository, token_file=None):
    matches = defaultdict(list)
    page = 1
    while True:
        result = github_json(
            repository, f"workflows/model-iteration.yml/runs?event=workflow_dispatch&per_page=100&page={page}",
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
