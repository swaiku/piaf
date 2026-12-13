"""Route authenticated Alertmanager firing notifications to GitHub Actions."""

import hmac
import json
import os
import re
import sqlite3
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen


def dispatch(database, version, repository, target, ref, token):
    if version.startswith(("0.0.0-review-", "0.0.0-sim")):
        target = "test"
    with closing(sqlite3.connect(database, timeout=30)) as connection, connection:
        connection.execute("BEGIN IMMEDIATE")
        connection.execute(
            "CREATE TABLE IF NOT EXISTS dispatches (target TEXT, version TEXT, "
            "PRIMARY KEY (target, version))"
        )
        inserted = connection.execute(
            "INSERT INTO dispatches VALUES (?, ?) ON CONFLICT DO NOTHING",
            (target, version),
        ).rowcount
        if not inserted:
            return
        request = Request(
            f"https://api.github.com/repos/{repository}/actions/workflows/model-iteration.yml/dispatches",
            json.dumps(
                {"ref": ref, "inputs": {"observed_version": version, "target": target}}
            ).encode(),
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
            },
        )
        with urlopen(request, timeout=10) as response:
            if response.status not in (200, 204):
                raise ValueError("Unexpected GitHub dispatch response")


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path != "/alerts":
            self.send_error(404)
            return
        received = self.headers.get("Authorization", "").encode()
        expected = f"Bearer {self.server.alert_token}".encode()
        if not hmac.compare_digest(received, expected):
            self.send_error(401)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 262144:
                raise ValueError("Invalid request size")
            document = json.loads(self.rfile.read(length))
            versions = {
                alert["labels"]["model_version"]
                for alert in document["alerts"]
                if alert["status"] == "firing"
                and alert["labels"].get("alertname") == "PiafModelFeedbackReview"
                and alert["labels"].get("job") == "piaf-feedback"
            }
            if any(
                not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.+-]{0,127}", v)
                for v in versions
            ):
                raise ValueError("Invalid model version")
        except (KeyError, TypeError, ValueError):
            self.send_error(400)
            return
        if versions and not self.server.github["token"]:
            self.log_error(
                "GitHub dispatch credential missing for %s", ", ".join(sorted(versions))
            )
            self.send_error(503, "GitHub dispatch credential missing")
            return
        try:
            for version in sorted(versions):
                dispatch(self.server.database, version, **self.server.github)
        except (URLError, TimeoutError, sqlite3.Error, ValueError):
            self.send_error(503, "Dispatch failed; retry")
            return
        self.send_response(204)
        self.end_headers()


if __name__ == "__main__":
    server = ThreadingHTTPServer(("0.0.0.0", 8080), Handler)
    server.alert_token = Path("/run/secrets/alert_token").read_text().strip()
    server.github = {
        "repository": os.environ["PIAF_GITHUB_REPOSITORY"],
        "target": os.environ["PIAF_DISPATCH_TARGET"],
        "ref": os.environ.get("PIAF_DISPATCH_REF", "develop"),
        "token": Path("/run/secrets/github_token").read_text().strip(),
    }
    if (
        not server.alert_token
        or (not server.github["token"] and server.github["target"] != "test")
        or not re.fullmatch(
            r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", server.github["repository"]
        )
        or server.github["target"] not in {"test", "cloud"}
    ):
        raise ValueError("Invalid webhook credentials or routing")
    server.database = "/data/dispatches.db"
    server.serve_forever()
