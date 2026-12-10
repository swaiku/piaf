"""Apply an explicit human decision to a pending review in the test stack."""

import argparse
from contextlib import closing
from pathlib import Path
import sqlite3
import subprocess


def decide(database, model_version, decision, candidate):
    if (decision == "approve") != (candidate is not None):
        raise ValueError("Specify --candidate only when approving")
    monitoring = Path(__file__).resolve().parents[1]
    with closing(sqlite3.connect(database)) as connection, connection:
        connection.execute("BEGIN IMMEDIATE")
        row = connection.execute(
            "SELECT status FROM reviews WHERE model_version = ?", (model_version,)
        ).fetchone()
        if row != ("pending",):
            raise ValueError(f"{model_version}: expected a pending review")
        if decision == "approve":
            subprocess.run(
                [
                    "docker", "compose", "-p", "piaf-review",
                    "-f", str(monitoring / "docker-compose.local.yml"),
                    "-f", str(monitoring / "docker-compose.review.yml"),
                    "exec", "-T", "api", "/app/pigeon-api/.venv/bin/python",
                    "-m", "pigeon_api.test_release", "--publish-and-verify",
                    "--output", "/app/data/releases", "--version", candidate,
                ],
                check=True,
            )
        status = "approved" if decision == "approve" else "rejected"
        connection.execute(
            "UPDATE reviews SET status = ? WHERE model_version = ?", (status, model_version)
        )
    result = f"published_and_verified={candidate}" if candidate else "active=unchanged"
    print(f"review={status} model_version={model_version} {result}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("decision", choices=("approve", "reject"))
    parser.add_argument("model_version")
    parser.add_argument("--candidate")
    parser.add_argument("--database", type=Path, required=True)
    args = parser.parse_args()
    if not args.database.is_file():
        parser.error("Review database does not exist")
    decide(args.database, args.model_version, args.decision, args.candidate)
