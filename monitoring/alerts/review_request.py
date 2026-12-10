"""Record one pending review per model version with a firing Prometheus alert."""

import argparse
from contextlib import closing
import json
import sqlite3
from urllib.request import urlopen

from retraining_signal import evaluate


def alert_is_firing(url, version):
    with urlopen(f"{url.rstrip('/')}/api/v1/alerts", timeout=10) as response:
        alerts = json.load(response)["data"]["alerts"]
    return any(
        alert["state"] == "firing"
        and alert["labels"].get("alertname") == "PiafModelFeedbackReview"
        and alert["labels"].get("job") == "piaf-feedback"
        and alert["labels"].get("model_version") == version
        for alert in alerts
    )


def record_review(database, signal):
    with closing(sqlite3.connect(database)) as connection, connection:
        connection.execute(
            """CREATE TABLE IF NOT EXISTS reviews (
                model_version TEXT PRIMARY KEY,
                evidence TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending',
                opened_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )"""
        )
        inserted = connection.execute(
            "INSERT INTO reviews (model_version, evidence) VALUES (?, ?) "
            "ON CONFLICT (model_version) DO NOTHING",
            (signal["model_version"], json.dumps(signal)),
        ).rowcount
    return "created" if inserted else "already_exists"


def check_review(url, database, version):
    signal = evaluate(url, version, None)
    if signal["request_review"] and alert_is_firing(url, version):
        return record_review(database, signal)
    return "none"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_version")
    parser.add_argument("--prometheus-url", default="http://127.0.0.1:9090")
    parser.add_argument("--database", required=True)
    args = parser.parse_args()
    print(check_review(args.prometheus_url, args.database, args.model_version))
