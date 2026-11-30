"""Atomic, persistent event ingestion and out-of-order feedback reconciliation."""

import json
import sqlite3
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from fastapi import HTTPException


class Store:
    def __init__(self, path):
        self.path = Path(path)

    @contextmanager
    def connect(self):
        connection = sqlite3.connect(self.path, timeout=10)
        connection.row_factory = sqlite3.Row
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def initialize(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS events (
                    event_id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    install_id TEXT NOT NULL,
                    prediction_id TEXT NOT NULL,
                    occurred_at TEXT NOT NULL,
                    received_at TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    reconciliation TEXT NOT NULL
                );
                CREATE UNIQUE INDEX IF NOT EXISTS one_inference
                    ON events(install_id, prediction_id) WHERE kind = 'telemetry';
                CREATE INDEX IF NOT EXISTS event_model_date ON events(model_version, occurred_at);
                CREATE INDEX IF NOT EXISTS event_prediction ON events(install_id, prediction_id);
            """)

    def check(self):
        with self.connect() as db:
            db.execute("SELECT 1 FROM events LIMIT 1")

    def ingest(self, kind, events):
        results = []
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            for event in events:
                payload = json.dumps(event, sort_keys=True, separators=(",", ":"), allow_nan=False)
                existing = db.execute(
                    "SELECT kind, payload FROM events WHERE event_id = ?", (event["event_id"],)
                ).fetchone()
                if existing:
                    if existing["kind"] != kind or existing["payload"] != payload:
                        raise HTTPException(409, "Event ID already used with another payload")
                    results.append({"event_id": event["event_id"], "status": "duplicate"})
                    continue
                try:
                    db.execute(
                        "INSERT INTO events VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            event["event_id"],
                            kind,
                            event["install_id"],
                            event["prediction_id"],
                            event["occurred_at"],
                            datetime.now(UTC).isoformat(),
                            event["model_version"],
                            payload,
                            "pending_telemetry" if kind == "feedback" else "not_applicable",
                        ),
                    )
                except sqlite3.IntegrityError:
                    raise HTTPException(
                        409, "Inference already stored under another event ID"
                    ) from None
                self.reconcile(db, event["install_id"], event["prediction_id"])
                results.append({"event_id": event["event_id"], "status": "accepted"})
        return {"results": results}

    @staticmethod
    def reconcile(db, install_id, prediction_id):
        rows = db.execute(
            "SELECT * FROM events WHERE install_id = ? AND prediction_id = ?",
            (install_id, prediction_id),
        ).fetchall()
        telemetry = next((json.loads(r["payload"]) for r in rows if r["kind"] == "telemetry"), None)
        if telemetry is None:
            return
        objects = {p["object_id"]: p for p in telemetry["predictions"]}
        for row in rows:
            if row["kind"] != "feedback":
                continue
            feedback = json.loads(row["payload"])
            prediction = objects.get(feedback["object_id"])
            matches = (
                prediction is not None
                and feedback["image_id"] == telemetry["image_id"]
                and feedback["model_version"] == telemetry["model_version"]
                and feedback["predicted_class"] == prediction["predicted_class"]
                and feedback["predicted_abstained"] == prediction["abstained"]
            )
            db.execute(
                "UPDATE events SET reconciliation = ? WHERE event_id = ?",
                ("matched" if matches else "conflict", row["event_id"]),
            )
