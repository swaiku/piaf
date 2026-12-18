"""Check on-disk persistence, legacy migration and preservation of verification receipts."""

import json
import sqlite3
import unittest
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from history import History, HistorySettings
from run_history import (
    activities,
    initialize,
    replays,
    save_activity,
    save_replay,
    save_verification,
)


class RunHistoryTests(unittest.TestCase):
    def test_migrates_existing_feedback_without_deleting_old_runs(self):
        with TemporaryDirectory() as directory:
            database = Path(directory) / "history.db"
            with closing(sqlite3.connect(database)) as db, db:
                db.execute(
                    "CREATE TABLE replays (id INTEGER PRIMARY KEY, finished_at TEXT, passed INTEGER, output TEXT)"
                )
                db.execute("INSERT INTO replays VALUES (1, '2026-12-01', 1, 'old receipt')")
            initialize(database)
            initialize(database)
            backups = list(Path(directory).glob("*.bak"))
            self.assertEqual(len(backups), 1)
            with closing(sqlite3.connect(backups[0])) as backup:
                self.assertEqual(
                    backup.execute("SELECT * FROM replays").fetchall(),
                    [(1, "2026-12-01", 1, "old receipt")],
                )
                self.assertEqual(len(backup.execute("PRAGMA table_info(replays)").fetchall()), 4)
            for index in range(4):
                save_replay(database, True, f"new {index}")
            self.assertEqual(len(replays(database)), 5)
            self.assertEqual(replays(database)[-1]["output"], "old receipt")

    def test_foreign_databases_are_rejected_without_changing_the_file(self):
        with TemporaryDirectory() as directory:
            for table in ("events", "experiments", "training_samples"):
                database = Path(directory) / f"{table}.db"
                with closing(sqlite3.connect(database)) as db, db:
                    db.execute(f"CREATE TABLE {table} (id INTEGER PRIMARY KEY, data TEXT)")
                    db.execute(f"INSERT INTO {table} VALUES (1, 'keep')")
                original = database.read_bytes()
                with self.assertRaisesRegex(ValueError, "pas un historique"):
                    initialize(database)
                with self.assertRaises(ValueError):
                    save_replay(database, True, "must not write")
                self.assertEqual(database.read_bytes(), original)

    def test_backup_failure_prevents_migration(self):
        with TemporaryDirectory() as directory:
            database = Path(directory) / "history.db"
            with closing(sqlite3.connect(database)) as db, db:
                db.execute(
                    "CREATE TABLE replays (id INTEGER PRIMARY KEY, finished_at TEXT, passed INTEGER, output TEXT)"
                )
            original = database.read_bytes()
            connect = sqlite3.connect

            def reject_backup(path, *args, **kwargs):
                if str(path).endswith(".bak"):
                    raise OSError("No backup space")
                return connect(path, *args, **kwargs)

            with (
                patch("run_history.sqlite3.connect", side_effect=reject_backup),
                self.assertRaisesRegex(OSError, "No backup space"),
            ):
                initialize(database)
            self.assertEqual(database.read_bytes(), original)

    def test_activity_and_raw_prometheus_response_survive_reopening(self):
        with TemporaryDirectory() as directory:
            database = Path(directory) / "history.db"
            initialize(database)
            history = History("history-example", datetime.now(UTC), datetime.now(UTC), 3)
            proof = {
                "observed_photos": 3,
                "expected_photos": 3,
                "query": "query-for-history-example",
                "response": {"data": {"result": [{"value": [1, "3"]}]}},
            }
            save_activity(database, history, HistorySettings(), proof)
            save_activity(database, None, HistorySettings(), error="Prometheus unavailable")
            initialize(database)
            rows = activities(database)
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["error"], "Prometheus unavailable")
            self.assertEqual(json.loads(rows[1]["verification"]), proof)
            self.assertEqual(json.loads(rows[1]["simulation"])["instance"], history.instance)

    def test_workflow_receipt_is_saved_with_its_original_feedback(self):
        with TemporaryDirectory() as directory:
            database = Path(directory) / "history.db"
            initialize(database)
            save_replay(database, True, "original events")
            proof = {
                "run": {"id": 42, "run_attempt": 2},
                "steps": {"Train and compare": "success"},
                "proof": "https://example.org/artifact",
            }
            save_verification(database, replays(database)[0]["id"], proof)
            initialize(database)
            row = replays(database)[0]
            self.assertEqual(row["output"], "original events")
            self.assertEqual(json.loads(row["verification"]), proof)
