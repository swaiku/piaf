import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path

from feedback_exporter import metrics


def ago(days):
    return (datetime.now(UTC) - timedelta(days=days)).isoformat()


class FeedbackExporterTest(unittest.TestCase):
    def count(self, *events):
        """Each event is (occurred days ago, received days ago, corrected class or None for bad JSON[, object])."""
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "events.db"
            with closing(sqlite3.connect(database)) as db, db:
                db.execute(
                    "CREATE TABLE events (kind, install_id, prediction_id, occurred_at,"
                    " received_at, model_version, payload, reconciliation)"
                )
                for occurred, received, corrected, *rest in events:
                    payload = "{" if corrected is None else json.dumps({
                        "object_id": rest[0] if rest else "o1", "predicted_class": "wood pigeon",
                        "predicted_abstained": False, "corrected_class": corrected,
                    })
                    db.execute(
                        "INSERT INTO events VALUES ('feedback', 'i', 'p', ?, ?, '1.2.0', ?, 'matched')",
                        (ago(occurred), ago(received), payload),
                    )
            body = metrics(database).decode()
        return {
            outcome: int(line.rsplit(" ", 1)[1])
            for line in body.splitlines()[1:]
            for outcome in ("agree", "disagree") if f'outcome="{outcome}"' in line
        }

    def test_latest_edit_wins(self):
        disagree_then_agree = ((2, 2, "collared dove"), (1, 1, "wood pigeon"))
        self.assertEqual(self.count(*disagree_then_agree), {"agree": 1, "disagree": 0})

    def test_delayed_old_edit_does_not_replace_the_latest_user_answer(self):
        for events in (
            ((1, 1, "wood pigeon"), (2, 0, "collared dove")),
            ((2, 0, "collared dove"), (1, 1, "wood pigeon")),
        ):
            with self.subTest(events=events):
                self.assertEqual(self.count(*events), {"agree": 1, "disagree": 0})

    def test_recent_edit_of_old_correction_is_counted(self):
        self.assertEqual(
            self.count((10, 10, "wood pigeon"), (1, 1, "collared dove")),
            {"agree": 0, "disagree": 1},
        )

    def test_objects_outside_window_are_ignored(self):
        self.assertEqual(
            self.count((10, 10, "collared dove"), (1, 1, "wood pigeon", "o2")),
            {"agree": 1, "disagree": 0},
        )

    def test_future_edit_does_not_fall_back_to_an_older_answer(self):
        self.assertEqual(
            self.count((2, 2, "collared dove"), (-1, 1, "wood pigeon"), (1, 1, "wood pigeon", "o2")),
            {"agree": 1, "disagree": 0},
        )

    def test_malformed_payload_is_skipped(self):
        self.assertEqual(
            self.count((1, 1, None, "o0"), (1, 1, "collared dove")),
            {"agree": 0, "disagree": 1},
        )


if __name__ == "__main__":
    unittest.main()
