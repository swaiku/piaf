"""An accepted write is not enough: verify the exact simulation's metrics."""

import unittest
from datetime import UTC, datetime
from unittest.mock import patch

from history import History, verify_history


class ActivityVerificationTests(unittest.TestCase):
    def test_reads_the_simulations_own_count_at_its_final_timestamp(self):
        history = History(
            "history-specific",
            datetime(2026, 12, 1, tzinfo=UTC),
            datetime(2026, 12, 2, tzinfo=UTC),
            43,
        )
        with patch("history.requests.Session") as sessions:
            session = sessions.return_value.__enter__.return_value
            session.get.return_value.json.return_value = {
                "status": "success",
                "data": {"result": [{"value": [1, "43"]}]},
            }
            self.assertEqual(verify_history(history), 43)
            proof = verify_history(history, details=True)
            self.assertEqual(proof["observed_photos"], 43)
            self.assertEqual(proof["expected_photos"], 43)
            self.assertEqual(proof["response"]["data"]["result"][0]["value"][1], "43")
            params = session.get.call_args.kwargs["params"]
            self.assertIn('instance="history-specific"', params["query"])
            self.assertEqual(params["time"], history.end.timestamp())

    def test_missing_or_wrong_counts_do_not_pass_the_verification(self):
        history = History("history-specific", datetime.now(UTC), datetime.now(UTC), 43)
        for rows in ([], [{"value": [1, "42"]}]):
            with self.subTest(rows=rows), patch("history.requests.Session") as sessions:
                session = sessions.return_value.__enter__.return_value
                session.get.return_value.json.return_value = {
                    "status": "success",
                    "data": {"result": rows},
                }
                with self.assertRaises(RuntimeError):
                    verify_history(history)
