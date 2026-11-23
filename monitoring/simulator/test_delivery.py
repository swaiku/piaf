"""Verify event acknowledgements, authentication and batching."""

import json
import unittest
from unittest.mock import MagicMock, patch

import requests

from client import SendError, push
from engine import Config, generate
from history import record_snapshot
from metrics import SimulatorMetrics


class HistoryTests(unittest.TestCase):
    def test_cumulative_snapshots_preserve_the_histogram_and_sample_times(self):
        metrics = SimulatorMetrics()
        batch = {}
        record_snapshot(batch, metrics.registry, 30, 15)
        metrics.observe(generate(Config(count=1, average_birds=3)).telemetry[0])
        record_snapshot(batch, metrics.registry, 45, 15)

        histogram = batch["piaf_model_birds_per_photo"]["histogram"]
        self.assertEqual(histogram["aggregationTemporality"], 2)
        before, after = histogram["dataPoints"]
        self.assertEqual(before["timeUnixNano"], "30000000000")
        self.assertEqual(after["timeUnixNano"], "45000000000")
        self.assertEqual(after["startTimeUnixNano"], "15000000000")
        self.assertEqual(before["count"], "0")
        self.assertEqual(after["count"], "1")
        self.assertEqual(after["sum"], 3)
        self.assertEqual(after["explicitBounds"], [0, 1, 2, 3])
        self.assertEqual(after["bucketCounts"], ["0", "0", "0", "1", "0"])

        predictions = batch["piaf_model_predictions"]["sum"]
        self.assertTrue(predictions["isMonotonic"])
        self.assertEqual(sum(int(point["asInt"]) for point in predictions["dataPoints"]), 3)


class ClientTests(unittest.TestCase):
    def session(self, incomplete=False, unauthorized=False, duplicate=False):
        session = MagicMock()
        session.__enter__.return_value = session

        def request(method, url, **kwargs):
            response = requests.Response()
            response.status_code = 200
            events = kwargs["json"]["events"]
            result = {"results": [
                {"event_id": event["event_id"], "status": "duplicate" if duplicate else "accepted"}
                for event in events
            ]}
            if incomplete:
                result["results"] = []
            if unauthorized:
                response.status_code = 401
                result = {"detail": "Invalid simulation API key"}
            response._content = json.dumps(result).encode()
            return response

        session.request.side_effect = request
        return session

    def test_sends_linked_events_in_batches_of_at_most_100(self):
        bundle = generate(Config(count=205, feedback_rate=1))
        session = self.session()
        metrics = SimulatorMetrics()
        with patch("client.requests.Session", return_value=session):
            report = push(
                bundle, "https://example.invalid/api", "private-test-key",
                on_telemetry_accepted=metrics.observe,
            )
        calls = session.request.call_args_list
        self.assertTrue(calls[0].args[1].endswith("/telemetry"))
        for call in calls:
            self.assertLessEqual(len(call.kwargs["json"]["events"]), 100)
            self.assertEqual(call.kwargs["headers"]["X-API-Key"], "private-test-key")
            self.assertFalse(call.kwargs["allow_redirects"])
        self.assertEqual(report["telemetry"]["accepted"], 205)
        self.assertEqual(report["feedback"]["accepted"], len(bundle.feedback))
        with patch("client.requests.Session", return_value=self.session(duplicate=True)):
            push(
                bundle, "https://example.invalid/api", "private-test-key",
                on_telemetry_accepted=metrics.observe,
            )
        self.assertEqual(
            metrics.registry.get_sample_value(
                "piaf_model_birds_per_photo_count", {"model_version": bundle.telemetry[0]["model_version"]}
            ),
            205,
        )
        first_feedback = next(
            i for i, call in enumerate(calls) if call.args[1].endswith("/feedback")
        )
        self.assertTrue(
            all(call.args[1].endswith("/telemetry") for call in calls[:first_feedback])
        )

    def test_main_api_is_used_directly_without_dataset_handshake(self):
        session = self.session()
        with patch("client.requests.Session", return_value=session):
            push(generate(Config(count=1)), "https://example.invalid/api", "private-test-key")
        self.assertTrue(all(call.args[0] == "POST" for call in session.request.call_args_list))
        self.assertTrue(
            all(
                call.args[1].startswith("https://example.invalid/api/")
                for call in session.request.call_args_list
            )
        )

    def test_rejects_partial_acknowledgements(self):
        with (
            patch("client.requests.Session", return_value=self.session(incomplete=True)),
            self.assertRaises(SendError),
        ):
            push(generate(Config(count=2)), "https://example.invalid/api", "private-test-key")

    def test_reports_authentication_failure_without_disclosing_key(self):
        with (
            patch("client.requests.Session", return_value=self.session(unauthorized=True)),
            self.assertRaises(SendError) as error,
        ):
            push(generate(Config(count=2)), "https://example.invalid/api", "private-test-key")
        self.assertIn("401", str(error.exception))
        self.assertNotIn("private-test-key", str(error.exception))


if __name__ == "__main__":
    unittest.main()
