import io
import json
import unittest
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

from retraining_signal import evaluate


def sample(value, **labels):
    return {"metric": labels, "value": [0, str(value)]}


class RetrainingSignalTest(unittest.TestCase):
    def test_reads_decision_and_volume_from_prometheus(self):
        for ready, review in [(1, 0), (1, 1), (0, 0)]:
            with self.subTest(ready=ready, review=review):
                rows = [
                    sample(24, outcome="agree"), sample(6, outcome="disagree"),
                    sample(ready, outcome="volume_ready"), sample(review, outcome="review"),
                ]
                response = io.BytesIO(json.dumps({"data": {"result": rows}}).encode())
                with patch("retraining_signal.urlopen", return_value=response) as request:
                    result = evaluate("http://localhost:9090", "1.2.0", "quality-test")
                query = parse_qs(urlsplit(request.call_args.args[0]).query)["query"][0]
                self.assertIn('job="piaf-simulator",model_version="1.2.0",instance="quality-test"', query)
                self.assertIn("piaf:feedback_review_decision", query)
                self.assertEqual(result["matched_objects"], 30)
                self.assertEqual(result["disagreements"], 6)
                self.assertIs(result["volume_ready"], bool(ready))
                self.assertIs(result["request_review"], bool(review))

    def test_live_health_is_distinct_from_no_feedback(self):
        for up in (0, 1):
            with self.subTest(up=up):
                rows = [sample(up, job="piaf-feedback", instance="feedback-exporter:9100")]
                response = io.BytesIO(json.dumps({"data": {"result": rows}}).encode())
                with patch("retraining_signal.urlopen", return_value=response):
                    if up:
                        result = evaluate("http://localhost:9090", "1.2.0", None)
                        self.assertEqual(result["matched_objects"], 0)
                        self.assertFalse(result["request_review"])
                    else:
                        with self.assertRaisesRegex(ValueError, "no healthy piaf-feedback exporter"):
                            evaluate("http://localhost:9090", "1.2.0", None)
