import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import MagicMock, patch
from urllib.error import URLError

from dispatch_webhook import dispatch
from model_iteration import claim, publish


class CloudIterationTest(TestCase):
    def test_dispatch_retries_failures_and_deduplicates_success(self):
        with (
            TemporaryDirectory() as directory,
            patch("dispatch_webhook.urlopen") as request,
        ):
            database = Path(directory) / "dispatch.db"
            success = MagicMock()
            success.__enter__.return_value.status = 204
            request.side_effect = [URLError("unavailable"), success]
            args = (database, "1.2.3", "swaiku/piaf", "test", "develop", "test-token")
            with self.assertRaises(URLError):
                dispatch(*args)
            dispatch(*args)
            dispatch(*args)
            self.assertEqual(request.call_count, 2)
            payload = request.call_args.args[0].data
            self.assertEqual(
                json.loads(payload)["inputs"],
                {
                    "observed_version": "1.2.3",
                    "target": "test",
                },
            )

    def test_runner_claims_the_model_version_once(self):
        with TemporaryDirectory() as directory:
            database = Path(directory) / "iterations.db"
            self.assertTrue(claim(database, "1.2.3", require_review=False))
            self.assertFalse(claim(database, "1.2.3", require_review=False))
            self.assertTrue(claim(database, "1.2.4", require_review=False))

    def test_failed_inference_restores_the_previous_version(self):
        with TemporaryDirectory() as directory:
            candidate = Path(directory)
            (candidate / "manifest.json").write_text('{"version": "1.2.4"}')
            report = candidate / "comparison.json"
            report.write_text(
                json.dumps(
                    {
                        "passed": True,
                        "active": {"model_version": "1.2.3"},
                        "candidate": {"model_version": "1.2.4"},
                    }
                )
            )
            with (
                patch("model_iteration.subprocess.run") as command,
                patch(
                    "model_iteration.verify", side_effect=ValueError("Inference failed")
                ),
                self.assertRaisesRegex(ValueError, "Inference failed"),
            ):
                publish(
                    candidate,
                    report,
                    "https://piaf.example",
                    "piaf-test",
                    Path("photo.jpg"),
                )
            self.assertEqual(
                command.call_args_list[2].args[0][-5:],
                ["--restore", "--version", "1.2.3", "--expected-active", "1.2.4"],
            )
