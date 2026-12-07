import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import MagicMock, patch
from urllib.error import URLError

from dispatch_webhook import dispatch
from model_iteration import claim, export_candidate, predict, publish, record_training


class CloudIterationTest(TestCase):
    def test_export_keeps_upstream_dvc_stages_frozen(self):
        with (
            patch("model_iteration.run_modelling") as run,
            patch("model_iteration.benchmark"),
        ):
            export_candidate("0.1.2", "https://piaf.example", Path("releases"))
        self.assertEqual(
            [call.args for call in run.call_args_list[:3]],
            [
                ("dvc", "repro", "--single-item", "eval_classifier"),
                ("dvc", "repro", "--single-item", "export_student"),
                ("dvc", "repro", "--single-item", "export_detector"),
            ],
        )

    def test_training_evidence_links_the_alert_to_saved_artifacts(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "outputs" / "distill"
            checkpoint.mkdir(parents=True)
            (checkpoint / "model.pt").write_bytes(b"trained weights")
            (checkpoint / "model.json").write_text('{"run_id": "real-run-id"}')
            candidate = root / "0.1.2"
            candidate.mkdir()
            (candidate / "manifest.json").write_text(
                '{"files": [{"name": "classifier.tflite"}]}'
            )
            with patch("model_iteration.MODELLING", root):
                record_training(root, "0.1.1", "0.1.2")
            proof = json.loads((root / "training.json").read_text())
            self.assertEqual(proof["observed_version"], "0.1.1")
            self.assertEqual(proof["candidate_version"], "0.1.2")
            self.assertEqual(proof["mlflow_run_id"], "real-run-id")
            self.assertEqual(len(proof["checkpoint_sha256"]), 64)
            self.assertEqual(proof["artifacts"], [{"name": "classifier.tflite"}])

    def test_inference_supports_detector_nchw_and_classifier_nhwc(self):
        for shape in ((1, 3, 512, 512), (1, 224, 224, 3)):
            with self.subTest(shape=shape):
                numpy = MagicMock()
                numpy.median.return_value = 1.0
                runtime = MagicMock()
                runtime.get_input_details.return_value = [
                    {"shape": shape, "dtype": numpy.float32, "index": 0}
                ]
                interpreter = MagicMock()
                interpreter.Interpreter.return_value = runtime
                pixels = numpy.asarray.return_value.__getitem__.return_value.__truediv__.return_value
                with patch.dict(
                    "sys.modules",
                    {
                        "numpy": numpy,
                        "PIL": MagicMock(),
                        "ai_edge_litert": MagicMock(),
                        "ai_edge_litert.interpreter": interpreter,
                    },
                ):
                    predict(
                        Path("release"),
                        {"files": [{"name": "model.tflite"}]},
                        Path("photo"),
                        1,
                    )
                if shape[1] == 3:
                    pixels.transpose.assert_called_once_with(0, 3, 1, 2)
                    expected = pixels.transpose.return_value
                else:
                    pixels.transpose.assert_not_called()
                    expected = pixels
                runtime.set_tensor.assert_called_once_with(0, expected)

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

    def test_completed_version_is_not_repeated(self):
        with TemporaryDirectory() as directory:
            database = Path(directory) / "iterations.db"
            for version, expected in (
                ("1.2.3", True),
                ("1.2.3", False),
                ("1.2.4", True),
            ):
                with claim(database, version, require_review=False) as acquired:
                    self.assertEqual(acquired, expected)

    def test_failed_iteration_can_retry_and_parallel_iteration_is_refused(self):
        with TemporaryDirectory() as directory:
            database = Path(directory) / "iterations.db"
            with (
                self.assertRaisesRegex(RuntimeError, "Training failed"),
                claim(database, "1.2.3", require_review=False) as acquired,
            ):
                self.assertTrue(acquired)
                with (
                    self.assertRaisesRegex(ValueError, "Another model iteration"),
                    claim(database, "1.2.4", require_review=False),
                ):
                    self.fail("Concurrent training must not start")
                raise RuntimeError("Training failed")
            with claim(database, "1.2.3", require_review=False) as acquired:
                self.assertTrue(acquired)

    def test_killed_process_releases_claim(self):
        import subprocess
        import sys

        with TemporaryDirectory() as directory:
            database = Path(directory) / "iterations.db"
            code = (
                "from pathlib import Path; from model_iteration import claim; import time; "
                f"context=claim(Path({str(database)!r}), '1.2.3', require_review=False); "
                "assert context.__enter__(); print('ready', flush=True); time.sleep(30)"
            )
            process = subprocess.Popen(
                [sys.executable, "-c", code],
                cwd=Path(__file__).parent,
                stdout=subprocess.PIPE,
                text=True,
            )
            try:
                self.assertEqual(process.stdout.readline().strip(), "ready")
                process.kill()
                process.wait(timeout=5)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait(timeout=5)
                process.stdout.close()
            with claim(database, "1.2.3", require_review=False) as acquired:
                self.assertTrue(acquired)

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
