import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import MagicMock, PropertyMock, patch
from urllib.error import URLError

from dispatch_webhook import dispatch
from model_iteration import (
    MODEL_SIZE_BUDGET_BYTES,
    candidate_version,
    claim,
    comparison_checks,
    distill,
    export_candidate,
    has_new_training_data,
    predict,
    preflight,
    publish,
    publish_through_bucket,
    record_training,
    require_compatible_baseline,
    species_test_digest,
)


class CloudIterationTest(TestCase):
    def test_preflight_rejects_the_old_api_before_any_gpu_work(self):
        with (
            patch(
                "model_iteration.subprocess.check_output",
                return_value="--root --source --version",
            ),
            patch("model_iteration.distill") as gpu,
            patch("model_iteration.verify") as verify,
            self.assertRaisesRegex(ValueError, "outdated"),
        ):
            preflight(
                Path("active"),
                "https://example.org/api/simulation",
                "api",
                Path("photo.jpg"),
                "http://localhost/simulation",
            )
        gpu.assert_not_called()
        verify.assert_not_called()

    def test_preflight_checks_baseline_permissions_and_real_inference(self):
        manifest = {"version": "0.3.2"}
        with (
            patch(
                "model_iteration.subprocess.check_output",
                return_value="--expected-active --restore",
            ),
            patch("model_iteration.subprocess.run") as command,
            patch("model_iteration.read", return_value=manifest),
            patch("model_iteration.latest", return_value=manifest),
            patch("model_iteration.require_compatible_baseline") as compatible,
            patch("model_iteration.verify") as verify,
            patch("model_iteration.distill") as gpu,
        ):
            preflight(
                Path("active"),
                "https://example.org/api/simulation",
                "api",
                Path("photo.jpg"),
                "http://localhost/simulation",
            )
        compatible.assert_called_once_with(Path("active"))
        self.assertIn("TemporaryDirectory", command.call_args.args[0][-1])
        verify.assert_called_once_with(
            "http://localhost/simulation", "0.3.2", Path("photo.jpg")
        )
        gpu.assert_not_called()

    def test_runner_smoke_check_is_below_two_seconds(self):
        active = {
            "evaluation_inputs": {"test": "same"},
            "macro_f1": 0.75,
            "count_mae": 0.2,
            "size_bytes": 1000,
            "latency_ms": 20.0,
        }
        self.assertTrue(
            all(comparison_checks({**active, "latency_ms": 1999.0}, active).values())
        )
        for field, value in (
            ("latency_ms", 2000.0),
            ("size_bytes", MODEL_SIZE_BUDGET_BYTES + 1),
            ("macro_f1", 0.74),
            ("count_mae", 0.21),
        ):
            with self.subTest(field=field):
                self.assertFalse(
                    comparison_checks({**active, field: value}, active)[field]
                )
        different = {**active, "evaluation_inputs": {"test": "different"}}
        self.assertFalse(comparison_checks(different, active)["same_evaluation_inputs"])

    def test_larger_candidate_can_fit_the_mobile_size_budget(self):
        active = {
            "evaluation_inputs": {"test": "same"},
            "macro_f1": 0.75,
            "count_mae": 0.2,
            "size_bytes": 12_000_000,
            "latency_ms": 20.0,
        }
        for size in (12_000_001, MODEL_SIZE_BUDGET_BYTES):
            with self.subTest(size=size):
                candidate = {**active, "macro_f1": 0.76, "size_bytes": size}
                self.assertTrue(all(comparison_checks(candidate, active).values()))
        oversized = {
            **active,
            "macro_f1": 0.76,
            "size_bytes": MODEL_SIZE_BUDGET_BYTES + 1,
        }
        self.assertFalse(comparison_checks(oversized, active)["size_bytes"])

    def test_stale_baseline_is_rejected_before_distillation(self):
        with (
            patch(
                "model_iteration.read",
                return_value={"evaluation_inputs": {"test": "old"}},
            ),
            patch("model_iteration.evaluation_inputs", return_value={"test": "new"}),
            self.assertRaisesRegex(ValueError, "different evaluation inputs"),
        ):
            require_compatible_baseline(Path("active"))

    def test_iteration_runs_only_on_new_training_data(self):
        locked = {
            "prepare_species_data": {"data/processed/species/split.csv": "a"},
            "crop_species": {"data/interim/inat_crops": "b.dir"},
            "label_app_photos": {"data/interim/app_crops": "d.dir"},
        }
        with (
            TemporaryDirectory() as directory,
            patch("model_iteration.locked_outputs", return_value=locked),
        ):
            release = Path(directory)
            lineage = release / "lineage.json"
            metrics = release / "metrics"
            metrics.mkdir()
            report = metrics / "label_app_photos.json"
            with patch("model_iteration.MODELLING", release):
                self.assertTrue(has_new_training_data(release))
                lineage.write_text(json.dumps({"dvc": locked}))
                report.write_text(json.dumps({"crops_kept": 0}))
                self.assertFalse(has_new_training_data(release))
                report.write_text(json.dumps({"crops_kept": 8}))
                self.assertTrue(has_new_training_data(release))
                lineage.write_text(json.dumps({"dvc": locked, "n_train_app": 8}))
                self.assertFalse(has_new_training_data(release))
                for stage, path in (
                    ("crop_species", "data/interim/inat_crops"),
                    ("label_app_photos", "data/interim/app_crops"),
                ):
                    changed = {**locked, stage: {path: "e.dir"}}
                    lineage.write_text(json.dumps({"dvc": changed, "n_train_app": 8}))
                    self.assertTrue(has_new_training_data(release))

    def test_species_evaluation_ignores_new_training_photos(self):
        with (
            TemporaryDirectory() as directory,
            patch("model_iteration.MODELLING", Path(directory)),
        ):
            crops = Path(directory, "data/interim/inat_crops")
            split = Path(directory, "data/processed/species/split.csv")
            (crops / "a").mkdir(parents=True)
            split.parent.mkdir(parents=True)
            (crops / "a/test.jpg").write_bytes(b"test")
            (crops / "a/train.jpg").write_bytes(b"train")
            (crops / "metadata.csv").write_text(
                "file,crop\na/test.jpg,a/test.jpg\na/train.jpg,a/train.jpg\n"
            )
            split.write_text("file,label,split\na/test.jpg,a,test\n")
            before = species_test_digest()
            split.write_text(
                "file,label,split\na/test.jpg,a,test\na/train.jpg,a,train\n"
            )
            self.assertEqual(species_test_digest(), before)
            (crops / "a/test.jpg").write_bytes(b"other crop")
            self.assertNotEqual(species_test_digest(), before)

    def test_candidate_version_is_the_next_free_patch(self):
        self.assertEqual(candidate_version("0.2.0"), "0.2.1")
        self.assertEqual(candidate_version("0.2.1-p4.42.1+build"), "0.2.2")
        # 0.2.1 was uploaded, then rolled back: its files stay in the bucket
        self.assertEqual(
            candidate_version("0.2.0", ["0.1.0", "0.2.0", "0.2.1"]), "0.2.2"
        )

    def test_distillation_runs_on_the_gpu_vm_only_with_launcher_credentials(self):
        with (
            patch("model_iteration.subprocess.run") as command,
            patch("model_iteration.run_modelling") as local,
        ):
            with patch.dict(
                "os.environ",
                {
                    "PIAF_LAUNCHER_CREDENTIALS": "/tmp/creds.json",
                    "PIAF_INPUT_LOCK": "/tmp/input.lock",
                },
            ):
                distill()
            self.assertEqual(
                Path(command.call_args.args[0][0]).parts[-3:],
                ("infra", "cloud", "train-on-gpu.sh"),
            )
            self.assertEqual(command.call_args.args[0][1], "/tmp/input.lock")
            local.assert_not_called()
            with patch.dict("os.environ", {}, clear=True):
                distill()
            local.assert_called_once_with(
                "dvc", "repro", "--force", "--single-item", "distill_student"
            )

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

    def test_bucket_rollback_timeout_preserves_the_inference_error(self):
        storage = MagicMock()
        pointer = storage.Client.return_value.bucket.return_value.blob.return_value
        type(pointer).generation = PropertyMock(side_effect=[4, 5])
        original = b'{"version":"1.2.3"}'
        pointer.download_as_bytes.return_value = original
        with (
            TemporaryDirectory() as directory,
            patch.dict(
                "sys.modules",
                {
                    "google.api_core.exceptions": MagicMock(GoogleAPIError=OSError),
                    "google.cloud": MagicMock(storage=storage),
                },
            ),
            patch("model_iteration.latest", return_value={"version": "1.2.3"}),
            patch(
                "model_iteration.wait_for_release",
                side_effect=[None, TimeoutError("not served")],
            ),
            patch("model_iteration.verify", side_effect=ValueError("Inference failed")),
            self.assertRaisesRegex(ValueError, "Inference failed") as raised,
        ):
            publish_through_bucket(
                "gs://test/releases",
                Path(directory),
                "1.2.3",
                "1.2.4",
                "https://piaf.example",
                Path("photo.jpg"),
            )
        self.assertIn("not served", raised.exception.__notes__[0])
        pointer.upload_from_string.assert_called_with(
            original, content_type="application/json", if_generation_match=5
        )
