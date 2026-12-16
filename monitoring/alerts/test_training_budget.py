import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import MagicMock, patch

from model_iteration import check_cpu_path, reserve_gpu, restore_distillation, train


class TrainingBudgetTests(TestCase):
    def test_cpu_preflight_checks_exports_without_spending_or_publishing(self):
        with (
            TemporaryDirectory() as temporary,
            patch.dict(
                os.environ, PIAF_TARGET="test", MLFLOW_TRACKING_URI="http://mlflow"
            ),
            patch.dict("sys.modules", {"dotenv": MagicMock()}),
            patch("model_iteration.require_compatible_baseline"),
            patch("model_iteration.read", return_value={"version": "0.3.1"}),
            patch("model_iteration.verify"),
            patch("model_iteration.urlopen", return_value=BytesIO(b"OK")),
            patch("model_iteration.run_modelling"),
            patch("model_iteration.export_candidate"),
            patch("model_iteration.compare", return_value=False),
            patch("model_iteration.distill") as gpu,
            patch("model_iteration.publish") as publish,
        ):
            output = Path(temporary)
            check_cpu_path("0.3.2", "http://api", output, Path("active"), Path("image"))
            receipt = json.loads((output / "check.json").read_text())
            self.assertEqual(
                receipt, {"passed": True, "gpu_started": False, "published": False}
            )
        gpu.assert_not_called()
        publish.assert_not_called()

    def test_failed_cpu_conversion_cannot_report_readiness(self):
        with (
            TemporaryDirectory() as temporary,
            patch.dict(
                os.environ, PIAF_TARGET="test", MLFLOW_TRACKING_URI="http://mlflow"
            ),
            patch.dict("sys.modules", {"dotenv": MagicMock()}),
            patch("model_iteration.require_compatible_baseline"),
            patch("model_iteration.read", return_value={"version": "0.3.1"}),
            patch("model_iteration.verify"),
            patch("model_iteration.urlopen", return_value=BytesIO(b"OK")),
            patch(
                "model_iteration.run_modelling",
                side_effect=RuntimeError("conversion failed"),
            ),
            patch("model_iteration.export_candidate") as export,
        ):
            output = Path(temporary)
            with self.assertRaisesRegex(RuntimeError, "conversion failed"):
                check_cpu_path(
                    "0.3.2", "http://api", output, Path("active"), Path("image")
                )
            self.assertFalse((output / "check.json").exists())
        export.assert_not_called()

    def test_concurrent_requests_and_retries_share_one_durable_slot(self):
        with (
            TemporaryDirectory() as temporary,
            patch.dict(os.environ, GITHUB_RUN_ID="42"),
        ):
            database = Path(temporary) / "gpu.db"

            def attempt(_):
                try:
                    reserve_gpu(database)
                    return True
                except ValueError:
                    return False

            with ThreadPoolExecutor(max_workers=2) as pool:
                self.assertEqual(sorted(pool.map(attempt, range(2))), [False, True])
            with self.assertRaisesRegex(ValueError, "already consumed"):
                reserve_gpu(database)

    def test_recovery_exports_the_paid_checkpoint_without_training(self):
        with (
            patch("model_iteration.restore_distillation") as restore,
            patch("model_iteration.distill") as gpu,
            patch("model_iteration.export_candidate") as export,
        ):
            train("0.3.2", "https://example.org", Path("output"), resume=Path("source"))
        restore.assert_called_once_with(Path("source"))
        export.assert_called_once()
        gpu.assert_not_called()

    def test_recovery_cannot_fall_back_to_gpu_on_missing_or_invalid_evidence(self):
        with (
            TemporaryDirectory() as temporary,
            patch("model_iteration.distill") as gpu,
            patch("model_iteration.export_candidate") as export,
            self.assertRaises(FileNotFoundError),
        ):
            train(
                "0.3.2", "https://example.org", Path("output"), resume=Path(temporary)
            )
        gpu.assert_not_called()
        export.assert_not_called()

    def test_recovery_checks_source_context_code_weights_and_dvc_before_reuse(self):
        import yaml

        with TemporaryDirectory() as temporary:
            folder = Path(temporary)
            source, modelling = folder / "source", folder / "modelling"
            source.mkdir()
            modelling.mkdir()
            run = {
                "github_sha": "a" * 40,
                "observed_version": "feedback-1",
                "piaf_target": "test",
                "github_run_id": "19",
                "candidate": "0.3.2",
            }
            proof = {
                "checkpoint_sha256": hashlib.sha256(b"paid").hexdigest(),
                "mlflow_run_id": "mlflow-19",
                "observed_version": "feedback-1",
                "candidate_version": "0.3.2",
            }
            lock = {"stages": {"distill_student": {"deps": ["frozen"]}}}
            for name, data in (
                ("run.json", run),
                ("distillation.json", proof),
                ("model.json", {"run_id": "mlflow-19"}),
            ):
                (source / name).write_text(json.dumps(data))
            (source / "model.pt").write_bytes(b"paid")
            for name in ("input.lock", "distillation.lock"):
                (source / name).write_text(yaml.safe_dump(lock))
            with (
                patch.dict(
                    os.environ, OBSERVED_VERSION="feedback-1", PIAF_TARGET="test"
                ),
                patch("model_iteration.MODELLING", modelling),
                patch("model_iteration.subprocess.run") as code,
                patch(
                    "model_iteration.subprocess.check_output",
                    return_value=yaml.safe_dump(lock).encode(),
                ),
                patch("model_iteration.run_modelling") as dvc,
                patch("model_iteration.distillation_evidence", return_value=proof),
            ):
                restore_distillation(source)
                self.assertEqual(
                    yaml.safe_load((modelling / "dvc.lock").read_text()), lock
                )
                dvc.assert_called_once_with("dvc", "pull")
                self.assertIn("--exit-code", code.call_args.args[0])
                dvc.reset_mock()
                with (
                    patch.dict(os.environ, PIAF_TARGET="cloud"),
                    self.assertRaisesRegex(ValueError, "original"),
                ):
                    restore_distillation(source)
                (source / "model.pt").write_bytes(b"corrupt")
                with self.assertRaisesRegex(ValueError, "checksum"):
                    restore_distillation(source)
                dvc.assert_not_called()
