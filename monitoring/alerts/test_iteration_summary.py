import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from iteration_summary import summary


class IterationSummaryTest(TestCase):
    def render(self, passed, publication):
        with TemporaryDirectory() as temporary:
            folder = Path(temporary)
            (folder / "model.pt").write_bytes(b"trained")
            metrics = {
                "macro_f1": 0.82,
                "count_mae": 0.1,
                "size_bytes": 12000000,
                "latency_ms": 126,
            }
            after = "0.3.2" if publication == "success" else "0.3.1"
            files = {
                "run.json": {
                    "candidate": "0.3.2",
                    "piaf_target": "test",
                    "github_run_id": "42",
                    "github_run_attempt": "1",
                },
                "distillation.json": {
                    "checkpoint_sha256": hashlib.sha256(b"trained").hexdigest()
                },
                "comparison.json": {
                    "candidate": {**metrics, "macro_f1": 0.82 if passed else 0.7},
                    "active": metrics,
                    "checks": {
                        **dict.fromkeys(metrics, True),
                        "macro_f1": passed,
                        "same_evaluation_inputs": True,
                    },
                    "limits": {"size_bytes": 20000000, "latency_ms": 2000},
                    "passed": passed,
                },
                "api-before.json": {"version": "0.3.1"},
                "api-after.json": {"version": after},
                "0.3.2/manifest.json": {"version": "0.3.2"},
            }
            for name, value in files.items():
                path = folder / name
                path.parent.mkdir(exist_ok=True)
                path.write_text(json.dumps(value))
            return summary(
                folder,
                {
                    "PREPARE": "success",
                    "VALIDATE": "success",
                    "PUBLISH": publication,
                    "RECORD": "success",
                    "ISOLATION": "success",
                },
            )

    def test_accepted_and_published_are_visible_without_downloading_an_artifact(self):
        text = self.render(True, "success")
        self.assertIn("# Résultat : VALIDÉ ET PUBLIÉ", text)
        self.assertIn("**ACCEPTÉ**", text)
        self.assertIn("Macro-F1", text)
        self.assertIn("≤ 20.00", text)
        self.assertIn("< 2000.0", text)
        self.assertNotIn("❌ Non respectée", text)
        self.assertIn("model-evidence-42-1", text)

    def test_refusal_with_retained_active_model_is_a_valid_result(self):
        text = self.render(False, "skipped")
        self.assertIn("VALIDÉ — CANDIDAT REFUSÉ, ACTIF CONSERVÉ", text)
        self.assertIn("**REFUSÉ**", text)
        self.assertIn("NON EFFECTUÉE", text)
        self.assertIn("❌ Non respectée", text)
        self.assertIn("≥ 0.8200", text)
        self.assertIn("0.7000", text)
        self.assertIn("✅ Respectée", text)

    def test_failed_publication_does_not_hide_training_or_approval(self):
        text = self.render(True, "failure")
        self.assertIn("# Résultat : NON VALIDÉ", text)
        self.assertIn("Confirmé — checkpoint vérifié", text)
        self.assertIn("**ACCEPTÉ**", text)
        self.assertIn("ÉCHEC", text)

    def test_missing_evidence_is_never_success(self):
        with TemporaryDirectory() as temporary:
            text = summary(Path(temporary), {})
        self.assertIn("# Résultat : NON VALIDÉ", text)
        self.assertIn("NON CONFIRMÉ", text)
