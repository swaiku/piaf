import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from iteration_summary import build_report, html_report, summary


class IterationSummaryTest(TestCase):
    def render(self, passed, publication, renderer=summary):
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
            return renderer(
                build_report(
                    folder,
                    {
                        "PREPARE": "success",
                        "VALIDATE": "success",
                        "PUBLISH": publication,
                        "RECORD": "success",
                        "ISOLATION": "success",
                    },
                )
            )

    def test_accepted_and_published_are_visible_without_downloading_an_artifact(self):
        text = self.render(True, "success")
        self.assertIn("# Result: VALIDATED AND PUBLISHED", text)
        self.assertIn("APPROVED", text)
        self.assertIn("Macro-F1", text)
        self.assertIn("≤ 20.00", text)
        self.assertIn("< 2000.0", text)
        self.assertNotIn("❌ Not met", text)
        self.assertIn("model-evidence-42-1", text)

    def test_refusal_with_retained_active_model_is_a_valid_result(self):
        text = self.render(False, "skipped")
        self.assertIn("VALIDATED — CANDIDATE REJECTED, ACTIVE MODEL RETAINED", text)
        self.assertIn("REJECTED", text)
        self.assertIn("NOT ATTEMPTED", text)
        self.assertIn("❌ Not met", text)
        self.assertIn("≥ 0.8200", text)
        self.assertIn("0.7000", text)
        self.assertIn("✅ Met", text)
        self.assertIn("Macro-F1: 0.7000 (required: ≥ 0.8200).", text)

    def test_failed_publication_does_not_hide_training_or_approval(self):
        text = self.render(True, "failure")
        self.assertIn("# Result: NOT VALIDATED", text)
        self.assertIn("Confirmed — checkpoint verified", text)
        self.assertIn("APPROVED", text)
        self.assertIn("FAILED", text)

    def test_missing_evidence_is_never_success(self):
        with TemporaryDirectory() as temporary:
            text = summary(build_report(Path(temporary), {}))
        self.assertIn("# Result: NOT VALIDATED", text)
        self.assertIn("NOT CONFIRMED", text)

    def test_preflight_success_does_not_claim_training_or_publication(self):
        with TemporaryDirectory() as temporary:
            folder = Path(temporary)
            (folder / "run.json").write_text(
                json.dumps({"check_only": True, "piaf_target": "test"})
            )
            (folder / "preflight").mkdir()
            (folder / "preflight/check.json").write_text('{"passed": true}')
            for name in ("api-before.json", "api-after.json"):
                (folder / name).write_text('{"version": "0.3.1"}')
            stages = {
                "PREPARE": "success",
                "PREFLIGHT": "success",
                "ISOLATION": "success",
                "RECORD": "success",
            }
            text = summary(build_report(folder, stages))
            self.assertIn("PREFLIGHT PASSED — NO GPU TRAINING OR PUBLICATION", text)
            self.assertIn("Not confirmed", text)
            self.assertNotIn("VALIDATED AND PUBLISHED", text)
            stages["ISOLATION"] = "failure"
            self.assertIn("NOT VALIDATED", summary(build_report(folder, stages)))

    def test_small_html_shows_the_refusal_reason_before_the_comparison(self):
        text = self.render(False, "skipped", html_report)
        self.assertIn('<html lang="en">', text)
        self.assertIn("VALIDATED — CANDIDATE REJECTED, ACTIVE MODEL RETAINED", text)
        self.assertIn("Macro-F1: 0.7000 (required: ≥ 0.8200).", text)
        self.assertLess(
            text.index("Why the candidate was rejected"), text.index("<table>")
        )
        self.assertIn("NOT ATTEMPTED — active model retained", text)
        self.assertIn("0.3.1", text)
        self.assertIn("model-evidence-42-1", text)
        self.assertLess(len(text.encode("utf-8")), 20_000)

    def test_html_distinguishes_accepted_published_and_publication_failure(self):
        text = self.render(True, "success", html_report)
        self.assertIn("VALIDATED AND PUBLISHED", text)
        self.assertNotIn("Why the candidate was rejected", text)
        text = self.render(True, "failure", html_report)
        self.assertIn("Result: NOT VALIDATED", text)
        self.assertIn("APPROVED", text)
        self.assertIn("FAILED", text)

    def test_html_escapes_evidence_text_and_works_without_scripts_or_styles(self):
        with TemporaryDirectory() as temporary:
            report = build_report(Path(temporary), {})
        report["candidate"] = '<script>alert("candidate")</script>'
        report["outcome"] = "</p><script>alert('outcome')</script>"
        text = html_report(report)
        self.assertIn("NOT VALIDATED", text)
        self.assertIn("&lt;script&gt;", text)
        for tag in ("<script", "<style", "<link", "<img"):
            self.assertNotIn(tag, text)
