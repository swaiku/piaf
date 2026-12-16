"""Validate the critical workflow steps rather than trusting its green job status."""

import hashlib
import json
import unittest
from io import BytesIO
from unittest.mock import patch
from urllib.error import HTTPError
from zipfile import ZipFile

from review_runs import (
    require_idle_training,
    validate_workflow,
    workflow_evidence,
    workflow_failure,
)
from review_runs import (
    test_runs as list_test_runs,
)


class WorkflowValidationTests(unittest.TestCase):
    def test_old_and_new_titles_match_without_losing_historical_runs(self):
        runs = [
            {"id": 1, "display_title": "P4 · test · old-version"},
            {"id": 2, "display_title": "Model · test · new-version"},
            {"id": 3, "display_title": "Model · cloud · new-version"},
        ]
        with patch(
            "review_runs.github_json", return_value={"workflow_runs": runs, "total_count": 3}
        ):
            matched = list_test_runs("owner/repo")
        self.assertEqual(matched["test · old-version"], [runs[0]])
        self.assertEqual(matched["test · new-version"], [runs[1]])
        self.assertEqual(matched["cloud · new-version"], [runs[2]])

    def test_another_gpu_launch_is_blocked_while_a_workflow_is_pending(self):
        for status in ("queued", "in_progress", "waiting"):
            with (
                patch("review_runs.test_runs", return_value={"run": [{"status": status}]}),
                self.assertRaisesRegex(ValueError, "déjà"),
            ):
                require_idle_training("owner/repo")
        with patch("review_runs.test_runs", return_value={"run": [{"status": "completed"}]}):
            require_idle_training("owner/repo")

    def setUp(self):
        self.run = {"id": 42, "run_attempt": 2, "status": "completed", "conclusion": "success"}
        self.steps = [
            {"name": "Train and compare", "conclusion": "success"},
            {"name": "Record the API response after the decision", "conclusion": "success"},
            {"name": "Publish, verify inference, restore on failure", "conclusion": "success"},
            {"name": "Verify the normal API stayed unchanged", "conclusion": "success"},
        ]

    def check(self):
        return validate_workflow("owner/repo", self.run)

    def test_checks_the_exact_attempt_and_requires_the_evidence_artifact(self):
        with (
            patch(
                "review_runs.github_json",
                return_value={"jobs": [{"name": "iterate", "steps": self.steps}]},
            ) as api,
            patch("review_runs.evidence_url", return_value="https://example.org/proof"),
        ):
            self.assertEqual(self.check(), "https://example.org/proof")
            self.assertIn("runs/42/attempts/2/jobs", api.call_args.args[1])

    def test_green_workflow_does_not_hide_skipped_training_or_failed_proof_or_publication(self):
        for index, conclusion in (
            (0, "skipped"),
            (0, "failure"),
            (1, "skipped"),
            (1, "failure"),
            (2, "failure"),
            (3, "skipped"),
            (3, "failure"),
        ):
            steps = [dict(step) for step in self.steps]
            steps[index]["conclusion"] = conclusion
            with (
                self.subTest(step=index, conclusion=conclusion),
                patch(
                    "review_runs.github_json",
                    return_value={"jobs": [{"name": "iterate", "steps": steps}]},
                ),
                patch("review_runs.evidence_url", return_value="https://example.org/proof"),
                self.assertRaises(ValueError),
            ):
                self.check()

    def test_rejected_candidate_can_pass_when_the_workflow_verifies_the_unchanged_active_model(
        self,
    ):
        self.steps[2]["conclusion"] = "skipped"
        with (
            patch(
                "review_runs.github_json",
                return_value={"jobs": [{"name": "iterate", "steps": self.steps}]},
            ),
            patch("review_runs.evidence_url", return_value="https://example.org/proof"),
        ):
            self.assertEqual(self.check(), "https://example.org/proof")

    def test_missing_artifact_prevents_validation(self):
        with (
            patch(
                "review_runs.github_json",
                return_value={"jobs": [{"name": "iterate", "steps": self.steps}]},
            ),
            patch("review_runs.evidence_url", return_value=None),
            self.assertRaisesRegex(ValueError, "absent ou expiré"),
        ):
            self.check()

    def test_preflight_only_is_explained_without_claiming_a_complete_iteration(self):
        steps = [
            {"name": "Check the complete CPU path before GPU training", "conclusion": "success"},
            {"name": "Train and compare", "conclusion": "skipped"},
        ]
        with (
            patch(
                "review_runs.github_json",
                return_value={"jobs": [{"name": "iterate", "steps": steps}]},
            ),
            self.assertRaisesRegex(ValueError, "Précontrôles terminés sans GPU"),
        ):
            self.check()


class WorkflowFailureTests(unittest.TestCase):
    def setUp(self):
        self.run = {"id": 42, "run_attempt": 2}
        self.job = {
            "name": "iterate",
            "html_url": "https://github.com/owner/repo/actions/runs/42/job/99",
            "steps": [
                {"name": "Prepare DVC", "number": 8, "conclusion": "success"},
                {"name": "Report the outcome", "number": 13, "conclusion": "failure"},
            ],
        }

    def test_continued_failure_links_to_the_preparation_step_and_shows_the_error(self):
        archive = BytesIO()
        with ZipFile(archive, "w") as logs:
            logs.writestr(
                "iterate/8_Prepare DVC.txt",
                (
                    "2026-12-15T14:13:25Z ENVIRONMENT_VARIABLE=do-not-display\n"
                    "2026-12-15T14:13:25Z script.sh: line 122: unexpected EOF while looking for matching quote\n"
                    "2026-12-15T14:13:25Z requests.exceptions.ConnectionError: Failed to connect\n"
                    "2026-12-15T14:13:25Z ##[error]Process completed with exit code 2.\n"
                ),
            )
        with (
            patch("review_runs.github_json", return_value={"jobs": [self.job]}) as api,
            patch("review_runs.github_token", return_value=None),
            patch("review_runs.urlopen") as download,
        ):
            download.return_value.__enter__.return_value.read.return_value = archive.getvalue()
            result = workflow_failure("owner/repo", self.run)
            self.assertIn("runs/42/attempts/2/jobs", api.call_args.args[1])
            self.assertIn("/attempts/2/logs", download.call_args.args[0].full_url)
        first = result["steps"][0]
        self.assertEqual(first["name"], "Prepare DVC")
        self.assertTrue(first["url"].endswith("/job/99#step:8:1"))
        self.assertIn("unexpected EOF", first["excerpt"])
        self.assertIn("requests.exceptions.ConnectionError: Failed to connect", first["excerpt"])
        self.assertNotIn("ENVIRONMENT_VARIABLE", first["excerpt"])

    def test_missing_log_permission_keeps_the_failed_step_link(self):
        with (
            patch("review_runs.github_json", return_value={"jobs": [self.job]}),
            patch(
                "review_runs.failure_logs", side_effect=HTTPError("url", 403, "Forbidden", {}, None)
            ),
        ):
            result = workflow_failure("owner/repo", self.run)
        self.assertIn("403", result["warning"])
        self.assertTrue(result["steps"][0]["url"].endswith("#step:13:1"))


class WorkflowEvidenceTests(unittest.TestCase):
    def setUp(self):
        workflow_evidence.cache_clear()
        self.files = {
            "run.json": {
                "github_run_id": "42",
                "github_run_attempt": "2",
                "piaf_target": "test",
                "candidate": "0.3.2",
                "observed_version": "alert-version",
            },
            "distillation.json": {
                "candidate_version": "0.3.2",
                "observed_version": "alert-version",
                "checkpoint_sha256": hashlib.sha256(b"trained").hexdigest(),
            },
            "student-training.json": {"n_train_app": 30},
            "comparison.json": {
                "candidate": {
                    "model_version": "0.3.2",
                    "macro_f1": 0.82,
                    "count_mae": 0.1,
                    "size_bytes": 12000000,
                    "latency_ms": 126,
                },
                "active": {
                    "model_version": "0.3.1",
                    "macro_f1": 0.81,
                    "count_mae": 0.1,
                    "size_bytes": 12000000,
                    "latency_ms": 90,
                },
                "checks": dict.fromkeys(
                    ("macro_f1", "count_mae", "size_bytes", "latency_ms", "same_evaluation_inputs"),
                    True,
                ),
                "passed": True,
            },
            "publication.txt": "failure",
            "api-before.json": {"version": "0.3.1"},
            "api-after.json": {"version": "0.3.1"},
            "0.3.2/manifest.json": {"version": "0.3.2"},
        }

    def load(self):
        content = BytesIO()
        with ZipFile(content, "w") as archive:
            for name, value in self.files.items():
                archive.writestr(name, value if name.endswith(".txt") else json.dumps(value))
            archive.writestr("model.pt", b"trained")
        with (
            patch(
                "review_runs.github_json",
                return_value={
                    "artifacts": [
                        {"id": 99, "name": "model-evidence-42-2", "expired": False},
                    ]
                },
            ),
            patch("review_runs.github_token", return_value=None),
            patch("review_runs.requests.get") as download,
        ):
            download.return_value.__enter__.return_value.raw.read.return_value = content.getvalue()
            result = workflow_evidence("owner/repo", 42, 2)
            self.assertEqual(workflow_evidence("owner/repo", 42, 2), result)
            download.assert_called_once()
        return result

    def test_publication_failure_preserves_confirmed_training_and_accepted_decision(self):
        result = self.load()
        self.assertTrue(result["trained"])
        self.assertEqual(result["n_train_app"], 30)
        self.assertTrue(result["comparison"]["passed"])
        self.assertEqual(result["publication"], "failure")
        self.assertEqual(result["served"], "0.3.1")
        self.assertTrue(result["retained"])

    def test_refusal_is_distinct_from_a_publication_error(self):
        self.files["comparison.json"]["checks"]["macro_f1"] = False
        self.files["comparison.json"]["candidate"]["macro_f1"] = 0.7
        self.files["comparison.json"]["passed"] = False
        self.files["publication.txt"] = "skipped"
        result = self.load()
        self.assertTrue(result["trained"])
        self.assertFalse(result["comparison"]["passed"])
        self.assertEqual(result["publication"], "skipped")
        self.assertTrue(result["retained"])

    def test_success_requires_the_served_manifest_to_match_the_candidate(self):
        self.files["publication.txt"] = "success"
        self.assertEqual(self.load()["publication"], "inconsistent")
        workflow_evidence.cache_clear()
        self.files["api-after.json"] = {"version": "0.3.2"}
        self.assertEqual(self.load()["publication"], "success")

    def test_wrong_attempt_or_checkpoint_cannot_confirm_training(self):
        self.files["run.json"]["github_run_attempt"] = "1"
        with self.assertRaisesRegex(ValueError, "autre tentative"):
            self.load()
        self.files["run.json"]["github_run_attempt"] = "2"
        self.files["distillation.json"]["checkpoint_sha256"] = "wrong"
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            self.load()

    def test_missing_or_expired_artifact_does_not_invent_results(self):
        with (
            patch("review_runs.github_json", return_value={"artifacts": []}),
            patch("review_runs.requests.get") as download,
        ):
            self.assertIsNone(workflow_evidence("owner/repo", 42, 2))
            download.assert_not_called()
