"""Validate the critical workflow steps rather than trusting its green job status."""

import unittest
from io import BytesIO
from unittest.mock import patch
from urllib.error import HTTPError
from zipfile import ZipFile

from review_runs import validate_workflow, workflow_failure


class WorkflowValidationTests(unittest.TestCase):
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
