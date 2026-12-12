"""Validate the critical workflow steps rather than trusting its green job status."""

import unittest
from unittest.mock import patch

from review_runs import validate_workflow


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
