"""Validate the critical workflow steps rather than trusting its green job status."""

import re
import unittest
from pathlib import Path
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

        api = patch("review_runs.github_json")
        self.api = api.start()
        self.addCleanup(api.stop)
        self.api.return_value = {"jobs": [{"name": "iterate", "steps": self.steps}]}
        evidence = patch("review_runs.evidence_url", return_value="https://example.org/proof")
        self.evidence = evidence.start()
        self.addCleanup(evidence.stop)

    def check(self):
        return validate_workflow("owner/repo", self.run)

    def test_checks_the_exact_attempt_and_requires_the_evidence_artifact(self):
        self.assertEqual(self.check(), "https://example.org/proof")
        self.assertIn("runs/42/attempts/2/jobs", self.api.call_args.args[1])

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
            self.api.return_value = {"jobs": [{"name": "iterate", "steps": steps}]}
            with self.subTest(step=index, conclusion=conclusion), self.assertRaises(ValueError):
                self.check()

    def test_rejected_candidate_can_pass_when_the_workflow_verifies_the_unchanged_active_model(
        self,
    ):
        self.steps[2]["conclusion"] = "skipped"
        self.assertEqual(self.check(), "https://example.org/proof")

    def test_missing_artifact_prevents_validation(self):
        self.evidence.return_value = None
        with self.assertRaisesRegex(ValueError, "absent ou expiré"):
            self.check()

    def test_workflow_keeps_the_step_names_exposed_by_the_actions_api(self):
        workflow = Path(__file__).resolve().parents[2] / ".github/workflows/model-iteration.yml"
        steps = dict(re.findall(r"      - name: (.+)\n        id: (.+)", workflow.read_text()))
        self.assertEqual(
            {step["name"]: steps.get(step["name"]) for step in self.steps},
            {
                "Train and compare": "validate",
                "Record the API response after the decision": "record",
                "Publish, verify inference, restore on failure": "publish",
                "Verify the normal API stayed unchanged": "isolation",
            },
        )
