import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from verify_model_evidence import verify_isolation


class ModelIsolationTests(TestCase):
    def test_same_version_with_changed_artifact_is_rejected(self):
        before = {"version": "0.3.1", "files": [{"sha256": "original"}]}
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / "normal-api-before.json").write_text(json.dumps(before))
            (folder / "normal-api-after.json").write_text(json.dumps(before))
            self.assertIn("unchanged", verify_isolation(folder))
            after = {**before, "files": [{"sha256": "changed"}]}
            (folder / "normal-api-after.json").write_text(json.dumps(after))
            with self.assertRaisesRegex(ValueError, "normal API release changed"):
                verify_isolation(folder)

    def test_missing_after_receipt_cannot_prove_isolation(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / "normal-api-before.json").write_text('{"version": "0.3.1"}')
            with self.assertRaises(FileNotFoundError):
                verify_isolation(folder)
