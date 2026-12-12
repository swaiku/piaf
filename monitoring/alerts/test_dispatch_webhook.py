import io
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from dispatch_webhook import dispatch


class DispatchTest(unittest.TestCase):
    def test_simulated_versions_cannot_dispatch_to_cloud(self):
        for version, expected in [
            ("0.0.0-review-degraded-test", "test"),
            ("0.0.0-sim-training-test", "test"),
            ("1.2.3", "cloud"),
        ]:
            with self.subTest(version=version), TemporaryDirectory() as directory:
                response = io.BytesIO()
                response.status = 204
                with patch(
                    "dispatch_webhook.urlopen", return_value=response
                ) as request:
                    dispatch(
                        Path(directory) / "dispatch.db",
                        version,
                        "owner/repo",
                        "cloud",
                        "develop",
                        "secret",
                    )
                payload = json.loads(request.call_args.args[0].data)
                self.assertEqual(payload["inputs"]["target"], expected)
