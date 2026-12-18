import io
import json
import unittest
from unittest.mock import patch

from verify_review import replay


class ReplayTest(unittest.TestCase):
    def test_existing_api_key_and_simulation_version_are_sent(self):
        requests = []

        def receive(request, **_):
            requests.append(request)
            return io.BytesIO(
                json.dumps({"results": [{"status": "accepted"}]}).encode()
            )

        with (
            patch.dict("os.environ", {"PIAF_REVIEW_API_KEY": "existing-api-key"}),
            patch("verify_review.urlopen", side_effect=receive),
        ):
            replay(
                "http://existing-api:8000",
                "0.0.0-review-normal-example",
                0,
                objects=1,
                log=lambda *a, **kw: None,
            )
        self.assertEqual(len(requests), 2)
        for request in requests:
            self.assertEqual(request.get_header("X-api-key"), "existing-api-key")
            self.assertEqual(
                json.loads(request.data)["events"][0]["model_version"],
                "0.0.0-review-normal-example",
            )
