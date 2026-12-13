"""Check VM deployment without exposing credentials or changing unrelated services."""

import json
import runpy
import unittest
from pathlib import Path
from unittest.mock import patch


class DeploymentTests(unittest.TestCase):
    def test_reuses_runtime_credentials_and_history_with_packaged_source(self):
        current = {
            "Config": {
                "Labels": {"com.docker.compose.project": "piaf-p4"},
                "Env": ["PIAF_API_KEY=private$value", "PIAF_REVIEW_API_URL=http://piaf-api:8000"],
            },
            "Mounts": [
                {
                    "Type": "volume",
                    "Destination": "/var/lib/piaf-review",
                    "Name": "existing-history",
                    "RW": True,
                },
                {
                    "Type": "bind",
                    "Destination": "/run/secrets/github_read_token",
                    "Source": "/private/token",
                    "RW": False,
                },
                {
                    "Type": "bind",
                    "Destination": "/app/monitoring/alerts",
                    "Source": "/old/alerts",
                    "RW": False,
                },
            ],
            "NetworkSettings": {"Networks": {"existing-network": {}}},
            "HostConfig": {
                "PortBindings": {"8501/tcp": [{"HostIp": "127.0.0.1", "HostPort": "8501"}]}
            },
        }

        def inspect_compose(command, **kwargs):
            self.assertEqual(command[:4], ["docker", "compose", "-p", "piaf-p4"])
            config = json.loads(Path(command[5]).read_text())
            service = config["services"]["simulator"]
            self.assertEqual(list(config["services"]), ["simulator"])
            self.assertEqual(service["environment"]["PIAF_API_KEY"], "private$$value")
            self.assertEqual(config["volumes"]["existing0"]["name"], "existing-history")
            self.assertNotIn("/app/monitoring/alerts", [m["target"] for m in service["volumes"]])
            self.assertEqual(service["ports"][0]["host_ip"], "127.0.0.1")

        script = Path(__file__).resolve().parents[2] / "infra/cloud/deploy-simulator.py"
        with (
            patch.dict("os.environ", {"GITHUB_REPOSITORY": "owner/repo", "GITHUB_SHA": "a" * 40}),
            patch("subprocess.check_output", return_value=json.dumps([current]).encode()),
            patch("subprocess.run", side_effect=inspect_compose) as deploy,
        ):
            runpy.run_path(str(script), run_name="__main__")
        deploy.assert_called_once()
