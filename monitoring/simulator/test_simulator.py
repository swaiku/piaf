"""Contract, linking, reproducibility and local UI checks."""

import unittest
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from subprocess import CompletedProcess
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

from streamlit.testing.v1 import AppTest

from engine import PROFILES, Config, generate, validators
from history import History, HistorySettings


class GeneratorTests(unittest.TestCase):
    def test_all_contracts_and_links_across_profiles(self):
        for profile in PROFILES:
            with self.subTest(profile=profile):
                bundle = generate(
                    Config(count=80, feedback_rate=1, profile=profile)
                )
                self.assertEqual(len(bundle.telemetry), 80)
                self.assertEqual({event["platform"] for event in bundle.telemetry}, {"android", "ios"})
                birds = {}
                identifiers = set()
                for event in bundle.telemetry:
                    validators()["telemetry-event"].validate(event)
                    self.assertNotIn(event["event_id"], identifiers)
                    identifiers.add(event["event_id"])
                    self.assertEqual(event["pigeon_count"], len(event["predictions"]))
                    for bird in event["predictions"]:
                        left, top, right, bottom = bird["bbox"]
                        self.assertLess(left, right)
                        self.assertLess(top, bottom)
                        if bird["abstained"]:
                            self.assertEqual(bird["predicted_class"], "other")
                        birds[(event["prediction_id"], bird["object_id"])] = event, bird
                self.assertEqual(len(bundle.feedback), len(birds))
                for event in bundle.feedback:
                    validators()["feedback-event"].validate(event)
                    self.assertNotIn(event["event_id"], identifiers)
                    identifiers.add(event["event_id"])
                    original, bird = birds[(event["prediction_id"], event["object_id"])]
                    for field in ("install_id", "image_id", "model_version"):
                        self.assertEqual(event[field], original[field])
                    self.assertEqual(event["predicted_class"], bird["predicted_class"])
                    self.assertEqual(event["predicted_abstained"], bird["abstained"])
                    self.assertNotEqual(event["corrected_class"], event["predicted_class"])
                    self.assertGreater(
                        datetime.fromisoformat(event["occurred_at"]),
                        datetime.fromisoformat(original["occurred_at"]),
                    )

    def test_seed_and_config_reproduce_the_export(self):
        config = Config(count=20)
        first = generate(config)
        self.assertEqual(first, generate(config))
        self.assertNotEqual(first.telemetry, generate(replace(config, seed=43)).telemetry)

    def test_feedback_sampling_does_not_change_the_inferences(self):
        config = Config(count=20, feedback_rate=0)
        without = generate(config)
        with_feedback = generate(replace(config, feedback_rate=1))
        self.assertFalse(without.feedback)
        self.assertTrue(with_feedback.feedback)
        self.assertEqual(without.telemetry, with_feedback.telemetry)

    def test_sudden_change_preserves_baseline_then_changes_outputs(self):
        config = Config(count=100)
        normal = generate(config).telemetry
        changed = generate(replace(config, profile="sudden")).telemetry
        self.assertEqual(normal[:50], changed[:50])
        self.assertNotEqual(normal[50:], changed[50:])
        baseline = [p["confidence"] for event in normal[50:] for p in event["predictions"]]
        degraded = [p["confidence"] for event in changed[50:] for p in event["predictions"]]
        self.assertLess(sum(degraded) / len(degraded), sum(baseline) / len(baseline) - 0.2)

    def test_invalid_configuration_is_rejected(self):
        for change in (
            {"count": 0},
            {"count": 5001},
            {"feedback_rate": -0.1},
            {"feedback_rate": float("nan")},
            {"interval_seconds": 0},
            {"profile": "unknown"},
            {"start_at": "2026-01-01T00:00:00"},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                generate(replace(Config(), **change))


class InterfaceTests(unittest.TestCase):
    def test_review_links_only_the_actions_run_for_the_degraded_version(self):
        run = {"id": 16, "run_attempt": 1, "status": "completed", "conclusion": "success",
               "html_url": "https://github.com/swaiku/piaf/actions/runs/16"}
        artifact = f"{run['html_url']}/artifacts/42"
        output = "normal | model_version=0.0.0-normal\ndegraded | model_version=0.0.0-degraded\nPASS"
        with (
            TemporaryDirectory() as directory,
            patch.dict("os.environ", {
                "PIAF_REVIEW_API_URL": "http://api:8000",
                "PIAF_PROMETHEUS_URL": "http://prometheus:9090",
                "PIAF_REVIEW_HISTORY_DB": str(Path(directory) / "history.db"),
                "PIAF_REVIEW_GITHUB_REPOSITORY": "swaiku/piaf",
                "PIAF_REVIEW_GITHUB_TOKEN": "test-read-token",
            }),
            patch("subprocess.run", return_value=CompletedProcess([], 0, stdout=output)),
            patch("review_runs.alertmanager_connected", return_value=True),
            patch("review_runs.test_runs", return_value={
                "P4 · cloud · 0.0.0-degraded": [{**run, "html_url": "https://example.org/wrong"}],
                "P4 · test · 0.0.0-degraded": [run],
            }),
            patch("review_runs.evidence_url", return_value=artifact),
        ):
            path = str(Path(__file__).with_name("app.py"))
            app = AppTest.from_file(path).run()
            app.button[1].click().run()
            reopened = AppTest.from_file(path).run()
        self.assertFalse(reopened.exception)
        self.assertTrue(any("5/30 : 0" in block.value and "6/30 : 1" in block.value for block in reopened.markdown))
        self.assertIn("verify_model_evidence.py", reopened.code[0].value)
        self.assertEqual(
            [button.proto.url for button in reopened.get("link_button")][-2:],
            [run["html_url"], artifact],
        )

    def test_review_button_replays_feedback_against_the_test_api(self):
        with (
            TemporaryDirectory() as directory,
            patch.dict("os.environ", {
                "PIAF_REVIEW_API_URL": "http://api:8000",
                "PIAF_PROMETHEUS_URL": "http://prometheus:9090",
                "PIAF_REVIEW_HISTORY_DB": str(Path(directory) / "history.db"),
            }),
            patch("subprocess.run", side_effect=[
                CompletedProcess([], 0, stdout="premier"),
                CompletedProcess([], 1, stdout="deuxième"),
                CompletedProcess([], 0, stdout="troisième"),
            ]) as replay,
        ):
            app = AppTest.from_file(str(Path(__file__).with_name("app.py"))).run()
            for _ in range(3):
                app.button[1].click().run()
            reopened = AppTest.from_file(str(Path(__file__).with_name("app.py"))).run()
            self.assertFalse(reopened.exception)
            self.assertIn("Rejeu réussi", reopened.success[0].value)
            self.assertIn("Rejeu échoué", reopened.error[0].value)
            self.assertFalse(reopened.code)
            for checkbox in reopened.checkbox:
                checkbox.check()
            reopened.run()
            self.assertEqual([code.value for code in reopened.code], ["troisième", "deuxième"])
            self.assertEqual(replay.call_count, 3)
        command = replay.call_args.args[0]
        self.assertEqual(Path(command[1]).name, "verify_review.py")
        self.assertEqual(command[2:], [
            "--api-url", "http://api:8000", "--prometheus-url", "http://prometheus:9090",
        ])

    def test_single_button_uses_the_settings_and_opens_the_run_in_grafana(self):
        end = datetime(2026, 11, 23, 12, tzinfo=UTC)
        start = end - timedelta(hours=6)
        history = History("history-test", start, end, 43)
        with patch("history.load_demo_history", return_value=history) as load:
            app = AppTest.from_file(str(Path(__file__).with_name("app.py"))).run()
            self.assertFalse(app.exception)
            self.assertEqual([button.label for button in app.button], ["Simuler dans Prometheus"])
            self.assertEqual(app.number_input(key="users").value, 40)
            self.assertEqual(app.number_input(key="hours").value, 24)
            load.assert_not_called()

            values = {
                "users": 17,
                "hours": 6,
                "gap": 90,
                "gap_variation": 25,
                "latency": 230,
                "latency_variation": 20,
                "threshold": 80,
                "threshold_variation": 10,
                "birds": 2.0,
                "birds_variation": 30,
            }
            for key, value in values.items():
                app.number_input(key=key).set_value(value)
            app.button[0].click().run()
            self.assertFalse(app.exception)
            load.assert_called_once_with(HistorySettings(
                users=17, hours=6, average_gap_minutes=90, gap_variation=0.25,
                model=replace(
                    HistorySettings().model,
                    average_latency_ms=230, latency_variation=0.2,
                    average_abstention_threshold=0.8, abstention_variation=0.1,
                    average_birds=2, bird_count_variation=0.3,
                ),
            ))
            self.assertIn("43 photos", app.success[0].value)
            self.assertIn("6 h", app.success[0].value)
            link = urlsplit(app.get("link_button")[0].proto.url)
            self.assertEqual(link.path, "/d/piaf-model-usage")
            self.assertEqual(
                parse_qs(link.query),
                {
                    "from": [str(int(start.timestamp() * 1000))],
                    "to": [str(int(end.timestamp() * 1000))],
                    "var-job": ["piaf-simulator"],
                    "var-simulation": [history.instance],
                },
            )


if __name__ == "__main__":
    unittest.main()
