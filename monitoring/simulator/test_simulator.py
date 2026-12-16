"""Contract, linking, reproducibility and local UI checks."""

import json
import time
import unittest
from concurrent.futures import Future
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

from streamlit.testing.v1 import AppTest

from engine import PROFILES, Config, generate, validators
from history import History, HistorySettings
from run_history import activities, initialize, replays, save_activity, save_replay


class GeneratorTests(unittest.TestCase):
    def test_all_contracts_and_links_across_profiles(self):
        for profile in PROFILES:
            with self.subTest(profile=profile):
                bundle = generate(Config(count=80, feedback_rate=1, profile=profile))
                self.assertEqual(len(bundle.telemetry), 80)
                self.assertEqual(
                    {event["platform"] for event in bundle.telemetry}, {"android", "ios"}
                )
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


def inline_submit(function, *args):
    future = Future()
    future.set_result(function(*args))
    return future


def feedback_reply(*, version="0.0.0-feedback", alert=False, training_ready=False):
    def reply(_api, _prometheus, _database, _name, corrections, *, objects, log, **_):
        log(f"feedback: {objects} accepted")
        log(
            "simulation_result="
            + json.dumps(
                {
                    "version": version,
                    "objects": objects,
                    "corrections": corrections,
                    "alert": alert,
                    "training_ready": training_ready,
                }
            )
        )

    return reply


def environment(directory, **overrides):
    return patch.dict(
        "os.environ",
        {
            "PIAF_REVIEW_API_URL": "http://api:8000",
            "PIAF_PROMETHEUS_URL": "http://prometheus:9090",
            "PIAF_REVIEW_GITHUB_REPOSITORY": "",
            "PIAF_REVIEW_HISTORY_DB": str(Path(directory) / "history.db"),
            **overrides,
        },
    )


def open_app():
    return AppTest.from_file(str(Path(__file__).with_name("app.py")), default_timeout=15).run()


class InterfaceTests(unittest.TestCase):
    def setUp(self):
        evidence = patch("review_runs.workflow_evidence", return_value=None)
        evidence.start()
        self.addCleanup(evidence.stop)

    def test_training_button_dispatches_without_a_photo_csv_or_an_alert_replay(self):
        with (
            TemporaryDirectory() as directory,
            environment(directory, PIAF_REVIEW_GITHUB_REPOSITORY="owner/repo"),
            patch("review_runs.dispatch_training", return_value="automatic-version") as dispatch,
            patch("review_runs.test_runs", return_value={}),
            patch("simulation_jobs.start_feedback") as feedback,
        ):
            app = open_app()
            app.button[2].click().run()
            self.assertFalse(app.exception)
            dispatch.assert_called_once()
            feedback.assert_not_called()
            self.assertTrue(any("Demande acceptée" in item.value for item in app.info))

    def test_layout_keeps_the_parameters_and_simulation_actions(self):
        with TemporaryDirectory() as directory, environment(directory):
            app = open_app()
            self.assertFalse(app.exception)
            self.assertEqual(
                [b.label for b in app.button],
                ["Simuler l’activité", "Simuler les retours", "Simuler un réentraînement"],
            )
            self.assertEqual(app.number_input(key="users").value, 40)
            self.assertEqual(app.number_input(key="hours").value, 24)
            self.assertEqual(app.number_input(key="feedback-objects").value, 30)
            self.assertTrue(all(not b.proto.disabled for b in app.button))

    def test_activity_settings_and_saved_proof_survive_refresh(self):
        end = datetime(2026, 11, 23, 12, tzinfo=UTC)
        history = History("history-test", end - timedelta(hours=6), end, 43)
        proof = {
            "observed_photos": 43,
            "expected_photos": 43,
            "query": "test-query",
            "response": {"status": "success"},
        }
        with (
            TemporaryDirectory() as directory,
            environment(directory),
            patch("simulation_jobs.runner.executor.submit", side_effect=inline_submit),
            patch("history.load_demo_history", return_value=history) as load,
            patch("history.verify_history", return_value=proof) as verify,
        ):
            app = open_app()
            for key, value in {"users": 17, "hours": 6, "gap": 90}.items():
                app.number_input(key=key).set_value(value)
            app.button[0].click().run()
            self.assertFalse(app.exception)
            self.assertTrue(
                any("43 photos" in e.proto.label and e.proto.expanded for e in app.expander)
            )
            settings = load.call_args.args[0]
            self.assertEqual(
                (settings.users, settings.hours, settings.average_gap_minutes), (17, 6, 90)
            )
            self.assertTrue(callable(load.call_args.kwargs["progress"]))
            reopened = open_app()
            self.assertFalse(reopened.exception)
            self.assertTrue(any("43/43 photos retrouvées" in b.value for b in reopened.markdown))
            self.assertIn("test-query", reopened.json[0].value)
            self.assertTrue(all(not e.proto.expanded for e in reopened.expander))
            load.assert_called_once()
            verify.assert_called_once_with(history, details=True)
            link = urlsplit(reopened.get("link_button")[0].proto.url)
            self.assertEqual(parse_qs(link.query)["var-simulation"], [history.instance])

    def test_feedback_parameters_drive_the_send_and_inactive_alert_is_expected(self):
        with (
            TemporaryDirectory() as directory,
            environment(directory),
            patch("simulation_jobs.runner.executor.submit", side_effect=inline_submit),
            patch("simulation_jobs.verify", side_effect=feedback_reply()) as verify,
        ):
            app = open_app()
            app.number_input(key="feedback-corrections").set_value(5)
            app.button[1].click().run()
            self.assertFalse(app.exception)
            self.assertTrue(
                any("30 retours" in e.proto.label and e.proto.expanded for e in app.expander)
            )
            self.assertEqual(verify.call_args.args[4], 5)
            self.assertEqual(verify.call_args.kwargs["objects"], 30)
            self.assertTrue(any("30/30" in b.value for b in app.markdown))
            self.assertTrue(any("Inactive comme attendu" in b.value for b in app.markdown))
            self.assertTrue(any("Non attendu pour ce scénario" in b.value for b in app.markdown))

    def test_workflow_receipt_uses_the_matching_test_run_and_survives_refresh(self):
        run = {
            "id": 16,
            "run_attempt": 1,
            "status": "completed",
            "conclusion": "success",
            "html_url": "https://github.com/owner/repo/actions/runs/16",
        }
        proof_url = run["html_url"] + "/artifacts/42"
        with (
            TemporaryDirectory() as directory,
            environment(
                directory,
                PIAF_REVIEW_GITHUB_REPOSITORY="owner/repo",
                PIAF_REVIEW_GITHUB_TOKEN="test-read-token",
            ),
            patch("simulation_jobs.runner.executor.submit", side_effect=inline_submit),
            patch(
                "simulation_jobs.verify",
                side_effect=feedback_reply(
                    version="0.0.0-degraded", alert=True, training_ready=True
                ),
            ),
            patch(
                "review_runs.test_runs",
                return_value={
                    "P4 · test · 0.0.0-degraded": [run],
                    "P4 · cloud · 0.0.0-degraded": [
                        {**run, "html_url": "https://example.org/wrong"}
                    ],
                },
            ),
            patch(
                "review_runs.validate_workflow",
                return_value={"proof": proof_url, "publication": "success", "run": run},
            ) as validate,
        ):
            app = open_app()
            app.button[1].click().run()
            reopened = open_app()
            self.assertFalse(reopened.exception)
            self.assertTrue(any("Exécuté et vérifié" in b.value for b in reopened.markdown))
            self.assertEqual(
                [b.proto.url for b in reopened.get("link_button")][-2:],
                [run["html_url"], proof_url],
            )
            validate.assert_called_once()

    def test_invalid_correction_count_does_not_start_a_job(self):
        with (
            TemporaryDirectory() as directory,
            environment(directory),
            patch("simulation_jobs.start_feedback") as start,
        ):
            app = open_app()
            app.number_input(key="feedback-objects").set_value(5)
            app.button[1].click().run()
            start.assert_not_called()
            self.assertIn("ne peut pas dépasser", app.error[0].value)

    def test_failed_workflow_does_not_show_training_as_still_running(self):
        run = {
            "id": 18,
            "run_attempt": 1,
            "status": "completed",
            "conclusion": "failure",
            "html_url": "https://github.com/owner/repo/actions/runs/18",
        }
        with (
            TemporaryDirectory() as directory,
            environment(
                directory,
                PIAF_REVIEW_GITHUB_REPOSITORY="owner/repo",
                PIAF_REVIEW_GITHUB_TOKEN="test-read-token",
            ),
            patch("review_runs.test_runs", return_value={"P4 · test · failed-version": [run]}),
            patch(
                "review_runs.workflow_failure",
                return_value={
                    "steps": [
                        {
                            "name": "Prepare DVC",
                            "url": run["html_url"] + "/job/99#step:8:1",
                            "excerpt": "line 122: unexpected EOF while looking for matching quote",
                        }
                    ],
                    "warning": None,
                },
            ) as details,
        ):
            database = Path(directory) / "history.db"
            initialize(database)
            save_replay(
                database,
                True,
                "simulation_result="
                + json.dumps(
                    {
                        "version": "failed-version",
                        "objects": 30,
                        "corrections": 6,
                        "alert": True,
                        "training_ready": False,
                    }
                ),
            )
            app = open_app()
            self.assertFalse(app.exception)
            messages = [item.value for item in app.markdown]
            self.assertTrue(any("Non vérifié : le workflow a échoué" in m for m in messages))
            self.assertFalse(any("Préparation automatique des photos" in m for m in messages))
            snapshot = {
                "observed_version": "failed-version",
                "candidate": "0.3.2",
                "trained": True,
                "n_train_app": 30,
                "comparison": None,
                "publication": "failure",
                "served": "0.3.1",
                "retained": True,
                "proof": "https://example.org/evidence",
            }
            metrics = {
                "macro_f1": 0.8166,
                "count_mae": 0.1042,
                "size_bytes": 12066256,
                "latency_ms": 89,
            }
            snapshot["comparison"] = {
                "active": metrics,
                "candidate": {**metrics, "macro_f1": 0.8168, "latency_ms": 126},
                "checks": dict.fromkeys(metrics, True),
                "passed": True,
                "limits": {"size_bytes": 20000000, "latency_ms": 2000},
            }
            run["conclusion"] = "failure"
            with patch("review_runs.workflow_evidence", return_value=snapshot):
                app.run()
            messages = [item.value for item in app.markdown]
            self.assertTrue(any("Confirmé — candidat 0.3.2" in m for m in messages))
            self.assertTrue(any("Candidat 0.3.2 accepté" in m for m in messages))
            self.assertTrue(any("Échec — modèle actif conservé" in m for m in messages))
            self.assertTrue(any("0.3.1 · conservée" in m for m in messages))
            self.assertEqual([row["id"] for row in replays(database)], [1])
            self.assertIsNone(replays(database)[0]["verification"])
            self.assertFalse(
                next(
                    e for e in app.expander if e.proto.label == "Comparaison du candidat"
                ).proto.expanded
            )
            self.assertIn("0.8168", app.table[0].value["Candidat"].tolist())
            self.assertIn("≥ 0.8166", app.table[0].value["Condition"].tolist())
            self.assertIn("≤ 20.00", app.table[0].value["Condition"].tolist())
            snapshot["comparison"]["passed"] = False
            snapshot["comparison"]["checks"]["macro_f1"] = False
            snapshot["comparison"]["candidate"]["macro_f1"] = 0.7
            snapshot["publication"] = "skipped"
            with patch("review_runs.workflow_evidence", return_value=snapshot):
                app.run()
            messages = [item.value for item in app.markdown]
            self.assertTrue(any("Candidat 0.3.2 refusé" in m for m in messages))
            self.assertTrue(any("Non effectuée : candidat refusé" in m for m in messages))
            details.assert_not_called()
            expander = next(e for e in app.expander if e.proto.label == "Détails de l’échec")
            self.assertFalse(expander.proto.expanded)
            app.button(key="failure-1").click().run()
            details.assert_called_once()
            self.assertTrue(any("unexpected EOF" in item.value for item in app.code))
            links = app.get("link_button")
            self.assertTrue(any(link.proto.url.endswith("#step:8:1") for link in links))
            app.run()
            self.assertTrue(any("unexpected EOF" in item.value for item in app.code))
            details.assert_called_once()
            run["conclusion"] = "success"
            with patch("review_runs.validate_workflow", side_effect=ValueError("Training skipped")):
                app.run()
            messages = [item.value for item in app.markdown]
            self.assertTrue(any("Non vérifié : consulter le workflow" in m for m in messages))
            self.assertFalse(any("Préparation automatique des photos" in m for m in messages))
            for publication, passed, retained, verdict in (
                ("skipped", False, True, "VALIDÉ — candidat refusé"),
                ("success", True, False, "VALIDÉ ET PUBLIÉ"),
            ):
                snapshot["publication"] = publication
                snapshot["retained"] = retained
                snapshot["comparison"]["passed"] = passed
                snapshot["comparison"]["checks"]["macro_f1"] = passed
                snapshot["comparison"]["candidate"]["macro_f1"] = 0.8168 if passed else 0.7
                snapshot["served"] = "0.3.1" if retained else "0.3.2"
                receipt = {"run": run, "proof": snapshot["proof"], "publication": publication}
                with (
                    patch("review_runs.workflow_evidence", return_value=snapshot),
                    patch("review_runs.validate_workflow", return_value=receipt),
                    patch("run_history.save_verification"),
                ):
                    app.run()
                self.assertFalse(app.exception)
                self.assertTrue(any(verdict in item.value for item in app.success))
            self.assertEqual([row["id"] for row in replays(database)], [1])

    def test_pending_workflow_blocks_the_alert_before_sending_feedback(self):
        with (
            TemporaryDirectory() as directory,
            environment(
                directory,
                PIAF_REVIEW_GITHUB_REPOSITORY="owner/repo",
                PIAF_REVIEW_GITHUB_TOKEN="test-token",
            ),
            patch("review_runs.test_runs", return_value={"queued": [{"status": "queued"}]}),
            patch("simulation_jobs.start_feedback") as send,
        ):
            app = open_app()
            app.button[1].click().run()
            self.assertFalse(app.exception)
            send.assert_not_called()
            self.assertTrue(any("Aucun nouveau lancement" in item.value for item in app.error))

    def test_history_shows_three_then_loads_three_more_without_deleting(self):
        with TemporaryDirectory() as directory, environment(directory):
            database = Path(directory) / "history.db"
            initialize(database)
            end = datetime(2026, 12, 1, tzinfo=UTC)
            for index in range(5):
                save_activity(
                    database,
                    History(f"history-{index}", end, end, index + 1),
                    HistorySettings(),
                    {"observed_photos": index + 1},
                )
                save_replay(
                    database,
                    True,
                    "simulation_result="
                    + json.dumps(
                        {
                            "version": f"0.0.0-{index}",
                            "objects": 30,
                            "corrections": 5,
                            "alert": False,
                            "training_ready": False,
                        }
                    ),
                )
            app = open_app()
            count = lambda word: sum(word in e.proto.label for e in app.expander)
            self.assertEqual((count("photos"), count("retours")), (3, 3))
            app.button(key="load-more-activity").click().run()
            app.button(key="load-more-feedback").click().run()
            self.assertFalse(app.exception)
            self.assertEqual((count("photos"), count("retours")), (5, 5))
            self.assertEqual((len(activities(database)), len(replays(database))), (5, 5))
            reopened = open_app()
            self.assertEqual(sum("retours" in e.proto.label for e in reopened.expander), 3)

    def test_running_feedback_is_visible_and_disables_both_actions_across_refresh(self):
        entered, release = Event(), Event()
        reply = feedback_reply()

        def blocked_verify(*args, progress, **kwargs):
            progress("Vérification en cours", 70)
            entered.set()
            if not release.wait(20):
                raise RuntimeError("test release timed out")
            reply(*args, **kwargs)

        with (
            TemporaryDirectory() as directory,
            environment(directory),
            patch("simulation_jobs.verify", side_effect=blocked_verify) as verify,
        ):
            database = Path(directory) / "history.db"
            try:
                app = open_app()
                app.number_input(key="feedback-corrections").set_value(5)
                app.button[1].click().run()
                self.assertTrue(entered.wait(2))
                reopened = open_app()
                self.assertFalse(reopened.exception)
                self.assertTrue(all(b.proto.disabled for b in reopened.button))
                self.assertTrue(
                    any("En cours" in e.proto.label and e.proto.expanded for e in reopened.expander)
                )
                self.assertTrue(reopened.get("progress"))
                self.assertEqual(len(replays(database)), 1)
                verify.assert_called_once()
            finally:
                release.set()
                deadline = time.monotonic() + 3
                while replays(database)[0]["status"] == "running" and time.monotonic() < deadline:
                    time.sleep(0.01)
            finished = open_app()
            self.assertTrue(all(not b.proto.disabled for b in finished.button))
            self.assertEqual(replays(database)[0]["status"], "completed")


if __name__ == "__main__":
    unittest.main()
