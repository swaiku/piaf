"""Verify that page reruns cannot cancel work or start a conflicting simulation."""

import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, Event
from unittest.mock import patch

from history import History, HistorySettings
from run_history import SimulationBusyError, activities, claim_run, initialize, replays
from simulation_jobs import SimulationRunner


class SimulationJobTests(unittest.TestCase):
    def test_one_transaction_wins_even_when_two_pages_submit_at_once(self):
        with TemporaryDirectory() as directory:
            database = Path(directory) / "history.db"
            initialize(database)
            barrier = Barrier(2)

            def submit(kind):
                barrier.wait(timeout=2)
                try:
                    claim_run(
                        database,
                        kind,
                        HistorySettings()
                        if kind == "activity"
                        else {"objects": 30, "corrections": 6},
                    )
                    return "started"
                except SimulationBusyError:
                    return "busy"

            with ThreadPoolExecutor(max_workers=2) as pool:
                results = list(pool.map(submit, ("activity", "feedback")))
            self.assertCountEqual(results, ["started", "busy"])
            self.assertEqual(len(activities(database)) + len(replays(database)), 1)

    def test_refresh_keeps_work_running_and_the_other_action_is_rejected(self):
        entered, release = Event(), Event()

        def slow_verify(*_, log, progress, **__):
            progress("Vérification Prometheus", 70)
            log("feedback: 30 accepted")
            entered.set()
            if not release.wait(10):
                raise RuntimeError("test release timed out")

        runner = SimulationRunner()
        try:
            with (
                TemporaryDirectory() as directory,
                patch("simulation_jobs.verify", side_effect=slow_verify),
            ):
                database = Path(directory) / "history.db"
                try:
                    run_id, future = runner.start_feedback(
                        database, "http://api", "http://prom", 30, 6
                    )
                    self.assertTrue(entered.wait(2))
                    self.assertEqual(replays(database)[0]["status"], "running")
                    self.assertEqual(runner.active(database)["id"], run_id)
                    self.assertEqual(runner.active(database)["stage"], "Vérification Prometheus")
                    with self.assertRaises(SimulationBusyError):
                        runner.start_activity(database, HistorySettings())
                    self.assertEqual(activities(database), [])
                    self.assertFalse(future.done())
                finally:
                    release.set()
                    future.result(timeout=3)
                self.assertIsNone(runner.active(database))
                self.assertEqual(replays(database)[0]["status"], "completed")
        finally:
            release.set()
            runner.executor.shutdown(wait=True)

    def test_generation_result_is_saved_before_prometheus_verification_finishes(self):
        entered, release = Event(), Event()
        history = History("history-real", datetime.now(UTC), datetime.now(UTC), 3)

        def verify(*_, **__):
            entered.set()
            if not release.wait(10):
                raise RuntimeError("test release timed out")
            return {"observed_photos": 3}

        runner = SimulationRunner()
        try:
            with (
                TemporaryDirectory() as directory,
                patch("history.load_demo_history", return_value=history),
                patch("history.verify_history", side_effect=verify),
            ):
                database = Path(directory) / "history.db"
                try:
                    _, future = runner.start_activity(database, HistorySettings())
                    self.assertTrue(entered.wait(2))
                    row = activities(database)[0]
                    self.assertIsNotNone(row["simulation"])
                    self.assertIsNone(row["verification"])
                    self.assertEqual(row["progress"], 90)
                finally:
                    release.set()
                    future.result(timeout=3)
                self.assertEqual(activities(database)[0]["status"], "completed")
        finally:
            release.set()
            runner.executor.shutdown(wait=True)

    def test_failure_is_recorded_and_releases_the_buttons(self):
        runner = SimulationRunner()
        try:
            with (
                TemporaryDirectory() as directory,
                patch(
                    "history.load_demo_history", side_effect=RuntimeError("Prometheus unavailable")
                ),
                self.assertLogs("simulation_jobs", level="ERROR"),
            ):
                database = Path(directory) / "history.db"
                _, future = runner.start_activity(database, HistorySettings())
                future.result(timeout=3)
                self.assertIsNone(runner.active(database))
                row = activities(database)[0]
                self.assertEqual(row["status"], "failed")
                self.assertEqual(row["error"], "Prometheus unavailable")
        finally:
            runner.executor.shutdown(wait=True)

    def test_server_restart_marks_abandoned_jobs_interrupted_without_erasing_them(self):
        runner = SimulationRunner()
        try:
            with TemporaryDirectory() as directory:
                database = Path(directory) / "history.db"
                initialize(database)
                claim_run(database, "feedback", {"objects": 30, "corrections": 6})
                self.assertIsNone(runner.active(database))
                row = replays(database)[0]
                self.assertEqual(row["status"], "interrupted")
                self.assertIn("redémarrage du serveur", row["output"])
        finally:
            runner.executor.shutdown(wait=True)
