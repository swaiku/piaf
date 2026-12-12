"""One background simulation at a time, independent of Streamlit page reruns."""

import logging
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

import history as history_engine
from run_history import (
    active_run,
    claim_run,
    finish_activity,
    finish_replay,
    initialize,
    recover_interrupted,
    update_activity_result,
    update_output,
    update_progress,
)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "monitoring/alerts"))
from verify_review import verify

LOGGER = logging.getLogger(__name__)


class SimulationRunner:
    def __init__(self):
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="piaf-simulation")
        self.prepared = set()
        self.lock = Lock()

    def prepare(self, database):
        database = str(Path(database).resolve())
        with self.lock:
            if database not in self.prepared:
                initialize(database)
                recover_interrupted(database)
                self.prepared.add(database)
        return database

    def active(self, database):
        return active_run(self.prepare(database))

    def start_activity(self, database, settings):
        database = self.prepare(database)
        run_id = claim_run(database, "activity", settings)
        try:
            future = self.executor.submit(self.activity, database, run_id, settings)
        except Exception as error:
            finish_activity(database, run_id, None, error=str(error))
            raise
        return run_id, future

    def activity(self, database, run_id, settings):
        history = None
        try:
            history = history_engine.load_demo_history(
                settings,
                progress=lambda stage, value: update_progress(
                    database, "activity", run_id, stage, value
                ),
            )
            update_activity_result(database, run_id, history)
            update_progress(
                database, "activity", run_id, "Relecture des métriques dans Prometheus", 90
            )
            proof = history_engine.verify_history(history, details=True)
            finish_activity(database, run_id, history, proof)
        except Exception as error:
            LOGGER.exception("Activity simulation %s failed", run_id)
            finish_activity(database, run_id, history, error=str(error))

    def start_feedback(self, database, api, prometheus, objects, corrections, training=None):
        if not 1 <= objects <= 100 or not 0 <= corrections <= objects:
            raise ValueError(
                "Le nombre de corrections doit être compris entre 0 et le nombre d’oiseaux."
            )
        database = self.prepare(database)
        run_id = claim_run(database, "feedback", {"objects": objects, "corrections": corrections})
        try:
            future = self.executor.submit(
                self.feedback, database, run_id, api, prometheus, objects, corrections, training
            )
        except Exception as error:
            finish_replay(database, run_id, False, str(error))
            raise
        return run_id, future

    def feedback(self, database, run_id, api, prometheus, objects, corrections, training):
        output = []

        def log(message, **_):
            output.append(str(message))
            update_output(database, run_id, "\n".join(output))

        try:
            name = "degraded" if objects >= 30 and corrections * 5 >= objects else "normal"
            with TemporaryDirectory() as directory:
                verify(
                    api,
                    prometheus,
                    Path(directory) / "reviews.db",
                    name,
                    corrections,
                    objects=objects,
                    training=training,
                    log=log,
                    progress=lambda stage, value: update_progress(
                        database, "feedback", run_id, stage, value
                    ),
                )
            log("PASS")
            finish_replay(database, run_id, True, "\n".join(output))
        except Exception as error:
            LOGGER.exception("Feedback simulation %s failed", run_id)
            log(f"{type(error).__name__}: {error}")
            finish_replay(database, run_id, False, "\n".join(output))


runner = SimulationRunner()
active = runner.active
start_activity = runner.start_activity
start_feedback = runner.start_feedback
