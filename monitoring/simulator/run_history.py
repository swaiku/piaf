"""Persist simulation results and verification receipts across browser sessions."""

import json
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

LEGACY_COLUMNS = {
    "replays": {"id", "finished_at", "passed", "output"},
    "activity_runs": {"id", "finished_at", "simulation", "settings", "verification", "error"},
}


def history_schema(db):
    tables = {
        row[0]
        for row in db.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        )
    }
    if tables - LEGACY_COLUMNS.keys():
        raise ValueError("Le fichier SQLite choisi n’est pas un historique du simulateur.")
    schema = {
        table: {row[1] for row in db.execute(f"PRAGMA table_info({table})")} for table in tables
    }
    if any(not LEGACY_COLUMNS[table] <= columns for table, columns in schema.items()):
        raise ValueError("Schéma d’historique incompatible : aucune modification effectuée.")
    return schema


@contextmanager
def connect(database):
    Path(database).parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(database, timeout=10)) as db, db:
        db.row_factory = sqlite3.Row
        history_schema(db)
        yield db


def initialize(database):
    with connect(database) as db:
        schema = history_schema(db)
        required = {"status", "stage", "progress", "parameters", "verification"}
        if schema and any(not required <= schema.get(table, set()) for table in LEGACY_COLUMNS):
            backup = Path(f"{database}.before-simulator-{uuid4().hex}.bak")
            try:
                with closing(sqlite3.connect(backup)) as target:
                    db.backup(target)
            except Exception:
                backup.unlink(missing_ok=True)
                raise
        db.execute("BEGIN IMMEDIATE")
        db.execute(
            "CREATE TABLE IF NOT EXISTS replays (id INTEGER PRIMARY KEY, "
            "finished_at TEXT DEFAULT CURRENT_TIMESTAMP, passed INTEGER, output TEXT)"
        )
        columns = {row["name"] for row in db.execute("PRAGMA table_info(replays)")}
        if "verification" not in columns:
            db.execute("ALTER TABLE replays ADD COLUMN verification TEXT")
        db.execute(
            "CREATE TABLE IF NOT EXISTS activity_runs (id INTEGER PRIMARY KEY, "
            "finished_at TEXT DEFAULT CURRENT_TIMESTAMP, simulation TEXT, settings TEXT, "
            "verification TEXT, error TEXT)"
        )
        for table in ("activity_runs", "replays"):
            columns = {row["name"] for row in db.execute(f"PRAGMA table_info({table})")}
            for name, definition in (
                ("status", "TEXT NOT NULL DEFAULT 'completed'"),
                ("stage", "TEXT NOT NULL DEFAULT 'Terminée'"),
                ("progress", "INTEGER NOT NULL DEFAULT 100"),
                ("parameters", "TEXT"),
            ):
                if name not in columns:
                    db.execute(f"ALTER TABLE {table} ADD COLUMN {name} {definition}")


def save_activity(database, history, settings, verification=None, error=None):
    with connect(database) as db:
        db.execute(
            "INSERT INTO activity_runs (simulation, settings, verification, error) VALUES (?, ?, ?, ?)",
            (
                json.dumps(asdict(history), default=str) if history else None,
                json.dumps(asdict(settings)),
                json.dumps(verification) if verification else None,
                error,
            ),
        )


def activities(database):
    with connect(database) as db:
        return [dict(row) for row in db.execute("SELECT * FROM activity_runs ORDER BY id DESC")]


def save_replay(database, passed, output):
    with connect(database) as db:
        db.execute("INSERT INTO replays (passed, output) VALUES (?, ?)", (passed, output))


def replays(database):
    with connect(database) as db:
        return [dict(row) for row in db.execute("SELECT * FROM replays ORDER BY id DESC")]


def save_verification(database, replay_id, verification):
    with connect(database) as db:
        db.execute(
            "UPDATE replays SET verification = ? WHERE id = ?",
            (json.dumps(verification), replay_id),
        )


class SimulationBusyError(RuntimeError):
    pass


TABLES = {"activity": "activity_runs", "feedback": "replays"}


def active_run(database):
    with connect(database) as db:
        for kind, table in TABLES.items():
            row = db.execute(
                f"SELECT id, stage, progress FROM {table} WHERE status = 'running' LIMIT 1"
            ).fetchone()
            if row:
                return {"kind": kind, **dict(row)}
    return None


def claim_run(database, kind, parameters):
    """The transaction guards both buttons, including stale pages in other browser tabs."""
    if kind not in TABLES:
        raise ValueError("Unknown simulation kind")
    with connect(database) as db:
        db.execute("BEGIN IMMEDIATE")
        if any(
            db.execute(f"SELECT 1 FROM {name} WHERE status = 'running' LIMIT 1").fetchone()
            for name in TABLES.values()
        ):
            raise SimulationBusyError("Une simulation est déjà en cours.")
        if kind == "activity":
            cursor = db.execute(
                "INSERT INTO activity_runs (settings, status, stage, progress) VALUES (?, 'running', 'Préparation', 0)",
                (json.dumps(asdict(parameters)),),
            )
        else:
            cursor = db.execute(
                "INSERT INTO replays (passed, output, parameters, status, stage, progress) "
                "VALUES (NULL, '', ?, 'running', 'Préparation', 0)",
                (json.dumps(parameters),),
            )
        return cursor.lastrowid


def update_progress(database, kind, run_id, stage, progress):
    with connect(database) as db:
        db.execute(
            f"UPDATE {TABLES[kind]} SET stage = ?, progress = ? WHERE id = ? AND status = 'running'",
            (stage, progress, run_id),
        )


def update_output(database, run_id, output):
    with connect(database) as db:
        db.execute("UPDATE replays SET output = ? WHERE id = ?", (output, run_id))


def update_activity_result(database, run_id, history):
    with connect(database) as db:
        db.execute(
            "UPDATE activity_runs SET simulation = ? WHERE id = ?",
            (json.dumps(asdict(history), default=str), run_id),
        )


def finish_activity(database, run_id, history, verification=None, error=None):
    with connect(database) as db:
        db.execute(
            "UPDATE activity_runs SET simulation = ?, verification = ?, error = ?, status = ?, "
            "stage = ?, progress = 100 WHERE id = ?",
            (
                json.dumps(asdict(history), default=str) if history else None,
                json.dumps(verification) if verification else None,
                error,
                "failed" if error else "completed",
                "Échec" if error else "Vérifiée",
                run_id,
            ),
        )


def finish_replay(database, run_id, passed, output):
    with connect(database) as db:
        db.execute(
            "UPDATE replays SET passed = ?, output = ?, status = ?, stage = ?, progress = 100 WHERE id = ?",
            (
                passed,
                output,
                "completed" if passed else "failed",
                "Vérifiés" if passed else "Échec",
                run_id,
            ),
        )


def recover_interrupted(database):
    """Called once when the single Streamlit worker starts, never on a page refresh."""
    message = "Simulation interrompue par un redémarrage du serveur."
    with connect(database) as db:
        db.execute(
            "UPDATE activity_runs SET status = 'interrupted', stage = ?, error = ? WHERE status = 'running'",
            (message, message),
        )
        db.execute(
            "UPDATE replays SET status = 'interrupted', stage = ?, passed = 0, "
            "output = output || ? WHERE status = 'running'",
            (message, "\n" + message),
        )
