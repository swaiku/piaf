"""Move the two verified demo runs out of the production events table."""
import argparse
import sqlite3
from contextlib import closing
from pathlib import Path

VERSIONS = ("0.0.0-sim.3775790361", "0.0.0-sim.997713468")
FILTER = "model_version IN (?, ?)"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("--apply", action="store_true", help="Move matching rows into quarantined_events.")
    args = parser.parse_args()
    mode = "rw" if args.apply else "ro"

    with closing(sqlite3.connect(f"{args.database.resolve().as_uri()}?mode={mode}", uri=True)) as db:
        with db:
            db.execute("BEGIN IMMEDIATE" if args.apply else "BEGIN")
            for version, kind, count in db.execute(
                f"SELECT model_version, kind, count(*) FROM events WHERE {FILTER} "
                "GROUP BY model_version, kind ORDER BY model_version, kind",
                VERSIONS,
            ):
                print(version, kind, count)
            if not args.apply:
                print("Dry run complete.")
                return
            db.execute(
                "CREATE TABLE IF NOT EXISTS quarantined_events AS SELECT * FROM events WHERE 0"
            )
            copied = db.execute(
                f"INSERT INTO quarantined_events SELECT * FROM events WHERE {FILTER}", VERSIONS
            ).rowcount
            removed = db.execute(f"DELETE FROM events WHERE {FILTER}", VERSIONS).rowcount
            if copied != removed:
                raise RuntimeError("Quarantine row count differs from deletion count.")
        print(f"Quarantined {removed} events.")


if __name__ == "__main__":
    main()
