"""Expose rolling feedback counts from the existing P3 store to Prometheus."""

import json
import sqlite3
from contextlib import closing
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from sys import argv


def metrics(database):
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
        rows = db.execute("""
            WITH feedback AS (
                SELECT model_version, julianday(occurred_at) AS occurred,
                       json_extract(payload, '$.predicted_class') !=
                       json_extract(payload, '$.corrected_class') AS disagrees,
                       row_number() OVER (
                           PARTITION BY model_version, install_id, prediction_id,
                                        json_extract(payload, '$.object_id')
                           -- Offline delivery can reorder edits: use the user's action time.
                           ORDER BY julianday(occurred_at) DESC,
                                    julianday(received_at) DESC, rowid DESC
                       ) AS position
                FROM events
                WHERE kind = 'feedback' AND reconciliation = 'matched'
                  -- An event occurs before it is received, so predictions without a recent
                  -- reception cannot have an edit in the window: skip their JSON.
                  AND (install_id, prediction_id) IN (
                      SELECT install_id, prediction_id FROM events
                      WHERE kind = 'feedback'
                        AND julianday(received_at) > julianday('now', '-7 days')
                  )
                  -- CASE guarantees one malformed payload is skipped instead of failing the scrape.
                  AND CASE WHEN json_valid(payload)
                      THEN json_extract(payload, '$.predicted_abstained') END = 0
            )
            SELECT model_version, count(*) - sum(disagrees), sum(disagrees)
            FROM feedback
            WHERE position = 1
              AND occurred > julianday('now', '-7 days') AND occurred <= julianday('now')
            GROUP BY model_version
        """).fetchall()
    name = "piaf_quality_feedback_objects_7d"
    lines = [f"# TYPE {name} gauge"]
    for version, agree, disagree in rows:
        for outcome, count in (("agree", agree), ("disagree", disagree)):
            labels = f'model_version={json.dumps(version)},outcome="{outcome}"'
            lines.append(f"{name}{{{labels}}} {count}")
    return ("\n".join(lines) + "\n").encode()


def main(database, port):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/metrics":
                self.send_error(404)
                return
            try:
                body = metrics(database)
            except sqlite3.Error as error:
                self.log_error("Cannot query feedback store: %s", error)
                self.send_error(503)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4")
            self.end_headers()
            self.wfile.write(body)

    with HTTPServer(("", port), Handler) as server:
        server.serve_forever()


if __name__ == "__main__":
    main(Path(argv[1]).resolve(), int(argv[2]))
