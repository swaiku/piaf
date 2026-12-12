"""Serve the API feedback metrics for deployments using a separate exporter."""

import sqlite3
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from sys import argv, path

path.insert(0, str(Path(__file__).resolve().parent / "../../pigeon-api/src"))
from pigeon_api.feedback_metrics import metrics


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
