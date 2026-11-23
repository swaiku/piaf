"""Send linked generated fixtures to the main API, in acknowledged batches."""

import json
import os
from pathlib import Path
from urllib.parse import urlparse

import requests


class SendError(Exception):
    pass


def settings():
    values = {}
    path = Path(__file__).with_name(".env")
    if path.exists():
        values = dict(
            line.split("=", 1)
            for line in path.read_text(encoding="utf-8-sig").splitlines()
            if "=" in line and not line.lstrip().startswith("#")
        )
    return (
        os.environ.get(
            "PIAF_SIMULATOR_URL",
            values.get("PIAF_SIMULATOR_URL", ""),
        ),
        os.environ.get("PIAF_SIMULATOR_KEY", values.get("PIAF_SIMULATOR_KEY", "")),
    )


def push(bundle, base_url, api_key, *, on_telemetry_accepted=None):
    parsed = urlparse(base_url)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.netloc
        or parsed.query
        or parsed.fragment
        or parsed.username
    ):
        raise SendError("Enter an HTTP(S) API URL without credentials, query or fragment")
    if parsed.scheme == "http" and parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise SendError("Remote API connections require HTTPS")
    if not api_key:
        raise SendError("The API key is missing")
    base_url = base_url.rstrip("/")
    report = {
        "telemetry": {"accepted": 0, "duplicate": 0},
        "feedback": {"accepted": 0, "duplicate": 0},
    }
    with requests.Session() as session:

        def request(method, route, payload):
            try:
                response = session.request(
                    method,
                    base_url + route,
                    json=payload,
                    headers={"X-API-Key": api_key},
                    timeout=(5, 30),
                    allow_redirects=False,
                )
                if response.status_code not in {200, 201}:
                    detail = response.text[:300]
                    raise SendError(f"{route}: HTTP {response.status_code}: {detail}")
                result = response.json()
                if not isinstance(result, dict):
                    raise SendError(f"{route}: expected a JSON object")
                return result
            except (requests.RequestException, json.JSONDecodeError) as error:
                raise SendError(f"{route}: connection failed or invalid JSON response") from error

        for kind, events in (("telemetry", bundle.telemetry), ("feedback", bundle.feedback)):
            for offset in range(0, len(events), 100):
                batch = events[offset : offset + 100]
                results = request("POST", f"/{kind}", {"events": batch}).get("results", [])
                events_by_id = {event["event_id"]: event for event in batch}
                if (
                    not isinstance(results, list)
                    or any(not isinstance(row, dict) for row in results)
                    or len(results) != len(batch)
                    or {row.get("event_id") for row in results} != events_by_id.keys()
                    or any(row.get("status") not in {"accepted", "duplicate"} for row in results)
                ):
                    raise SendError(f"The API did not acknowledge every {kind} event")
                for row in results:
                    report[kind][row["status"]] += 1
                    if kind == "telemetry" and row["status"] == "accepted" and on_telemetry_accepted:
                        on_telemetry_accepted(events_by_id[row["event_id"]])
    return report
