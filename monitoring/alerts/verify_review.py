"""Replay feedback through a test API and verify the review handoff."""

import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from urllib.request import Request, urlopen
from uuid import uuid4

from retraining_signal import evaluate
from review_request import alert_is_firing, check_review


def replay(api, version, disagreements):
    examples = Path(__file__).resolve().parents[2] / "contracts" / "examples"
    telemetry = json.loads((examples / "telemetry-event.json").read_text(encoding="utf-8"))
    feedback = json.loads((examples / "feedback-event.json").read_text(encoding="utf-8"))
    prediction = telemetry["predictions"][0]
    prediction.pop("embedding")
    batches = {"telemetry": [], "feedback": []}
    for index in range(30):
        shared = {key: str(uuid4()) for key in ("prediction_id", "image_id")}
        shared.update(model_version=version, occurred_at=datetime.now(timezone.utc).isoformat())
        object_id = str(uuid4())
        batches["telemetry"].append(dict(
            telemetry, **shared, event_id=str(uuid4()), pigeon_count=1,
            predictions=[dict(prediction, object_id=object_id)],
        ))
        batches["feedback"].append(dict(
            feedback, **shared, event_id=str(uuid4()), object_id=object_id,
            corrected_class="collared dove" if index < disagreements else "wood pigeon",
        ))
    for endpoint, events in batches.items():
        request = Request(
            f"{api.rstrip('/')}/{endpoint}", json.dumps({"events": events}).encode(),
            headers={"Content-Type": "application/json", "X-API-Key": "piaf-review-test"},
        )
        with urlopen(request, timeout=10) as response:
            results = json.load(response)["results"]
        if len(results) != 30 or any(item["status"] != "accepted" for item in results):
            raise RuntimeError(f"{endpoint}: expected 30 accepted events")
        print(f"{endpoint}: 30 accepted", flush=True)


def verify(api, prometheus, database, name, disagreements):
    version = f"0.0.0-review-{name}-{uuid4().hex}"
    print(f"{name} | model_version={version}", flush=True)
    replay(api, version, disagreements)
    firing = name == "degraded"
    deadline = monotonic() + 60
    while True:
        try:
            signal = evaluate(prometheus, version, None)
        except ValueError as error:
            if str(error) != "Prometheus has no healthy piaf-feedback exporter":
                raise
            signal = {}
        if (
            signal.get("matched_objects") == 30
            and signal["disagreements"] == disagreements
            and signal["request_review"] == firing
            and alert_is_firing(prometheus, version) == firing
        ):
            break
        if monotonic() >= deadline:
            raise RuntimeError(f"{version}: unexpected Prometheus result: {signal}")
        sleep(1)
    first = check_review(prometheus, database, version)
    second = check_review(prometheus, database, version)
    expected = ("created", "already_exists") if firing else ("none", "none")
    if (first, second) != expected:
        raise RuntimeError(f"{version}: unexpected review results: {first}, {second}")
    print(f"disagreements={disagreements}/30 alert={'firing' if firing else 'inactive'} "
          f"review={first} repeat={second}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-url", default="http://127.0.0.1:18000")
    parser.add_argument("--prometheus-url", default="http://127.0.0.1:19090")
    parser.add_argument("--database", type=Path, help="Keep the review for a manual decision")
    args = parser.parse_args()
    directory_context = nullcontext(None) if args.database else TemporaryDirectory()
    with directory_context as directory:
        database = args.database if directory is None else Path(directory) / "reviews.db"
        verify(args.api_url, args.prometheus_url, database, "normal", 5)
        verify(args.api_url, args.prometheus_url, database, "degraded", 6)
    print("PASS")
