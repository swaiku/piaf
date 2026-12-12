"""Replay feedback through a test API and verify the review handoff."""

import argparse
import json
import sys
from contextlib import nullcontext
from datetime import UTC, datetime
from os import environ
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from urllib.request import Request, urlopen
from uuid import uuid4

from retraining_signal import evaluate
from review_request import alert_is_firing, check_review


def replay(api, version, disagreements, objects=30, *, log=print, progress=None):
    examples = Path(__file__).resolve().parents[2] / "contracts" / "examples"
    telemetry = json.loads(
        (examples / "telemetry-event.json").read_text(encoding="utf-8")
    )
    feedback = json.loads(
        (examples / "feedback-event.json").read_text(encoding="utf-8")
    )
    prediction = telemetry["predictions"][0]
    prediction.pop("embedding")
    batches = {"telemetry": [], "feedback": []}
    for index in range(objects):
        shared = {key: str(uuid4()) for key in ("prediction_id", "image_id")}
        shared.update(model_version=version, occurred_at=datetime.now(UTC).isoformat())
        object_id = str(uuid4())
        batches["telemetry"].append(
            dict(
                telemetry,
                **shared,
                event_id=str(uuid4()),
                pigeon_count=1,
                predictions=[dict(prediction, object_id=object_id)],
            )
        )
        batches["feedback"].append(
            dict(
                feedback,
                **shared,
                event_id=str(uuid4()),
                object_id=object_id,
                corrected_class="collared dove"
                if index < disagreements
                else "wood pigeon",
            )
        )
    for endpoint, events in batches.items():
        if progress:
            progress(
                "Envoi des prédictions"
                if endpoint == "telemetry"
                else "Envoi des corrections",
                20 if endpoint == "telemetry" else 45,
            )
        request = Request(
            f"{api.rstrip('/')}/{endpoint}",
            json.dumps({"events": events}).encode(),
            headers={
                "Content-Type": "application/json",
                "X-API-Key": environ.get("PIAF_REVIEW_API_KEY")
                or environ.get("PIAF_API_KEY", "piaf-review-test"),
            },
        )
        with urlopen(request, timeout=10) as response:
            results = json.load(response)["results"]
        if len(results) != objects or any(
            item["status"] != "accepted" for item in results
        ):
            raise RuntimeError(f"{endpoint}: expected {objects} accepted events")
        log(f"{endpoint}: {objects} accepted", flush=True)


def verify(
    api,
    prometheus,
    database,
    name,
    disagreements,
    *,
    training=None,
    objects=30,
    log=print,
    progress=None,
):
    prefix = "sim-training" if training else "review"
    version = f"0.0.0-{prefix}-{name}-{uuid4().hex}"
    if progress:
        progress("Préparation des retours", 5)
    log(f"{name} | model_version={version}", flush=True)
    if training:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "simulator"))
        from training_lot import build_lot, replay_lot, source_photos

        root, photos, review = training
        if sum(len(boxes) for _, boxes in source_photos(photos, review)) != objects:
            raise ValueError(
                f"The simulation requires exactly {objects} reviewed bird boxes"
            )
        lot = root / version
        if progress:
            progress("Préparation du lot photo revu", 10)
        build_lot(
            lot,
            version=version,
            source=photos,
            review=review,
            disagreements=disagreements,
        )
        if progress:
            progress("Envoi du lot photo et des corrections", 25)
        sent = replay_lot(lot, api)
        log(f"telemetry: {sent['telemetry']} accepted", flush=True)
        log(f"feedback: {sent['feedback']} accepted", flush=True)
    else:
        replay(api, version, disagreements, objects, log=log, progress=progress)
    if progress:
        progress("Vérification de l’alerte dans Prometheus", 70)
    firing = objects >= 30 and disagreements * 5 >= objects
    deadline = monotonic() + 60
    while True:
        try:
            signal = evaluate(prometheus, version, None)
        except ValueError as error:
            if str(error) != "Prometheus has no healthy piaf-feedback exporter":
                raise
            signal = {}
        if (
            signal.get("matched_objects") == objects
            and signal["disagreements"] == disagreements
            and signal["request_review"] == firing
            and alert_is_firing(prometheus, version) == firing
        ):
            break
        if monotonic() >= deadline:
            raise RuntimeError(f"{version}: unexpected Prometheus result: {signal}")
        sleep(1)
    if progress:
        progress("Vérification de la demande de revue", 90)
    first = check_review(prometheus, database, version)
    second = check_review(prometheus, database, version)
    expected = ("created", "already_exists") if firing else ("none", "none")
    if (first, second) != expected:
        raise RuntimeError(f"{version}: unexpected review results: {first}, {second}")
    log(
        f"disagreements={disagreements}/{objects} alert={'firing' if firing else 'inactive'} "
        f"review={first} repeat={second}",
        flush=True,
    )
    log(
        "simulation_result="
        + json.dumps(
            {
                "version": version,
                "objects": objects,
                "corrections": disagreements,
                "alert": firing,
                "training_ready": training is not None,
                "checked_at": datetime.now(UTC).isoformat(),
                "prometheus_url": prometheus,
                "observed_signal": signal,
                "review": {"first": first, "repeat": second},
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-url", default="http://127.0.0.1:18000")
    parser.add_argument("--prometheus-url", default="http://127.0.0.1:19090")
    parser.add_argument(
        "--database", type=Path, help="Keep the review for a manual decision"
    )
    parser.add_argument("--lot-root", type=Path)
    parser.add_argument("--photos", type=Path)
    parser.add_argument("--review", type=Path)
    parser.add_argument("--objects", type=int)
    parser.add_argument("--corrections", type=int)
    args = parser.parse_args()
    supplied = (args.lot_root, args.photos, args.review)
    if any(supplied) and not all(supplied):
        parser.error("--lot-root, --photos and --review must be supplied together")
    training = supplied if all(supplied) else None
    if (args.objects is None) != (args.corrections is None):
        parser.error("--objects and --corrections must be supplied together")
    if args.objects is not None and not (
        1 <= args.objects <= 100 and 0 <= args.corrections <= args.objects
    ):
        parser.error("Require 1–100 objects and 0–objects corrections")
    directory_context = nullcontext(None) if args.database else TemporaryDirectory()
    with directory_context as directory:
        database = (
            args.database if directory is None else Path(directory) / "reviews.db"
        )
        if args.objects is not None:
            name = (
                "degraded"
                if args.objects >= 30 and args.corrections * 5 >= args.objects
                else "normal"
            )
            verify(
                args.api_url,
                args.prometheus_url,
                database,
                name,
                args.corrections,
                training=training,
                objects=args.objects,
            )
        else:
            verify(
                args.api_url,
                args.prometheus_url,
                database,
                "normal",
                5,
                training=training,
            )
            verify(
                args.api_url,
                args.prometheus_url,
                database,
                "degraded",
                6,
                training=training,
            )
    if training:
        print("training_input=ready")
    print("PASS")
