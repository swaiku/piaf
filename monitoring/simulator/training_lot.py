"""Simulate the phone with actual JPEG files, linked telemetry and known reviewed targets.

Drawn fixtures exercise the data plumbing only. A reviewed real-photo lot can feed the test
training runner. Neither mode sends data or changes a running API unless explicitly replayed.
"""

import argparse
import csv
import hashlib
import json
import math
import shutil
import sqlite3
import sys
from collections import defaultdict
from contextlib import closing
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from os import environ
from pathlib import Path
from threading import Thread
from urllib.parse import parse_qs, urlsplit
from urllib.request import Request, urlopen
from uuid import NAMESPACE_URL, uuid5

from PIL import Image, ImageDraw

from engine import SPECIES, validators

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "modelling/src/scripts"))
sys.path.insert(0, str(ROOT / "pigeon-api/src"))
from resolve_app_feedback import LABELS, REVIEW_COLUMNS, read_csv, read_events, resolve

LABEL_TO_SPECIES = {label: species for species, label in LABELS.items()}
PHOTO_COLUMNS = [
    "file",
    "pigeon_count",
    "label_source",
    "created_at",
    "install_id",
    "image_id",
    "image_sha256",
]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_csv(path, columns, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, columns)
        writer.writeheader()
        writer.writerows(rows)


def source_photos(directory, review):
    """Validate all supplied human-reviewed boxes before creating any output."""
    directory = Path(directory).resolve()
    if (directory / "TEST_ONLY").exists():
        raise ValueError("Drawn fixtures cannot be supplied as reviewed real JPEGs")
    inventory_path = directory / "metadata.csv"
    inventory = None
    if inventory_path.exists():
        inventory = {}
        for row in read_csv(inventory_path):
            path = (directory / row["file"]).resolve()
            if path in inventory:
                raise ValueError("Duplicate photo in source inventory")
            inventory[path] = row
    groups = defaultdict(list)
    for row in read_csv(review):
        relative = Path(row["file"])
        path = (directory / relative).resolve()
        if relative.is_absolute() or not path.is_relative_to(directory):
            raise ValueError("Reviewed photo must stay inside the source directory")
        if inventory is not None:
            photo = inventory.get(path)
            if photo is None or photo["label_source"] != "user" or int(photo["pigeon_count"]) <= 0:
                raise ValueError(
                    f"Reviewed photo is unavailable or moderated in source inventory: {row['file']}"
                )
        box = [float(row[key]) for key in ("xmin", "ymin", "xmax", "ymax")]
        if (
            not all(math.isfinite(v) and 0 <= v <= 1 for v in box)
            or box[0] >= box[2]
            or box[1] >= box[3]
            or row["label"] not in LABEL_TO_SPECIES
        ):
            raise ValueError("Invalid reviewed species or bird box")
        groups[path].append((box, LABEL_TO_SPECIES[row["label"]]))
    if not groups:
        raise ValueError("The reviewed photo lot is empty")
    hashes = set()
    for path, boxes in groups.items():
        with Image.open(path) as image:
            image.load()
            if image.format != "JPEG" or image.getexif():
                raise ValueError("Use the reviewed upright, EXIF-free JPEG, without re-encoding it")
        if len({tuple(box) for box, _ in boxes}) != len(boxes):
            raise ValueError("Duplicate reviewed bird box")
        checksum = digest(path)
        if checksum in hashes:
            raise ValueError("The same photo appears under multiple filenames")
        hashes.add(checksum)
    return sorted(groups.items())


def build_lot(
    output, *, version, seed=42, source=None, review=None, disagreements=6, start_at=None
):
    """Make a self-contained test lot. Existing directories are never overwritten."""
    if bool(source) != bool(review):
        raise ValueError("Supply both the photo directory and its reviewed CSV")
    originals = source_photos(source, review) if source else None
    total = sum(len(boxes) for _, boxes in originals) if originals else 30
    if not 0 <= disagreements <= total:
        raise ValueError("Disagreements must fit the reviewed bird count")
    # Validate version before creating the output directory.
    from jsonschema import Draft202012Validator

    Draft202012Validator(validators()["feedback-event"].schema["$defs"]["semver"]).validate(version)
    photo_count = len(originals) if originals else 15
    start = (
        datetime.fromisoformat(start_at)
        if start_at
        else datetime.now(UTC) - timedelta(seconds=(photo_count + 1) * 10)
    )
    if start.utcoffset() is None:
        raise ValueError("Simulation start time must include a timezone")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    photos = output / "photos"
    photos.mkdir()

    def identifier(name):
        return str(uuid5(NAMESPACE_URL, f"piaf-training-simulation:{version}:{seed}:{name}"))

    install = identifier("installation")
    inventory, telemetry, feedback, decisions = [], [], [], []
    bird_index = 0
    for index in range(len(originals) if originals else 15):
        image_id, prediction_id = identifier(f"image:{index}"), identifier(f"prediction:{index}")
        filename = f"{identifier(f'sample:{index}')}.jpg"
        path = photos / filename
        if originals:
            original, boxes = originals[index]
            shutil.copyfile(original, path)
        else:
            # Colored shapes are a visible test fixture, never a source of real bird labels.
            image = Image.new("RGB", (640, 360), (235, 235, 235))
            draw = ImageDraw.Draw(image)
            draw.text((12, 12), f"PIAF TEST ONLY - {index}", fill="black")
            draw.ellipse((64, 72, 256, 288), fill=(180, 60, 40))
            draw.ellipse((352, 72, 544, 288), fill=(40, 90, 180))
            image.save(path, format="JPEG", quality=92)
            boxes = [
                ([0.1, 0.2, 0.4, 0.8], "wood pigeon"),
                ([0.55, 0.2, 0.85, 0.8], "collared dove"),
            ]
        with Image.open(path) as image:
            width, height = image.size
        checksum = digest(path)
        occurred = (start + timedelta(seconds=index * 10)).isoformat()
        predictions = []
        for position, (box, species) in enumerate(boxes):
            predicted = (
                SPECIES[(SPECIES.index(species) + 1) % len(SPECIES)]
                if bird_index < disagreements
                else species
            )
            bird = {
                "object_id": identifier(f"object:{index}:{position}"),
                "bbox": box,
                "predicted_class": predicted,
                "confidence": 0.9,
                "abstained": False,
            }
            predictions.append(bird)
            correction = {
                "schema_version": "1.0.0",
                "event_id": identifier(f"feedback:{index}:{position}"),
                "install_id": install,
                "prediction_id": prediction_id,
                "image_id": image_id,
                "object_id": bird["object_id"],
                "occurred_at": (start + timedelta(seconds=index * 10 + 5)).isoformat(),
                "model_version": version,
                "predicted_class": predicted,
                "predicted_abstained": False,
                "corrected_class": species,
            }
            validators()["feedback-event"].validate(correction)
            feedback.append(correction)
            decisions.append(
                {
                    "event_id": correction["event_id"],
                    "image_sha256": checksum,
                    "decision": "approved",
                }
            )
            bird_index += 1
        event = {
            "schema_version": "1.0.0",
            "event_id": identifier(f"telemetry:{index}"),
            "install_id": install,
            "prediction_id": prediction_id,
            "image_id": image_id,
            "occurred_at": occurred,
            "model_version": version,
            "app_version": "0.3.0",
            "platform": "android",
            "inference_time_ms": 120,
            "pigeon_count": len(predictions),
            "predictions": predictions,
            "image_stats": {"width_px": width, "height_px": height},
        }
        validators()["telemetry-event"].validate(event)
        telemetry.append(event)
        inventory.append(
            {
                "file": filename,
                "pigeon_count": len(predictions),
                "label_source": "user",
                "created_at": occurred,
                "install_id": install,
                "image_id": image_id,
                "image_sha256": checksum,
            }
        )
    write_csv(photos / "metadata.csv", PHOTO_COLUMNS, inventory)
    write_csv(output / "decisions.csv", ["event_id", "image_sha256", "decision"], decisions)
    for kind, events in (("telemetry", telemetry), ("feedback", feedback)):
        (output / f"{kind}.json").write_text(
            json.dumps({"events": events}, indent=2), encoding="utf-8"
        )
    # Use the same reconciliation code as the API, including offline feedback-first delivery.
    from fastapi.testclient import TestClient
    from pigeon_api.app import create_app

    app = create_app(db_path=output / "events.db", api_key="simulation-import")
    with TestClient(app) as client:
        for kind, events in (("feedback", feedback), ("telemetry", telemetry)):
            response = client.post(
                f"/{kind}", json={"events": events}, headers={"X-API-Key": "simulation-import"}
            )
            response.raise_for_status()
            if any(row["status"] != "accepted" for row in response.json()["results"]):
                raise ValueError("The API rejected a simulated event")
    # Export a closed, self-contained snapshot: no volatile WAL/shared-memory files in the ZIP.
    with closing(sqlite3.connect(app.state.store.path)) as db:
        db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        db.execute("PRAGMA journal_mode=DELETE")
    resolutions, approved = resolve(
        read_events(output / "events.db"), photos, inventory, accept_user_corrections=True
    )
    if len(approved) != total or any(row["status"] != "approved" for row in resolutions):
        raise ValueError("The simulator lot did not resolve every reviewed bird")
    write_csv(photos / "feedback_review.csv", REVIEW_COLUMNS, approved)
    (photos / "feedback_resolution.json").write_text(
        json.dumps(resolutions, indent=2), encoding="utf-8"
    )
    if originals is None:
        (photos / "TEST_ONLY").write_text(
            "Drawn fixtures: not bird training data.\n", encoding="utf-8"
        )
    manifest = {
        "schema_version": 1,
        "model_version": version,
        "seed": seed,
        "simulated_events": True,
        "synthetic_images": originals is None,
        "photos": len(inventory),
        "birds": total,
        "disagreements": disagreements,
        "start_at": start.isoformat(),
        "files": {
            p.relative_to(output).as_posix(): digest(p)
            for p in sorted(output.rglob("*"))
            if p.is_file()
        },
    }
    (output / "lot.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def import_photos(lot, destination, inventory):
    """Serve the simulated storage locally, then run the real Supabase photo importer."""
    import requests
    from download_app_photos import sync

    samples = [
        {
            "id": Path(row["file"]).stem,
            "dataset_path": row["file"],
            **{key: row[key] for key in PHOTO_COLUMNS if key != "file"},
        }
        for row in inventory
    ]
    files = {row["file"]: lot / "photos" / row["file"] for row in inventory}

    class Storage(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlsplit(self.path)
            if url.path == "/rest/v1/training_samples":
                query = parse_qs(url.query)
                offset, limit = int(query["offset"][0]), int(query["limit"][0])
                content = json.dumps(samples[offset : offset + limit]).encode()
                content_type = "application/json"
            elif url.path.startswith("/storage/v1/object/dataset/"):
                filename = url.path.removeprefix("/storage/v1/object/dataset/")
                if filename not in files:
                    self.send_error(404)
                    return
                content = files[filename].read_bytes()
                content_type = "image/jpeg"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def log_message(self, *_):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Storage) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            with requests.Session() as session:
                session.trust_env = False
                sync(session, f"http://127.0.0.1:{server.server_port}", destination)
        finally:
            server.shutdown()
            worker.join()


def install_lot(lot, destination, *, version, target, allow_fixtures=False):
    """Validate a simulator bundle, then install it only into a test preparation directory."""
    if target != "test":
        raise ValueError("Simulator lots are restricted to the test environment")
    lot, destination = Path(lot), Path(destination)
    manifest = json.loads((lot / "lot.json").read_text(encoding="utf-8"))
    if manifest["model_version"] != version:
        raise ValueError("Simulator lot does not match the observed model version")
    if (manifest["synthetic_images"] or (lot / "photos/TEST_ONLY").exists()) and not allow_fixtures:
        raise ValueError("Drawn fixtures cannot train the bird model; use reviewed real JPEGs")
    for name, expected in manifest["files"].items():
        path = (lot / name).resolve()
        if not path.is_relative_to(lot.resolve()) or digest(path) != expected:
            raise ValueError(f"Simulator lot file has changed: {name}")
    inventory = read_csv(lot / "photos/metadata.csv")
    for row in inventory:
        name = row["file"]
        path = (lot / "photos" / name).resolve()
        if (
            not name
            or "/" in name
            or "\\" in name
            or not path.is_relative_to((lot / "photos").resolve())
            or not path.is_file()
        ):
            raise ValueError("Inventory photo must be a file inside the lot photo directory")
    resolutions, approved = resolve(
        read_events(lot / "events.db"),
        lot / "photos",
        inventory,
        accept_user_corrections=True,
    )
    if len(approved) != manifest["birds"] or any(r["status"] != "approved" for r in resolutions):
        raise ValueError("Simulator lot has unresolved corrections")
    destination.mkdir(parents=True, exist_ok=False)
    import_photos(lot, destination, inventory)
    resolutions, approved = resolve(
        read_events(lot / "events.db"),
        destination,
        read_csv(destination / "metadata.csv"),
        accept_user_corrections=True,
    )
    if len(approved) != manifest["birds"] or any(r["status"] != "approved" for r in resolutions):
        raise ValueError("Imported simulator photos did not resolve through the mobile pipeline")
    write_csv(destination / "feedback_review.csv", REVIEW_COLUMNS, approved)
    (destination / "feedback_resolution.json").write_text(
        json.dumps(resolutions, indent=2), encoding="utf-8"
    )
    if manifest["synthetic_images"]:
        (destination / "TEST_ONLY").write_text(
            "Drawn simulator fixtures: never train the bird model.\n"
        )
    return manifest


def replay_lot(lot, api_url):
    """Send the exact linked events with the fixed test API credential; retries are idempotent."""
    lot = Path(lot)
    manifest = json.loads((lot / "lot.json").read_text(encoding="utf-8"))
    for name in ("telemetry.json", "feedback.json"):
        if digest(lot / name) != manifest["files"][name]:
            raise ValueError(f"Simulator events have changed: {name}")
    counts = {}
    for kind in ("feedback", "telemetry"):
        events = json.loads((lot / f"{kind}.json").read_text(encoding="utf-8"))["events"]
        counts[kind] = 0
        for offset in range(0, len(events), 100):
            batch = events[offset : offset + 100]
            request = Request(
                f"{api_url.rstrip('/')}/{kind}",
                json.dumps({"events": batch}).encode(),
                headers={
                    "Content-Type": "application/json",
                    "X-API-Key": environ.get("PIAF_REVIEW_API_KEY")
                    or environ.get("PIAF_API_KEY", "piaf-review-test"),
                },
            )
            with urlopen(request, timeout=15) as response:
                results = json.load(response)["results"]
            if len(results) != len(batch) or any(
                r["status"] not in {"accepted", "duplicate"} for r in results
            ):
                raise ValueError(f"Unexpected API ingestion result for {kind}")
            counts[kind] += len(results)
    return {"model_version": manifest["model_version"], **counts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build")
    build.add_argument("output", type=Path)
    build.add_argument("--version", required=True)
    build.add_argument("--seed", type=int, default=42)
    build.add_argument("--source", type=Path)
    build.add_argument("--review", type=Path)
    build.add_argument("--disagreements", type=int, default=6)
    build.add_argument("--start-at")
    install = commands.add_parser("install")
    install.add_argument("lot", type=Path)
    install.add_argument("destination", type=Path)
    install.add_argument("--version", required=True)
    install.add_argument("--target", required=True, choices=["test"])
    install.add_argument(
        "--allow-fixtures", action="store_true", help="Plumbing checks only; no training"
    )
    replay = commands.add_parser("replay")
    replay.add_argument("lot", type=Path)
    replay.add_argument("--api-url", default="http://127.0.0.1:18000")
    args = parser.parse_args()
    options = vars(args)
    command = options.pop("command")
    action = {"build": build_lot, "install": install_lot, "replay": replay_lot}[command]
    print(json.dumps(action(**options), indent=2))


if __name__ == "__main__":
    main()
