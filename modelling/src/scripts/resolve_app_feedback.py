"""Resolve stored mobile corrections to consented JPEGs; keep unresolved events for repair.

Reads an API SQLite snapshot without modifying it. Outputs stay in private data/raw/app/.
Image links are supplied by the photo inventory or a verified historical link CSV.
The workflow accepts user-corrected species after identity and consent checks.
The CLI also supports explicit species approvals bound to the event and JPEG SHA-256.
"""

import argparse
import csv
import hashlib
import json
import math
import sqlite3
import subprocess
from collections import defaultdict
from contextlib import closing, contextmanager, nullcontext
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
BOX_COLUMNS = ["xmin", "ymin", "xmax", "ymax"]
REVIEW_COLUMNS = [
    "file",
    *BOX_COLUMNS,
    "label",
    "event_id",
    "image_id",
    "object_id",
    "image_sha256",
]
LABELS = {
    "feral pigeon": "feral_pigeon",
    "wood pigeon": "wood_pigeon",
    "collared dove": "collared_dove",
    "other": "other",
}


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def read_events(database):
    # mode=ro never creates a missing database or changes the ingestion store.
    with closing(sqlite3.connect(Path(database).resolve().as_uri() + "?mode=ro", uri=True)) as db:
        return [
            (kind, json.loads(payload))
            for kind, payload in db.execute(
                "SELECT kind, payload FROM events WHERE kind IN ('telemetry', 'feedback')"
            )
        ]


def training_reviews(photos):
    """Recheck the JPEG at training time, including when DVC restores an older snapshot."""
    photos = Path(photos)
    path = photos / "feedback_review.csv"
    if not path.exists():
        return []
    rows = read_csv(path)
    for row in rows:
        filename = row["file"]
        if Path(filename).name != filename or "/" in filename or "\\" in filename:
            raise ValueError("Invalid feedback photo filename")
        image = photos / filename
        # A missing file can be a withdrawn consent. The current inventory filters it later.
        if (
            image.is_file()
            and hashlib.sha256(image.read_bytes()).hexdigest() != row["image_sha256"]
        ):
            raise ValueError(f"Reviewed feedback JPEG has changed: {filename}")
    return rows


def timestamp(event):
    value = datetime.fromisoformat(event["occurred_at"])
    if value.utcoffset() is None:
        raise ValueError("Correction timestamp must include a timezone")
    return value


def verify_feedback_crops(photos, crops):
    """Check that eligible corrected birds keep their identity and species in training."""
    photos, crops = Path(photos), Path(crops)
    inventory = {row["file"]: row for row in read_csv(photos / "metadata.csv")}
    expected = {}
    for row in training_reviews(photos):
        photo = inventory.get(row["file"])
        if photo and photo["label_source"] == "user" and int(photo["pigeon_count"]) > 0:
            expected[row["event_id"]] = row
    metadata = read_csv(crops / "metadata.csv")
    seen = set()
    for row in metadata:
        event_id = row.get("event_id", "")
        if not event_id:
            continue
        reviewed = expected.get(event_id)
        if (
            reviewed is None
            or event_id in seen
            or row["reviewed"].lower() not in {"true", "1"}
            or any(
                row[key] != reviewed[key]
                for key in ("file", "label", "image_id", "object_id", "image_sha256")
            )
        ):
            raise ValueError(f"Training crop differs from its reviewed correction: {event_id}")
        seen.add(event_id)
    if seen != expected.keys():
        raise ValueError("An eligible reviewed correction is missing from the training crops")
    return {
        "feedback_crops_verified": len(seen),
        "crop_metadata_sha256": hashlib.sha256((crops / "metadata.csv").read_bytes()).hexdigest(),
    }


def resolve(events, photos, inventory, links=(), decisions=(), *, accept_user_corrections=False):
    """Resolve each correction, then accept labels using the requested review policy."""
    photos = Path(photos)
    inventory = {row["file"]: row for row in inventory}
    by_image, telemetry, edits = defaultdict(list), defaultdict(list), defaultdict(list)
    for row in [*inventory.values(), *links]:
        if row.get("install_id") and row.get("image_id"):
            by_image[row["install_id"], row["image_id"]].append(row)
    approvals = {}
    for row in decisions:
        key = row["event_id"]
        if key in approvals or row["decision"] not in {"approved", "pending"}:
            raise ValueError("Duplicate event or invalid decision in feedback review")
        approvals[key] = row
    for kind, event in events:
        if kind == "telemetry":
            telemetry[event["install_id"], event["prediction_id"]].append(event)
        elif kind == "feedback":
            edits[event["install_id"], event["prediction_id"], event["object_id"]].append(event)

    resolutions, reviewed = [], []
    for group in edits.values():
        latest = max(timestamp(event) for event in group)
        latest_count = sum(timestamp(event) == latest for event in group)
        for feedback in sorted(group, key=lambda e: (timestamp(e), e["event_id"])):
            result = {"event": feedback, "status": "pending_telemetry"}
            resolutions.append(result)
            if timestamp(feedback) != latest:
                result["status"] = "superseded"
                continue
            if latest_count != 1:
                result["status"] = "ambiguous_edit"
                continue
            originals = telemetry[feedback["install_id"], feedback["prediction_id"]]
            if len(originals) != 1:
                result["status"] = "pending_telemetry" if not originals else "ambiguous_telemetry"
                continue
            original = originals[0]
            birds = [p for p in original["predictions"] if p["object_id"] == feedback["object_id"]]
            if (
                len(birds) != 1
                or any(original[k] != feedback[k] for k in ("image_id", "model_version"))
                or birds[0]["predicted_class"] != feedback["predicted_class"]
                or birds[0]["abstained"] != feedback["predicted_abstained"]
            ):
                result["status"] = "conflicting_telemetry"
                continue
            matches = by_image[feedback["install_id"], feedback["image_id"]]
            files = {r["file"] for r in matches}
            hashes = {r["image_sha256"] for r in matches if r.get("image_sha256")}
            if len(files) != 1 or len(hashes) > 1:
                result["status"] = "pending_image_link" if not files else "ambiguous_image_link"
                continue
            filename = next(iter(files))
            expected_hash = next(iter(hashes), "")
            photo = inventory.get(filename)
            if photo is None or photo["label_source"] != "user" or int(photo["pigeon_count"]) <= 0:
                result["status"] = "photo_unavailable"
                continue
            if Path(filename).name != filename or "/" in filename or "\\" in filename:
                result["status"] = "invalid_filename"
                continue
            path = photos / filename
            if not path.is_file():
                result["status"] = "photo_unavailable"
                continue
            if not expected_hash:
                result["status"] = "pending_image_checksum"
                continue
            actual_hash = hashlib.sha256(path.read_bytes()).hexdigest()
            if actual_hash != expected_hash:
                result["status"] = "image_checksum_mismatch"
                continue
            try:
                with Image.open(path) as image:
                    image.load()
                    stats = original.get("image_stats", {})
                    if (
                        stats.get("width_px") != image.width
                        or stats.get("height_px") != image.height
                        or image.getexif().get(274, 1) != 1
                    ):
                        result["status"] = "image_geometry_unverified"
                        continue
            except OSError:
                result["status"] = "invalid_image"
                continue
            box = birds[0]["bbox"]
            if (
                len(box) != 4
                or not all(math.isfinite(v) and 0 <= v <= 1 for v in box)
                or box[0] >= box[2]
                or box[1] >= box[3]
                or feedback["corrected_class"] not in LABELS
            ):
                result["status"] = "invalid_annotation"
                continue
            candidate = {
                "file": filename,
                **dict(zip(BOX_COLUMNS, box, strict=True)),
                "label": LABELS[feedback["corrected_class"]],
                "event_id": feedback["event_id"],
                "image_id": feedback["image_id"],
                "object_id": feedback["object_id"],
                "image_sha256": actual_hash,
            }
            result.update(status="ready_for_review", candidate=candidate)
            decision = approvals.get(feedback["event_id"], {})
            if accept_user_corrections and not decision:
                result["status"] = "approved"
                reviewed.append(candidate)
            elif decision.get("decision") == "approved":
                if decision.get("image_sha256") != actual_hash:
                    result["status"] = "review_checksum_mismatch"
                else:
                    result["status"] = "approved"
                    reviewed.append(candidate)

    # Two inferences of the same bird must not silently create conflicting hard targets.
    by_box = defaultdict(list)
    for row in reviewed:
        by_box[row["file"], *(row[k] for k in BOX_COLUMNS)].append(row)
    conflicts = {
        row["event_id"]
        for group in by_box.values()
        if len({r["label"] for r in group}) > 1
        for row in group
    }
    for result in resolutions:
        if result["event"]["event_id"] in conflicts:
            result["status"] = "conflicting_labels"
    reviewed = [
        min(group, key=lambda r: r["event_id"])
        for group in by_box.values()
        if group[0]["event_id"] not in conflicts
    ]
    reviewed.sort(key=lambda r: (r["file"], *(r[k] for k in BOX_COLUMNS)))
    return sorted(resolutions, key=lambda r: r["event"]["event_id"]), reviewed


@contextmanager
def api_snapshot(container):
    """Use SQLite backup inside the existing API, then read a private temporary copy."""
    python = "/app/pigeon-api/.venv/bin/python"
    backup = """
import os, sqlite3, tempfile
from contextlib import closing
from pathlib import Path
descriptor, name = tempfile.mkstemp(prefix='piaf-feedback-', suffix='.db')
os.close(descriptor)
try:
    source = Path(os.environ.get('PIAF_DB_PATH', '/app/data/events.db')).resolve()
    with closing(sqlite3.connect(source.as_uri() + '?mode=ro', uri=True)) as original:
        with closing(sqlite3.connect(name)) as snapshot:
            original.backup(snapshot)
except BaseException:
    Path(name).unlink(missing_ok=True)
    raise
print(name)
"""
    remote = subprocess.check_output(
        ["docker", "exec", container, python, "-c", backup], text=True
    ).strip()
    try:
        with TemporaryDirectory(prefix="piaf-feedback-") as temporary:
            database = Path(temporary) / "events.db"
            subprocess.run(
                ["docker", "cp", f"{container}:{remote}", str(database)],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            yield database
    finally:
        subprocess.run(
            [
                "docker",
                "exec",
                container,
                python,
                "-c",
                "from pathlib import Path; import sys; Path(sys.argv[1]).unlink()",
                remote,
            ],
            check=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--database", type=Path, help="Private API SQLite snapshot")
    source.add_argument(
        "--api-container", help="Existing API container to snapshot using SQLite backup"
    )
    parser.add_argument("--photos", type=Path, default=ROOT / "data/raw/app")
    parser.add_argument("--links", type=Path, help="Verified historical image links CSV")
    parser.add_argument("--decisions", type=Path, help="event_id,image_sha256,decision CSV")
    parser.add_argument(
        "--accept-user-corrections",
        action="store_true",
        help="Use identifiable user corrections as species labels after all identity/consent checks",
    )
    parser.add_argument(
        "--require-version", help="Fail unless a correction for this alerted model reaches training"
    )
    args = parser.parse_args()
    with (
        api_snapshot(args.api_container)
        if args.api_container
        else nullcontext(args.database) as database
    ):
        resolutions, reviewed = resolve(
            read_events(database),
            args.photos,
            read_csv(args.photos / "metadata.csv"),
            read_csv(args.links) if args.links else (),
            read_csv(args.decisions) if args.decisions else (),
            accept_user_corrections=args.accept_user_corrections,
        )
    # Replace, never append: a changed correction or withdrawn consent removes stale training rows.
    report = args.photos / "feedback_resolution.json"
    report.write_text(json.dumps(resolutions, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with (args.photos / "feedback_review.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, REVIEW_COLUMNS)
        writer.writeheader()
        writer.writerows(reviewed)
    counts = defaultdict(int)
    for row in resolutions:
        counts[row["status"]] += 1
    print(json.dumps(dict(counts), sort_keys=True))
    if args.require_version and not any(
        row["status"] == "approved" and row["event"]["model_version"] == args.require_version
        for row in resolutions
    ):
        parser.exit(
            1,
            f"No correction for model {args.require_version} could be matched to an eligible photo; see feedback_resolution.json\n",
        )


if __name__ == "__main__":
    main()
