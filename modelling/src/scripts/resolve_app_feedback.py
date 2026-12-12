"""Resolve stored mobile corrections to consented JPEGs; keep unresolved events for repair.

Reads an API SQLite snapshot without modifying it. Outputs stay in private data/raw/app/.
Image links are supplied by the photo inventory or a verified historical link CSV.
Species approval is explicit and bound to both the event ID and JPEG SHA-256.
"""

import argparse
import csv
import hashlib
import json
import math
import sqlite3
from collections import defaultdict
from contextlib import closing
from datetime import datetime
from pathlib import Path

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


def resolve(events, photos, inventory, links=(), decisions=()):
    """Return every correction's resolution and the explicitly approved training rows."""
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
            if decision.get("decision") == "approved":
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, required=True, help="Private API SQLite snapshot")
    parser.add_argument("--photos", type=Path, default=ROOT / "data/raw/app")
    parser.add_argument("--links", type=Path, help="Verified historical image links CSV")
    parser.add_argument("--decisions", type=Path, help="event_id,image_sha256,decision CSV")
    args = parser.parse_args()
    resolutions, reviewed = resolve(
        read_events(args.database),
        args.photos,
        read_csv(args.photos / "metadata.csv"),
        read_csv(args.links) if args.links else (),
        read_csv(args.decisions) if args.decisions else (),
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


if __name__ == "__main__":
    main()
