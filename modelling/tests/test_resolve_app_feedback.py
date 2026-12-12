import copy
import csv
import hashlib
import json
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image
from resolve_app_feedback import api_snapshot, read_events, resolve, training_reviews

CONTRACTS = Path(__file__).resolve().parents[2] / "contracts/examples"


@pytest.fixture
def batch(tmp_path):
    original = json.loads((CONTRACTS / "telemetry-event.json").read_text())
    feedback = json.loads((CONTRACTS / "feedback-event.json").read_text())
    Image.new("RGB", (1920, 1080), "white").save(tmp_path / "sample.jpg")
    digest = hashlib.sha256((tmp_path / "sample.jpg").read_bytes()).hexdigest()
    inventory = [
        {
            "file": "sample.jpg",
            "label_source": "user",
            "pigeon_count": "2",
            "install_id": original["install_id"],
            "image_id": original["image_id"],
            "image_sha256": digest,
        }
    ]
    decision = {"event_id": feedback["event_id"], "image_sha256": digest, "decision": "approved"}
    return original, feedback, inventory, decision


def run(tmp_path, batch, **kwargs):
    original, feedback, inventory, _ = batch
    return resolve([("telemetry", original), ("feedback", feedback)], tmp_path, inventory, **kwargs)


def test_recovers_exact_bird_and_preserves_species_review(tmp_path, batch):
    report, rows = run(tmp_path, batch)
    assert not rows
    assert report[0]["status"] == "ready_for_review"
    assert report[0]["candidate"]["xmin"] == 0.1  # first bird, not the other box
    report, rows = run(tmp_path, batch, decisions=[batch[3]])
    assert report[0]["status"] == "approved"
    assert rows[0]["label"] == "collared_dove"
    assert rows[0]["object_id"] == batch[1]["object_id"]


def test_identified_user_correction_can_train_without_a_second_manual_review(tmp_path, batch):
    report, rows = run(tmp_path, batch, accept_user_corrections=True)
    assert report[0]["status"] == "approved"
    assert rows[0]["label"] == "collared_dove"
    pending = {**batch[3], "decision": "pending"}
    report, rows = run(tmp_path, batch, decisions=[pending], accept_user_corrections=True)
    assert report[0]["status"] == "ready_for_review"
    assert not rows


@pytest.mark.parametrize(
    "field,value,status",
    [
        ("image_id", "", "pending_image_link"),
        ("image_sha256", "0" * 64, "image_checksum_mismatch"),
        ("label_source", "moderation", "photo_unavailable"),
    ],
)
def test_automatic_acceptance_keeps_photo_identity_and_consent_checks(
    tmp_path, batch, field, value, status
):
    batch[2][0][field] = value
    report, rows = run(tmp_path, batch, accept_user_corrections=True)
    assert report[0]["status"] == status
    assert not rows


def test_api_snapshot_includes_uncheckpointed_wal_events_and_removes_temporary_files(
    tmp_path, monkeypatch
):
    source = tmp_path / "live.db"
    original_run = subprocess.run
    monkeypatch.setenv("PIAF_DB_PATH", str(source))

    def backup(command, **kwargs):
        result = original_run(
            [sys.executable, "-c", command[5]], capture_output=True, text=True, check=True
        )
        return result.stdout

    def docker(command, **kwargs):
        if command[1] == "cp":
            remote = command[2].split(":", 1)[1]
            shutil.copyfile(remote, command[3])
        else:
            Path(command[-1]).unlink()
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "check_output", backup)
    monkeypatch.setattr(subprocess, "run", docker)
    with sqlite3.connect(source) as writer:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("CREATE TABLE events (kind, payload)")
        writer.execute("INSERT INTO events VALUES ('feedback', '{}')")
        writer.commit()
        with api_snapshot("piaf-api") as snapshot:
            assert read_events(snapshot) == [("feedback", {})]
            saved = snapshot
        assert not saved.exists()
        assert writer.execute("SELECT count(*) FROM events").fetchone()[0] == 1


def test_pending_correction_can_be_recovered_later_without_reentering_it(tmp_path, batch):
    historical_link = batch[2][0].copy()
    del batch[2][0]["image_id"]
    report, rows = run(tmp_path, batch, decisions=[batch[3]])
    assert report[0]["status"] == "pending_image_link"
    assert report[0]["event"] == batch[1]
    report, rows = run(tmp_path, batch, links=[historical_link], decisions=[batch[3]])
    assert report[0]["status"] == "approved"
    assert len(rows) == 1


@pytest.mark.parametrize(
    "change,status",
    [
        ("other_install", "pending_image_link"),
        ("other_object", "conflicting_telemetry"),
        ("other_image", "conflicting_telemetry"),
        ("other_species", "conflicting_telemetry"),
        ("wrong_hash", "image_checksum_mismatch"),
        ("resized", "image_geometry_unverified"),
        ("no_dimensions", "image_geometry_unverified"),
        ("moderated", "photo_unavailable"),
        ("withdrawn", "photo_unavailable"),
        ("stale_review", "review_checksum_mismatch"),
    ],
)
def test_never_attaches_a_label_to_an_unverified_photo(tmp_path, batch, change, status):
    original, feedback, inventory, decision = batch
    if change == "other_install":
        inventory[0]["install_id"] = "other"
    elif change == "other_object":
        feedback["object_id"] = "other"
    elif change == "other_image":
        feedback["image_id"] = "other"
    elif change == "other_species":
        feedback["predicted_class"] = "other"
    elif change == "wrong_hash":
        inventory[0]["image_sha256"] = "0" * 64
    elif change == "resized":
        original["image_stats"]["width_px"] = 960
    elif change == "no_dimensions":
        del original["image_stats"]
    elif change == "moderated":
        inventory[0]["label_source"] = "moderation"
    elif change == "withdrawn":
        inventory.clear()
        # An old link must not restore a photo missing from the consent inventory.
        report, rows = run(
            tmp_path,
            batch,
            links=[
                {
                    "file": "sample.jpg",
                    "install_id": original["install_id"],
                    "image_id": original["image_id"],
                    "image_sha256": decision["image_sha256"],
                }
            ],
            decisions=[decision],
        )
        assert report[0]["status"] == status and not rows
        return
    else:
        decision["image_sha256"] = "0" * 64
    report, rows = run(tmp_path, batch, decisions=[decision])
    assert report[0]["status"] == status
    assert not rows


def test_two_sample_links_are_reported_as_ambiguous(tmp_path, batch):
    other = dict(batch[2][0], file="another.jpg")
    report, rows = run(tmp_path, batch, links=[other], decisions=[batch[3]])
    assert report[0]["status"] == "ambiguous_image_link" and not rows


def test_verified_historical_link_can_fill_a_missing_checksum(tmp_path, batch):
    historical = batch[2][0].copy()
    batch[2][0]["image_sha256"] = ""
    report, rows = run(tmp_path, batch, decisions=[batch[3]])
    assert report[0]["status"] == "pending_image_checksum" and not rows
    report, rows = run(tmp_path, batch, links=[historical], decisions=[batch[3]])
    assert report[0]["status"] == "approved" and len(rows) == 1


def test_new_edit_prevents_training_on_an_old_approved_species(tmp_path, batch):
    original, feedback, inventory, decision = batch
    newer = dict(
        feedback,
        event_id="new-edit",
        occurred_at="2026-11-05T10:00:00+00:00",
        corrected_class="other",
    )
    report, rows = resolve(
        [
            ("feedback", newer),
            ("feedback", feedback),
            ("telemetry", original),
        ],
        tmp_path,
        inventory,
        decisions=[decision],
    )
    assert {r["status"] for r in report} == {"superseded", "ready_for_review"}
    assert not rows
    # Equal timestamps must never be resolved by arbitrary event UUID order.
    newer["occurred_at"] = feedback["occurred_at"]
    report, rows = resolve(
        [
            ("feedback", newer),
            ("feedback", feedback),
            ("telemetry", original),
        ],
        tmp_path,
        inventory,
        decisions=[decision],
    )
    assert {r["status"] for r in report} == {"ambiguous_edit"} and not rows


def test_different_birds_on_a_group_photo_keep_their_own_labels(tmp_path, batch):
    original, feedback, inventory, decision = batch
    other = dict(
        feedback,
        event_id="other-edit",
        object_id=original["predictions"][1]["object_id"],
        predicted_class="other",
        predicted_abstained=True,
        corrected_class="wood pigeon",
    )
    _, rows = resolve(
        [
            ("feedback", other),
            ("telemetry", original),
            ("feedback", feedback),
        ],
        tmp_path,
        inventory,
        decisions=[decision, dict(decision, event_id="other-edit")],
    )
    assert {(r["xmin"], r["label"]) for r in rows} == {
        (0.1, "collared_dove"),
        (0.55, "wood_pigeon"),
    }


def test_cli_exports_private_lineage_and_replaces_stale_approvals(tmp_path, batch):
    original, feedback, inventory, decision = batch
    database = tmp_path / "events.db"
    with sqlite3.connect(database) as db:
        db.execute("CREATE TABLE events (kind, payload)")
        db.executemany(
            "INSERT INTO events VALUES (?, ?)",
            [
                ("telemetry", json.dumps(original)),
                ("feedback", json.dumps(feedback)),
            ],
        )
    for filename, rows in [("metadata.csv", inventory), ("decisions.csv", [decision])]:
        with (tmp_path / filename).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    before = database.read_bytes()
    command = [
        sys.executable,
        str(Path(__file__).parents[1] / "src/scripts/resolve_app_feedback.py"),
        "--database",
        str(database),
        "--photos",
        str(tmp_path),
    ]
    subprocess.run([*command, "--decisions", str(tmp_path / "decisions.csv")], check=True)
    assert training_reviews(tmp_path)[0]["event_id"] == feedback["event_id"]
    assert database.read_bytes() == before
    assert len(read_events(database)) == 2
    subprocess.run(command, check=True)
    assert training_reviews(tmp_path) == []
    assert json.loads((tmp_path / "feedback_resolution.json").read_text())[0]["event"] == feedback
    subprocess.run(
        [*command, "--accept-user-corrections", "--require-version", feedback["model_version"]],
        check=True,
    )
    assert training_reviews(tmp_path)[0]["event_id"] == feedback["event_id"]
    missing = subprocess.run(
        [*command, "--accept-user-corrections", "--require-version", "9.9.9"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert missing.returncode == 1
    assert "No correction for model 9.9.9" in missing.stderr


def test_changed_jpeg_fails_before_training(tmp_path, batch):
    _, rows = run(tmp_path, batch, decisions=[batch[3]])
    with (tmp_path / "feedback_review.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (tmp_path / "sample.jpg").write_bytes(b"replaced photo")
    with pytest.raises(ValueError, match="JPEG has changed"):
        training_reviews(tmp_path)


def test_conflicting_labels_on_same_box_remain_in_resolution_report(tmp_path, batch):
    original, feedback, inventory, decision = batch
    other_original = copy.deepcopy(original)
    other_original["prediction_id"] = "second-inference"
    other = dict(
        feedback, prediction_id="second-inference", event_id="other-edit", corrected_class="other"
    )
    report, rows = resolve(
        [
            ("telemetry", original),
            ("telemetry", other_original),
            ("feedback", feedback),
            ("feedback", other),
        ],
        tmp_path,
        inventory,
        decisions=[decision, dict(decision, event_id="other-edit")],
    )
    assert {r["status"] for r in report} == {"conflicting_labels"}
    assert not rows
