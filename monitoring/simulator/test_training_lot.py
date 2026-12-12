"""Exercise simulator JPEGs through the actual API, exporter and training resolver."""

import json
import sqlite3
import sys
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

from training_lot import (
    build_lot,
    digest,
    install_lot,
    read_csv,
    read_events,
    resolve,
    source_photos,
)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "monitoring/alerts"))
from feedback_exporter import metrics
from pigeon_api.app import create_app


class TrainingLotTests(unittest.TestCase):
    def test_lot_uses_the_real_photo_importer_and_retains_feedback_identity(self):
        from download_app_photos import sync

        with TemporaryDirectory() as directory:
            root = Path(directory)
            version = "0.0.0-sim-training-import"
            build_lot(root / "lot", version=version)
            with patch("download_app_photos.sync", wraps=sync) as importer:
                install_lot(
                    root / "lot",
                    root / "imported",
                    version=version,
                    target="test",
                    allow_fixtures=True,
                )
            importer.assert_called_once()
            original = read_csv(root / "lot/photos/metadata.csv")
            imported = read_csv(root / "imported/metadata.csv")
            self.assertEqual(original, imported)
            for row in imported:
                self.assertEqual(digest(root / "imported" / row["file"]), row["image_sha256"])
            self.assertEqual(
                read_csv(root / "lot/photos/feedback_review.csv"),
                read_csv(root / "imported/feedback_review.csv"),
            )

    def test_training_proof_rejects_a_wrong_species_or_wrong_bird_even_with_the_same_count(self):
        from resolve_app_feedback import verify_feedback_crops

        from training_lot import write_csv

        with TemporaryDirectory() as directory:
            root = Path(directory)
            version = "0.0.0-sim-training-crop-proof"
            build_lot(root / "lot", version=version)
            photos = root / "lot/photos"
            crops = root / "crops"
            crops.mkdir()
            reviewed = read_csv(photos / "feedback_review.csv")
            rows = [
                {**row, "reviewed": "True", "crop": f"{index}.jpg"}
                for index, row in enumerate(reviewed)
            ]
            columns = list(rows[0])
            write_csv(crops / "metadata.csv", columns, rows)
            self.assertEqual(verify_feedback_crops(photos, crops)["feedback_crops_verified"], 30)
            for key, value in (
                ("label", "other"),
                ("object_id", "another-bird"),
                ("image_id", "another-photo"),
                ("reviewed", "False"),
            ):
                with self.subTest(field=key):
                    changed = [{**rows[0], key: value}, *rows[1:]]
                    write_csv(crops / "metadata.csv", columns, changed)
                    with self.assertRaisesRegex(ValueError, "differs from its reviewed correction"):
                        verify_feedback_crops(photos, crops)
            write_csv(crops / "metadata.csv", columns, rows[1:])
            with self.assertRaisesRegex(ValueError, "missing from the training crops"):
                verify_feedback_crops(photos, crops)

    def test_source_inventory_controls_which_reviewed_photos_can_enter_a_lot(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            source.mkdir()
            Image.new("RGB", (320, 240), "green").save(source / "reviewed.jpg")
            review = root / "review.csv"
            review.write_text(
                "file,xmin,ymin,xmax,ymax,label\nreviewed.jpg,0.1,0.2,0.4,0.8,wood_pigeon\n"
            )
            header = "file,pigeon_count,label_source,created_at\n"
            for name, row in (
                ("moderated", "reviewed.jpg,0,moderation,\n"),
                ("moderated_positive_count", "reviewed.jpg,1,moderation,\n"),
                ("zero_count", "reviewed.jpg,0,user,\n"),
                ("withdrawn", ""),
            ):
                with self.subTest(source=name):
                    (source / "metadata.csv").write_text(header + row)
                    with self.assertRaisesRegex(ValueError, "unavailable or moderated"):
                        build_lot(
                            root / name,
                            version="0.0.0-sim-training-review",
                            source=source,
                            review=review,
                            disagreements=0,
                        )
                    self.assertFalse((root / name).exists())
            (source / "metadata.csv").write_text(header + "reviewed.jpg,1,user,\n")
            result = build_lot(
                root / "allowed",
                version="0.0.0-sim-training-review",
                source=source,
                review=review,
                disagreements=0,
            )
            install_lot(
                root / "allowed", root / "ready", version=result["model_version"], target="test"
            )
            self.assertEqual(result["birds"], 1)
            installed = read_csv(root / "ready/metadata.csv")[0]
            self.assertEqual(installed["image_sha256"], digest(source / "reviewed.jpg"))

    def test_inventory_cannot_copy_files_outside_the_destination(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            lot = root / "lot"
            manifest = build_lot(lot, version="0.0.0-sim-training-test")
            inventory = lot / "photos/metadata.csv"
            inventory.write_text(inventory.read_text() + "../outside.jpg,,,,,,,,\n")
            manifest["files"]["photos/metadata.csv"] = digest(inventory)
            (lot / "lot.json").write_text(json.dumps(manifest))
            outside = root / "outside.jpg"
            outside.write_bytes(b"keep")
            with self.assertRaisesRegex(ValueError, "Inventory photo"):
                install_lot(
                    lot,
                    root / "out",
                    version=manifest["model_version"],
                    target="test",
                    allow_fixtures=True,
                )
            self.assertFalse((root / "out").exists())
            self.assertEqual(outside.read_bytes(), b"keep")

    def test_fixture_source_cannot_lose_its_test_only_marker(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "TEST_ONLY").touch()
            with self.assertRaisesRegex(ValueError, "Drawn fixtures"):
                source_photos(root, root / "unused.csv")

    def test_simulated_phone_reaches_real_api_metrics_and_resolved_bird_boxes(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            lot = root / "lot"
            manifest = build_lot(lot, version="0.0.0-sim-training-test")
            self.assertEqual((manifest["photos"], manifest["birds"]), (15, 30))
            self.assertFalse(any(name.endswith(("-wal", "-shm")) for name in manifest["files"]))
            database = root / "api.db"
            app = create_app(db_path=database, api_key="piaf-review-test")
            with TestClient(app) as client:
                for kind in ("feedback", "telemetry", "feedback"):
                    payload = json.loads((lot / f"{kind}.json").read_text())
                    response = client.post(
                        f"/{kind}", json=payload, headers={"X-API-Key": "piaf-review-test"}
                    )
                    self.assertEqual(response.status_code, 200)
                    self.assertTrue(
                        all(
                            r["status"] in {"accepted", "duplicate"}
                            for r in response.json()["results"]
                        )
                    )
            with closing(sqlite3.connect(database)) as db:
                self.assertEqual(db.execute("SELECT count(*) FROM events").fetchone()[0], 45)
                self.assertEqual(
                    db.execute(
                        "SELECT count(*) FROM events WHERE kind='feedback' AND reconciliation='matched'"
                    ).fetchone()[0],
                    30,
                )
            exported = metrics(database.resolve()).decode()
            self.assertIn('outcome="disagree"} 6', exported)
            self.assertIn('outcome="agree"} 24', exported)
            report, rows = resolve(
                read_events(database),
                lot / "photos",
                read_csv(lot / "photos/metadata.csv"),
                decisions=read_csv(lot / "decisions.csv"),
            )
            self.assertEqual(len(rows), 30)
            self.assertTrue(all(r["status"] == "approved" for r in report))
            for row in rows:
                self.assertEqual(
                    row["label"], "wood_pigeon" if row["xmin"] == 0.1 else "collared_dove"
                )
            self.assertEqual(len({r["object_id"] for r in rows}), 30)

    def test_fixture_install_requires_an_explicit_plumbing_check(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            lot = root / "lot"
            build_lot(lot, version="0.0.0-sim-training-test")
            with self.assertRaisesRegex(ValueError, "cannot train"):
                install_lot(lot, root / "train", version="0.0.0-sim-training-test", target="test")
            install_lot(
                lot,
                root / "plumbing",
                version="0.0.0-sim-training-test",
                target="test",
                allow_fixtures=True,
            )
            self.assertTrue((root / "plumbing/TEST_ONLY").is_file())

    def test_no_lot_can_be_installed_to_cloud_or_under_another_alert_version(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            build_lot(root / "lot", version="0.0.0-sim-training-test")
            for version, target, error in [
                ("0.0.0-sim-training-test", "cloud", "test environment"),
                ("0.0.0-other", "test", "observed model version"),
            ]:
                with self.subTest(target=target), self.assertRaisesRegex(ValueError, error):
                    install_lot(
                        root / "lot",
                        root / "out",
                        version=version,
                        target=target,
                        allow_fixtures=True,
                    )
            self.assertFalse((root / "out").exists())

    def test_a_changed_jpeg_is_detected_before_it_reaches_training(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            build_lot(root / "lot", version="0.0.0-sim-training-test")
            next((root / "lot/photos").glob("*.jpg")).write_bytes(b"replaced image")
            with self.assertRaisesRegex(ValueError, "file has changed"):
                install_lot(
                    root / "lot",
                    root / "out",
                    version="0.0.0-sim-training-test",
                    target="test",
                    allow_fixtures=True,
                )
            self.assertFalse((root / "out").exists())

    def test_human_reviewed_photos_supply_the_targets_without_redrawing_or_reencoding(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            source.mkdir()
            Image.new("RGB", (320, 240), "green").save(source / "reviewed.jpg")
            review = root / "review.csv"
            review.write_text(
                "file,xmin,ymin,xmax,ymax,label\n"
                "reviewed.jpg,0.1,0.2,0.4,0.8,feral_pigeon\n"
                "reviewed.jpg,0.55,0.2,0.85,0.8,other\n"
            )
            result = build_lot(
                root / "lot",
                version="0.0.0-sim-training-real",
                source=source,
                review=review,
                disagreements=1,
            )
            self.assertFalse(result["synthetic_images"])
            self.assertEqual(result["birds"], 2)
            install_lot(
                root / "lot", root / "ready", version=result["model_version"], target="test"
            )
            metadata = read_csv(root / "ready/metadata.csv")
            self.assertEqual(
                (root / "ready" / metadata[0]["file"]).read_bytes(),
                (source / "reviewed.jpg").read_bytes(),
            )
            self.assertEqual(
                {r["label"] for r in read_csv(root / "ready/feedback_review.csv")},
                {"feral_pigeon", "other"},
            )
            self.assertFalse((root / "ready/TEST_ONLY").exists())

    def test_review_paths_cannot_escape_the_photo_directory(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            review = root / "review.csv"
            review.write_text("file,xmin,ymin,xmax,ymax,label\n../outside.jpg,0,0,1,1,other\n")
            with self.assertRaisesRegex(ValueError, "inside the source"):
                source_photos(root, review)

    def test_seed_and_fixed_time_reproduce_the_mobile_events_and_jpegs(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("one", "two"):
                build_lot(
                    root / name,
                    version="0.0.0-sim-training-test",
                    seed=99,
                    start_at="2026-12-01T00:00:00+00:00",
                )
            for filename in ("telemetry.json", "feedback.json", "decisions.csv"):
                self.assertEqual(
                    (root / "one" / filename).read_bytes(), (root / "two" / filename).read_bytes()
                )
            first = json.loads((root / "one/lot.json").read_text())
            second = json.loads((root / "two/lot.json").read_text())
            self.assertEqual(
                {k: v for k, v in first["files"].items() if k.endswith(".jpg")},
                {k: v for k, v in second["files"].items() if k.endswith(".jpg")},
            )


if __name__ == "__main__":
    unittest.main()
