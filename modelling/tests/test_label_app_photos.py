import csv
import hashlib
import json
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from label_app_photos import agreeing_boxes, reviewed_boxes, teacher_logits
from PIL import Image


def test_a_photo_is_used_only_when_the_detector_agrees_with_the_user():
    boxes, scores = [[0, 0, 1, 1], [2, 2, 3, 3], [4, 4, 5, 5]], [0.9, 0.6, 0.2]
    assert agreeing_boxes(boxes, scores, 0.5, 2) == [[0, 0, 1, 1], [2, 2, 3, 3]]
    assert agreeing_boxes(boxes, scores, 0.5, 3) == []  # the user saw a bird the detector missed
    assert agreeing_boxes(boxes, scores, 0.95, 0) == []


def test_teacher_logits_average_the_fold_probes():
    probes = {"w": np.array([[[1.0, 0.0]], [[0.0, 1.0]]]), "b": np.array([[0.0], [2.0]])}
    assert teacher_logits(np.array([[4.0, 6.0]]), probes).tolist() == [[6.0]]  # (4 + 8) / 2


def test_review_keeps_distinct_objects_and_rejects_duplicate_boxes(tmp_path):
    review = tmp_path / "app_species_review.csv"
    header = "file,xmin,ymin,xmax,ymax,label\n"
    row = "sample.jpg,0.1,0.2,0.4,0.6,wood_pigeon\n"
    other_bird = "sample.jpg,0.5,0.1,0.8,0.9,collared_dove\n"
    for rows in (row + other_bird, other_bird + row):
        review.write_text(header + rows)
        assert reviewed_boxes(review)["sample.jpg"]["label"].tolist() == [
            "wood_pigeon",
            "collared_dove",
        ]
    review.write_text(header + row + row)
    with pytest.raises(ValueError, match="duplicate box"):
        reviewed_boxes(review)


def test_resolved_feedback_joins_legacy_review_with_lineage_and_detects_conflicts(tmp_path):
    review = tmp_path / "review.csv"
    review.write_text("file,xmin,ymin,xmax,ymax,label\nsample.jpg,0.1,0.2,0.4,0.6,wood_pigeon\n")
    feedback = {
        "file": "sample.jpg",
        "xmin": 0.1,
        "ymin": 0.2,
        "xmax": 0.4,
        "ymax": 0.6,
        "label": "wood_pigeon",
        "event_id": "correction",
        "object_id": "bird",
    }
    combined = reviewed_boxes(review, [feedback])["sample.jpg"]
    assert len(combined) == 1
    assert combined.iloc[0]["event_id"] == "correction"
    with pytest.raises(ValueError, match="duplicate box"):
        reviewed_boxes(review, [dict(feedback, label="collared_dove")])


def test_reviewed_app_labels_join_feature_distillation_training_only(tmp_path, monkeypatch):
    import train_student

    monkeypatch.setattr(train_student, "APP_CROP_DIR", tmp_path)
    (tmp_path / "metadata.csv").write_text("crop,label,reviewed\nreviewed.jpg,collared_dove,True\n")
    original = pd.DataFrame(
        {
            "crop": ["valid.jpg", "test.jpg"],
            "y": [0, 1],
            "part": ["valid", "test"],
            "fold": [0, -1],
            "observer": ["inat", "inat"],
        }
    )
    combined, soft = train_student.with_app_crops(original, None)
    pd.testing.assert_frame_equal(combined.iloc[:2][original.columns], original)
    assert combined.iloc[2][["y", "part", "fold", "observer"]].tolist() == [2, "train", -1, "app"]
    assert soft is None
    # the teacher's distillation term is off for the reviewed crop only
    assert train_student.Crops(combined, None).kd.tolist() == [1.0, 1.0, 0.0]


def test_unused_reviews_are_reported_without_training_on_excluded_photos(tmp_path, monkeypatch):
    import label_app_photos
    import ultralytics

    monkeypatch.setattr(label_app_photos, "ROOT", tmp_path)
    monkeypatch.setattr(label_app_photos, "RAW_DIR", tmp_path)
    monkeypatch.setattr(label_app_photos, "OUT_DIR", tmp_path / "crops")
    monkeypatch.setattr(label_app_photos, "REVIEW_CSV", tmp_path / "review.csv")
    monkeypatch.setattr(label_app_photos, "METRICS_JSON", tmp_path / "metrics.json")
    detector = MagicMock()
    monkeypatch.setattr(ultralytics, "YOLO", detector)
    (tmp_path / "params.yaml").write_text(
        "crop_species:\n  detector: detector.pt\nlabel_app_photos:\n  min_teacher_prob: 0.8\n"
    )
    (tmp_path / "model.json").write_text('{"imgsz": 640, "conf_threshold": 0.5}')
    (tmp_path / "metadata.csv").write_text(
        "file,label_source,pigeon_count\nmoderated.jpg,moderation,0\n"
    )
    (tmp_path / "review.csv").write_text(
        "file,xmin,ymin,xmax,ymax,label\n"
        "moderated.jpg,0,0,1,1,wood_pigeon\n"
        "absent.jpg,0,0,1,1,collared_dove\n"
    )

    label_app_photos.main()

    report = json.loads((tmp_path / "metrics.json").read_text())
    assert report["reviewed_photos_unused"] == 2
    assert report["reviewed_crops_kept"] == report["crops_kept"] == 0
    assert pd.read_csv(tmp_path / "crops" / "metadata.csv").empty
    detector.return_value.predict.assert_not_called()


def test_mobile_correction_reaches_a_real_training_crop_with_its_lineage(tmp_path, monkeypatch):
    import label_app_photos
    import train_teacher
    import ultralytics
    from resolve_app_feedback import REVIEW_COLUMNS, resolve

    contracts = Path(__file__).resolve().parents[2] / "contracts/examples"
    original = json.loads((contracts / "telemetry-event.json").read_text())
    feedback = json.loads((contracts / "feedback-event.json").read_text())
    Image.new("RGB", (1920, 1080), "white").save(tmp_path / "sample.jpg")
    digest = hashlib.sha256((tmp_path / "sample.jpg").read_bytes()).hexdigest()
    inventory = [
        {
            "file": "sample.jpg",
            "label_source": "user",
            "pigeon_count": 2,
            "install_id": original["install_id"],
            "image_id": original["image_id"],
            "image_sha256": digest,
        }
    ]
    _, reviewed = resolve(
        [("feedback", feedback), ("telemetry", original)],
        tmp_path,
        inventory,
        decisions=[
            {"event_id": feedback["event_id"], "image_sha256": digest, "decision": "approved"}
        ],
    )
    with (tmp_path / "feedback_review.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, REVIEW_COLUMNS)
        writer.writeheader()
        writer.writerows(reviewed)
    pd.DataFrame(inventory).to_csv(tmp_path / "metadata.csv", index=False)
    (tmp_path / "review.csv").write_text("file,xmin,ymin,xmax,ymax,label\n")
    (tmp_path / "params.yaml").write_text(
        "crop_species:\n  detector: detector.pt\n  margin: 0.15\n  crop_size: 224\n"
        "label_app_photos:\n  min_teacher_prob: 0.8\ntrain_teacher:\n  model: unused\n"
    )
    (tmp_path / "model.json").write_text('{"imgsz": 640, "conf_threshold": 0.5}')
    probes = tmp_path / "outputs/teacher"
    probes.mkdir(parents=True)
    np.savez(probes / "probes.npz", w=np.zeros((1, 4, 1)), b=np.zeros((1, 4)))
    for key, value in {
        "ROOT": tmp_path,
        "RAW_DIR": tmp_path,
        "OUT_DIR": tmp_path / "crops",
        "REVIEW_CSV": tmp_path / "review.csv",
        "METRICS_JSON": tmp_path / "metrics.json",
    }.items():
        monkeypatch.setattr(label_app_photos, key, value)
    detector = MagicMock()
    monkeypatch.setattr(ultralytics, "YOLO", detector)
    monkeypatch.setattr(train_teacher, "features", lambda paths, *_: np.zeros((len(paths), 1)))
    label_app_photos.main()

    crops = pd.read_csv(tmp_path / "crops/metadata.csv")
    assert len(crops) == 1  # only the corrected bird, not the other bird on the same photo
    row = crops.iloc[0]
    assert row["label"] == "collared_dove" and row["reviewed"]
    assert row["event_id"] == feedback["event_id"]
    assert row["object_id"] == feedback["object_id"]
    assert row["image_sha256"] == digest
    assert row["teacher_prob"] == 0.25  # the reviewed species survives an unsure teacher
    with Image.open(tmp_path / "crops" / row["crop"]) as image:
        assert image.size == (224, 224)
    detector.return_value.predict.assert_not_called()


def test_drawn_simulator_images_are_stopped_before_loading_training_models(tmp_path, monkeypatch):
    import label_app_photos

    monkeypatch.setattr(label_app_photos, "RAW_DIR", tmp_path)
    (tmp_path / "TEST_ONLY").write_text("Drawn simulator fixtures")
    with pytest.raises(ValueError, match="cannot train the bird model"):
        label_app_photos.main()
