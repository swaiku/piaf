import numpy as np
import pandas as pd
import pytest
from label_app_photos import agreeing_boxes, reviewed_boxes, teacher_logits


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


def test_reviewed_app_labels_join_feature_distillation_training_only(tmp_path, monkeypatch):
    import train_student

    monkeypatch.setattr(train_student, "APP_CROP_DIR", tmp_path)
    (tmp_path / "metadata.csv").write_text("crop,label\nreviewed.jpg,collared_dove\n")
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
    pd.testing.assert_frame_equal(combined.iloc[:2], original)
    assert combined.iloc[2][["y", "part", "fold", "observer"]].tolist() == [2, "train", -1, "app"]
    assert soft is None
