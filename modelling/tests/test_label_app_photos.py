import numpy as np
from label_app_photos import agreeing_boxes, teacher_logits


def test_a_photo_is_used_only_when_the_detector_agrees_with_the_user():
    boxes, scores = [[0, 0, 1, 1], [2, 2, 3, 3], [4, 4, 5, 5]], [0.9, 0.6, 0.2]
    assert agreeing_boxes(boxes, scores, 0.5, 2) == [[0, 0, 1, 1], [2, 2, 3, 3]]
    assert agreeing_boxes(boxes, scores, 0.5, 3) == []  # the user saw a bird the detector missed
    assert agreeing_boxes(boxes, scores, 0.95, 0) == []


def test_teacher_logits_average_the_fold_probes():
    probes = {"w": np.array([[[1.0, 0.0]], [[0.0, 1.0]]]), "b": np.array([[0.0], [2.0]])}
    assert teacher_logits(np.array([[4.0, 6.0]]), probes).tolist() == [[6.0]]  # (4 + 8) / 2
