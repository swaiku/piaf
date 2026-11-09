import pytest
from train_detector import choose_threshold, read_labels


def test_read_labels_converts_yolo_lines_to_pixel_boxes(tmp_path):
    label = tmp_path / "a.txt"
    label.write_text("0 0.250000 0.200000 0.300000 0.200000\n\n")
    assert read_labels(label, 100, 200) == [pytest.approx([10, 20, 40, 60])]


def test_choose_threshold_prefers_lowest_error_then_exact_then_higher():
    rows = [
        {"conf_threshold": 0.2, "count_mae": 0.5, "count_exact": 0.6},
        {"conf_threshold": 0.4, "count_mae": 0.3, "count_exact": 0.7},
        {"conf_threshold": 0.5, "count_mae": 0.3, "count_exact": 0.8},
        {"conf_threshold": 0.6, "count_mae": 0.3, "count_exact": 0.8},
        {"conf_threshold": 0.9, "count_mae": 0.9, "count_exact": 0.2},
    ]
    assert choose_threshold(rows)["conf_threshold"] == 0.6
