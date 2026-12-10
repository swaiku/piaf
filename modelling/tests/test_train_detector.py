import pytest
from train_detector import read_labels


def test_read_labels_converts_yolo_lines_to_pixel_boxes(tmp_path):
    label = tmp_path / "a.txt"
    label.write_text("0 0.250000 0.200000 0.300000 0.200000\n\n")
    assert read_labels(label, 100, 200) == [pytest.approx([10, 20, 40, 60])]
