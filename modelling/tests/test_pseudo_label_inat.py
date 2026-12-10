from pseudo_label_inat import yolo_lines


def test_yolo_lines_normalizes_pixel_boxes():
    assert yolo_lines([[10, 20, 30, 60]], 100, 200) == ["0 0.200000 0.200000 0.200000 0.200000"]
    assert yolo_lines([], 100, 200) == []
