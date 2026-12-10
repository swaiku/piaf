import pandas as pd
import pytest
from choose_threshold import choose_threshold, hand_counts, sweep


def write_counts(path, rows):
    pd.DataFrame(rows, columns=["file", "count", "unsure"]).to_csv(path, index=False)
    return path


def test_hand_counts_leaves_out_unsure_photos(tmp_path):
    csv = write_counts(tmp_path / "c.csv", [("a", 2, False), ("b", None, True), ("c", 0, False)])
    assert hand_counts(["a", "b", "c"], csv) == {"a": 2, "c": 0}


@pytest.mark.parametrize("rows", [[("a", 1, False)], [("a", 1, False), ("b", None, False)]])
def test_hand_counts_stops_on_a_photo_not_counted(tmp_path, rows):
    with pytest.raises(SystemExit, match="1 photos are not counted"):
        hand_counts(["a", "b"], write_counts(tmp_path / "c.csv", rows))


def test_hand_counts_stops_without_the_file(tmp_path):
    with pytest.raises(SystemExit, match="count the photos first"):
        hand_counts(["a"], tmp_path / "none.csv")


def test_sweep_counts_the_boxes_at_or_above_the_threshold():
    rows = sweep([1, 2], [[0.9, 0.3], [0.5, 0.4]], thresholds=[0.4, 0.6])
    assert [(r["count_mae"], r["count_bias"]) for r in rows] == [(0.0, 0.0), (1.0, -1.0)]


def test_choose_threshold_prefers_lowest_error_then_exact_then_higher():
    keys = ("conf_threshold", "count_mae", "count_exact")
    values = [(0.2, 0.5, 0.6), (0.4, 0.3, 0.7), (0.5, 0.3, 0.8), (0.6, 0.3, 0.8), (0.9, 0.9, 0.2)]
    assert choose_threshold([dict(zip(keys, v)) for v in values])["conf_threshold"] == 0.6
