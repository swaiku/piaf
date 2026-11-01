import pytest

from metrics.counting import count_metrics, evaluate, evaluate_thresholds, iou_matrix, match_boxes

A = [0, 0, 10, 10]
B = [20, 20, 30, 30]


def test_iou():
    iou = iou_matrix([A, [5, 0, 15, 10]], [A, B])
    assert iou[0, 0] == pytest.approx(1.0)
    assert iou[0, 1] == 0.0
    assert iou[1, 0] == pytest.approx(50 / 150)  # half overlap: 50 / (100 + 100 - 50)


def test_match_boxes_counts_hits_misses_and_false_alarms():
    # one good box, one far away (false alarm), and B is missed
    assert match_boxes([A, B], [[1, 1, 10, 10], [50, 50, 60, 60]], [0.9, 0.8]) == (1, 1, 1)


def test_one_true_box_matches_only_once():
    # two predictions on the same pigeon: the second is a false alarm
    assert match_boxes([A], [A, [0, 0, 10, 9]], [0.6, 0.9]) == (1, 1, 0)


def test_empty_images():
    assert match_boxes([], [A], [0.9]) == (0, 1, 0)
    assert match_boxes([A], [], []) == (0, 0, 1)


def test_count_metrics():
    m = count_metrics(true_counts=[2, 3, 0, 5], pred_counts=[2, 4, 0, 2])
    assert m["count_mae"] == pytest.approx(1.0)  # errors 0, 1, 0, 3
    assert m["count_bias"] == pytest.approx(-0.5)
    assert m["count_exact"] == pytest.approx(0.5)
    assert m["count_within_1"] == pytest.approx(0.75)


def test_right_count_with_wrong_boxes_shows_in_precision_and_recall():
    # count is right (1 = 1) but the box is in the wrong place
    images = [{"true_boxes": [A], "pred_boxes": [B], "pred_scores": [0.9]}]
    m = evaluate(images)
    assert m["count_exact"] == 1.0
    assert m["box_precision"] == 0.0 and m["box_recall"] == 0.0


def test_confidence_threshold_drops_weak_boxes():
    images = [
        {
            "true_boxes": [A, B],
            "pred_boxes": [A, B, [50, 50, 60, 60]],
            "pred_scores": [0.9, 0.8, 0.1],
        },
        {"true_boxes": [], "pred_boxes": [A], "pred_scores": [0.2]},
    ]
    m = evaluate(images, conf_threshold=0.5)
    assert m["count_mae"] == 0.0
    assert m["box_precision"] == 1.0 and m["box_recall"] == 1.0
    assert m["n_images"] == 2 and m["n_true_boxes"] == 2

    loose = evaluate(images, conf_threshold=0.05)
    assert loose["count_mae"] == pytest.approx(1.0)  # one extra pigeon on each image
    assert loose["count_bias"] == pytest.approx(1.0)


def test_evaluate_thresholds_finds_the_best_one():
    images = [
        {
            "true_boxes": [A, B],
            "pred_boxes": [A, B, [50, 50, 60, 60]],
            "pred_scores": [0.9, 0.8, 0.1],
        }
    ]
    rows = evaluate_thresholds(images, thresholds=[0.05, 0.5, 0.95])
    best = min(rows, key=lambda r: r["count_mae"])
    assert best["conf_threshold"] == 0.5
    assert [r["count_mae"] for r in rows] == [1.0, 0.0, 2.0]
