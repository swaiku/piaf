from eval_detector import report

A, B, C = [0, 0, 10, 10], [20, 20, 30, 30], [40, 40, 50, 50]


def test_report_splits_by_count_group_and_scores_the_baseline():
    images = [
        # single pigeon, found
        {"file": "solo.jpg", "true_boxes": [A], "pred_boxes": [A], "pred_scores": [0.9]},
        # flock of 3, one missed
        {
            "file": "flock.jpg",
            "true_boxes": [A, B, C],
            "pred_boxes": [A, B],
            "pred_scores": [0.9, 0.8],
        },
    ]
    out = report(images, {"solo": "1", "flock": "2-4"}, threshold=0.5)
    assert out["all"]["count_mae"] == 0.5
    assert out["count_1"]["count_exact"] == 1.0
    assert out["count_2-4"]["count_mae"] == 1.0 and out["count_2-4"]["box_recall"] == 0.6667
    # "always 1" is right on the single pigeon and 2 off on the flock
    assert out["baseline_always_1"] == {"count_mae": 1.0, "count_exact": 0.5}
