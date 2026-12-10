from export_detector import parity


def image(boxes, scores):
    return {"pred_boxes": boxes, "pred_scores": scores}


def test_parity_counts_photos_and_boxes_above_the_threshold():
    box, moved = [0, 0, 10, 10], [5, 5, 15, 15]  # IoU of the two: 25 / 175
    ref = [image([box], [0.9]), image([box, moved], [0.9, 0.2]), image([], [])]
    same = [image([box], [0.88]), image([box], [0.9]), image([], [])]
    # the 0.2 box is under the threshold, so the second photo counts one pigeon in both
    assert parity(ref, same, 0.5, 0.9) == {"same_count": 1.0, "box_agreement": 1.0}

    shifted = [image([moved], [0.9]), image([box, moved], [0.9, 0.8]), image([], [])]
    out = parity(ref, shifted, 0.5, 0.9)
    assert out["same_count"] == 2 / 3  # the second photo now counts two pigeons
    assert out["box_agreement"] == 1 / 3  # one box in common out of three (1 + 2)
