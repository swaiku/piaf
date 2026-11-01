"""Counting metrics for the detector.

Counts: mean error, bias, exact-count rate, rate within one pigeon.
Boxes: precision and recall, a box being correct when its overlap reaches `iou_threshold`.
Boxes are `[x0, y0, x1, y1]` in pixels.
"""

import numpy as np


def iou_matrix(a, b):
    """IoU between every box of `a` (n, 4) and every box of `b` (m, 4)."""
    a, b = np.asarray(a, dtype=float).reshape(-1, 4), np.asarray(b, dtype=float).reshape(-1, 4)
    x0 = np.maximum(a[:, None, 0], b[None, :, 0])
    y0 = np.maximum(a[:, None, 1], b[None, :, 1])
    x1 = np.minimum(a[:, None, 2], b[None, :, 2])
    y1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def match_boxes(true_boxes, pred_boxes, pred_scores, iou_threshold=0.5):
    """Greedy matching, most confident prediction first. Returns (tp, fp, fn)."""
    n_true, n_pred = len(true_boxes), len(pred_boxes)
    if n_true == 0 or n_pred == 0:
        return 0, n_pred, n_true
    iou = iou_matrix(pred_boxes, true_boxes)
    taken = np.zeros(n_true, dtype=bool)
    tp = 0
    for i in np.argsort(-np.asarray(pred_scores), kind="stable"):
        candidates = np.where(~taken, iou[i], -1.0)
        j = int(np.argmax(candidates))
        if candidates[j] >= iou_threshold:
            taken[j] = True
            tp += 1
    return tp, n_pred - tp, n_true - tp


def count_metrics(true_counts, pred_counts):
    true_counts, pred_counts = np.asarray(true_counts), np.asarray(pred_counts)
    err = pred_counts - true_counts
    return {
        "count_mae": float(np.abs(err).mean()),
        "count_bias": float(err.mean()),
        "count_exact": float((err == 0).mean()),
        "count_within_1": float((np.abs(err) <= 1).mean()),
    }


def evaluate(images, conf_threshold=0.25, iou_threshold=0.5):
    """All counting and box metrics over a list of images.

    Each image is a dict with `true_boxes`, `pred_boxes` and `pred_scores`.
    """
    true_counts, pred_counts = [], []
    tp = fp = fn = 0
    for img in images:
        scores = np.asarray(img["pred_scores"], dtype=float)
        keep = scores >= conf_threshold
        boxes = np.asarray(img["pred_boxes"], dtype=float).reshape(-1, 4)[keep]
        t, f, n = match_boxes(img["true_boxes"], boxes, scores[keep], iou_threshold)
        tp, fp, fn = tp + t, fp + f, fn + n
        true_counts.append(len(img["true_boxes"]))
        pred_counts.append(int(keep.sum()))
    return {
        **count_metrics(true_counts, pred_counts),
        "box_precision": tp / (tp + fp) if tp + fp else 0.0,
        "box_recall": tp / (tp + fn) if tp + fn else 0.0,
        "n_images": len(images),
        "n_true_boxes": int(sum(true_counts)),
    }


def evaluate_thresholds(images, thresholds=None, iou_threshold=0.5):
    """`evaluate` for each confidence threshold, to choose the one with the lowest counting error."""
    if thresholds is None:
        thresholds = np.round(np.arange(0.05, 0.96, 0.05), 2)
    return [{"conf_threshold": float(t), **evaluate(images, t, iou_threshold)} for t in thresholds]
