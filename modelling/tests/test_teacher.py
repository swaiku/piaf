import numpy as np
import torch
from train_teacher import teacher_logits


def test_train_logits_come_from_a_probe_that_never_saw_the_crop():
    # a marker feature that only crop 0 has: a probe that saw crop 0 learns a weight for it,
    # a probe that did not gives it no weight, so crop 0's logits cannot depend on it
    rng = np.random.default_rng(0)
    y = np.tile(np.arange(4), 15)
    x = np.c_[rng.normal(size=(60, 5)) + y[:, None], np.zeros(60)]
    part = np.array(["train"] * 48 + ["valid"] * 12)
    fold = np.arange(60) % 3
    marked = x.copy()
    marked[0, -1] = 10.0

    _, plain = teacher_logits(x, y, part, fold, c=1.0)
    _, leaky_if_changed = teacher_logits(marked, y, part, fold, c=1.0)
    assert np.allclose(plain[0], leaky_if_changed[0])
    # sanity check: the full-train probe does see crop 0, so the marker changes valid logits
    assert not np.allclose(plain[part == "valid"], leaky_if_changed[part == "valid"])


def test_oof_probes_give_the_logits_of_the_probe_fitted_without_the_fold():
    from train_teacher import oof_probes, probe

    rng = np.random.default_rng(1)
    y = np.tile(np.arange(4), 15)
    x = rng.normal(size=(60, 6)) + y[:, None]
    fold = np.arange(60) % 3
    ids, w, b = oof_probes(x, y, fold, c=1.0)
    for i, f in enumerate(ids):
        held = fold == f
        expected = probe(1.0).fit(x[~held], y[~held]).decision_function(x[held])
        assert np.allclose(x[held] @ w[i].T + b[i], expected, atol=1e-4)


def test_feature_distillation_keeps_the_original_probe_and_averages_for_app_crops():
    from types import SimpleNamespace

    from train_teacher import ViewTeacher

    probes = (np.array([1, 2]), [[[2.0]], [[6.0]]], [[1.0], [3.0]], [1.0])

    def dino(pixel_values):
        return SimpleNamespace(pooler_output=torch.full((len(pixel_values), 1), 2.0))

    teacher = ViewTeacher(
        dino, probes, [1, -1], "tf_efficientnet_lite0.in1k", "cpu", with_features=True
    )
    logits, features = teacher(torch.zeros(2, 3, 2, 2), torch.tensor([0, 1]))
    assert logits.tolist() == [[5.0], [10.0]]
    assert features.tolist() == [[1.0], [1.0]]
