import numpy as np
import pytest
import torch
import torch.nn.functional as F
from crop_species import square_crop
from eval_classifier import criteria, top_share_accuracy
from PIL import Image
from train_student import distillation_loss


def test_top_share_accuracy_keeps_the_most_confident_photos():
    # the least confident photo (0.4) is the only wrong one
    probs = np.array([[0.9, 0.1], [0.8, 0.2], [0.7, 0.3], [0.6, 0.4], [0.4, 0.6]])
    y = np.array([0, 0, 0, 0, 0])
    assert top_share_accuracy(probs, y, share=0.8) == 1.0
    assert top_share_accuracy(probs, y, share=1.0) == pytest.approx(0.8)


def test_criteria_follow_the_roadmap_thresholds():
    def report(top80, f1):
        return {"test": {"top80_accuracy": top80, "macro_f1": f1}}

    ok = criteria(
        {"teacher": report(1.0, 0.9), "baseline": report(0.8, 0.70), "distill": report(0.9, 0.73)}
    )
    assert ok["top80_ratio_ok"] and ok["top80_ratio_stretch_ok"]
    assert ok["f1_gain_over_student_alone"] == pytest.approx(0.03) and ok["f1_gain_ok"]

    short = criteria(
        {"teacher": report(1.0, 0.9), "baseline": report(0.8, 0.70), "distill": report(0.84, 0.71)}
    )
    assert not short["top80_ratio_ok"] and not short["f1_gain_ok"]


def test_square_crop_adds_a_margin_and_fills_outside_the_photo_with_black():
    white = Image.new("RGB", (100, 100), "white")
    centred = square_crop(white, [40, 40, 60, 60], margin=0.15, size=224)
    assert centred.size == (224, 224)
    assert centred.getpixel((112, 112)) == (255, 255, 255)
    corner = square_crop(white, [0, 0, 20, 20], margin=0.15, size=224)
    assert corner.getpixel((0, 0)) == (0, 0, 0)  # the square starts outside the photo


def test_distillation_loss_is_cross_entropy_without_alpha_and_zero_soft_term_when_equal():
    logits, y = torch.tensor([[2.0, 0.0, 0.0, 0.0]]), torch.tensor([0])
    plain = {"label_smoothing": 0.1}
    assert distillation_loss(logits, y, logits, plain) == pytest.approx(
        F.cross_entropy(logits, y, label_smoothing=0.1).item()
    )
    # same logits for student and teacher: the KL term is 0, so only (1 - alpha) of the hard term is left
    mixed = {"label_smoothing": 0.1, "alpha": 0.5, "temperature": 3.0}
    assert distillation_loss(logits, y, logits, mixed) == pytest.approx(
        0.5 * F.cross_entropy(logits, y, label_smoothing=0.1).item(), rel=1e-4
    )
