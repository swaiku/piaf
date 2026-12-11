import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F
from eval_classifier import criteria, top_share_accuracy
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


def test_a_reviewed_crop_keeps_its_label_when_the_teacher_disagrees():
    logits, y = torch.tensor([[2.0, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0]]), torch.tensor([0, 1])
    teacher = torch.tensor([[0.0, 0.0, 5.0, 0.0], [0.0, 2.0, 0.0, 0.0]])
    cfg = {"label_smoothing": 0.1, "alpha": 0.5, "temperature": 3.0}
    hard = F.cross_entropy(logits, y, label_smoothing=0.1, reduction="none")
    # row 0 is reviewed: only its cross-entropy counts; row 1 agrees with the teacher: half of it
    expected = (hard[0] + 0.5 * hard[1]) / 2
    kd = torch.tensor([0.0, 1.0])
    assert distillation_loss(logits, y, teacher, cfg, kd) == pytest.approx(
        expected.item(), rel=1e-4
    )
    assert distillation_loss(logits, y, teacher, cfg) > distillation_loss(
        logits, y, teacher, cfg, kd
    )


def test_unreviewed_crops_keep_the_original_distillation_loss():
    logits = torch.tensor([[2.0, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0]])
    teacher = logits.flip(1)
    y = torch.tensor([0, 1])
    cfg = {"label_smoothing": 0.1, "alpha": 0.5, "temperature": 3.0}
    hard = F.cross_entropy(logits, y, label_smoothing=0.1)
    soft = F.kl_div(
        F.log_softmax(logits / 3, dim=1),
        F.softmax(teacher / 3, dim=1),
        reduction="batchmean",
    )
    expected = (0.5 * hard + 0.5 * 9 * soft).item()
    for kd in (None, torch.ones(2)):
        assert distillation_loss(logits, y, teacher, cfg, kd) == pytest.approx(expected)


def test_app_crops_join_the_train_part_only(tmp_path, monkeypatch):
    import train_student

    pd.DataFrame({"file": ["p.jpg"], "crop": ["p_0.jpg"], "label": ["wood_pigeon"]}).to_csv(
        tmp_path / "metadata.csv", index=False
    )
    np.savez(tmp_path / "logits.npz", crop=np.array(["p_0.jpg"]), logits=np.ones((1, 4)))
    monkeypatch.setattr(train_student, "APP_CROP_DIR", tmp_path)
    df = pd.DataFrame(
        {
            "file": ["a.jpg"],
            "label": ["other"],
            "taxon": ["x"],
            "observer": ["o"],
            "split": ["test"],
            "fold": [0],
            "crop": ["a.jpg"],
            "part": ["test"],
            "y": [3],
        }
    )
    out, soft = train_student.with_app_crops(df, np.zeros((1, 4)))
    assert out["part"].tolist() == ["test", "train"]
    assert out.loc[1, "y"] == 1 and out.loc[1, "crop"] == str(tmp_path / "p_0.jpg")
    assert soft.tolist() == [[0] * 4, [1] * 4]
    assert train_student.Crops(out, None).kd.tolist() == [1.0, 1.0]
