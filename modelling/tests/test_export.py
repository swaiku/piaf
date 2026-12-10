import numpy as np
import torch
from export_student import Exported, parity, passes

LIMITS = {"same_class_min": 0.99, "max_prob_diff": 0.02, "max_accuracy_drop": 0.02}


def test_exported_model_takes_pixels_in_0_1_and_returns_probabilities():
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3 * 4 * 4, 4))
    mean, std = (0.5, 0.4, 0.3), (0.2, 0.25, 0.3)
    x = torch.rand(2, 3, 4, 4)
    norm = (x - torch.tensor(mean).view(1, 3, 1, 1)) / torch.tensor(std).view(1, 3, 1, 1)
    out = Exported(net, mean, std)(x)
    assert torch.allclose(out, net(norm).softmax(-1))
    assert torch.allclose(out.sum(1), torch.ones(2))


def test_parity_limits_follow_the_contract():
    y = np.array([0, 1, 2, 3])
    ref = np.eye(4) * 0.9 + 0.025
    ref_scores = {"accuracy": 1.0}
    close = parity(ref, ref + 0.01, y)
    assert close["same_class"] == 1.0 and passes("float32", close, ref_scores, LIMITS)

    far = parity(ref, ref + np.array([0.05, 0, 0, 0]), y)  # same classes, but a gap of 0.05
    assert not passes("float16", far, ref_scores, LIMITS)
    assert passes("int8_weights", far, ref_scores, LIMITS)  # the gap limit is for float models only

    flipped = ref.copy()
    flipped[0] = [0.1, 0.8, 0.05, 0.05]  # one crop of four changes class
    assert not passes("int8_weights", parity(ref, flipped, y), ref_scores, LIMITS)
