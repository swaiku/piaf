"""The device PyTorch trains on."""

import torch


def pick_device():
    """A GPU if there is one (ROCm reports an AMD GPU as `cuda`), else the CPU."""
    return "cuda" if torch.cuda.is_available() else "cpu"
