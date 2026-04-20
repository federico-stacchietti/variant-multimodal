import torch
from torch.types import Device


def select_device() -> Device:
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if bool(mps and mps.is_available()):
        return "mps"
    return "cpu"
