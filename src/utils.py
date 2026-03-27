from __future__ import annotations

import random
import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Return CUDA if available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def moving_average(data: list[float], window: int) -> np.ndarray:
    """Compute centered-trailing moving average (no padding)."""
    if len(data) < window:
        return np.array(data, dtype=np.float32)
    kernel = np.ones(window, dtype=np.float32) / window
    return np.convolve(data, kernel, mode="valid")
