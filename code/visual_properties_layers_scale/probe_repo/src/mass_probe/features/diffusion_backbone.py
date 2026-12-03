"""Shared timestep, feature-key, and image conversion utilities for frozen diffusion backbones."""
from __future__ import annotations

import math

import numpy as np
import torch

MASS_TIMESTEPS = (0, 50, 100, 200, 400)
MATERIAL_TIMESTEPS = (50, 100, 200)
NOISE_SEEDS = (1000, 1001, 1002, 1003)
EMPTY_PROMPT = ""


def layer_key(position: str, t: int) -> str:
    """Store layer name for ``(position, timestep)``: ``"up1_t50"`` / ``"L14_t0"``."""
    return f"{position}_t{int(t)}"


def parse_layer_key(key: str) -> tuple[str, int]:
    """Inverse of :func:`layer_key`."""
    pos, _, t = key.rpartition("_t")
    if not pos or not t.isdigit():
        raise ValueError(f"not a diffusion layer key: {key!r}")
    return pos, int(t)


def psnr(a: torch.Tensor, b: torch.Tensor, data_range: float = 2.0) -> float:
    """PSNR (dB) between two images in ``[-1, 1]`` (``data_range = 2``)."""
    mse = float(torch.mean((a.float() - b.float()) ** 2).item())
    if mse <= 0:
        return float("inf")
    return 10.0 * math.log10(data_range**2 / mse)


def to_m11(rgb01: np.ndarray) -> torch.Tensor:
    """``[H,W,3]`` float in ``[0,1]`` -> ``[1,3,H,W]`` in ``[-1,1]``."""
    t = torch.from_numpy(np.ascontiguousarray(rgb01, dtype=np.float32)).permute(2, 0, 1)[None]
    return t * 2.0 - 1.0
