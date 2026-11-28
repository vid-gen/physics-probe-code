"""Pooling helpers for callers (same definitions as pool_time / pool_grid4 of the IntPhys frame I/O module,
POOL_VERSION 'spatial-fp32-mean_grid4-exact-area-rowmajor-v1'; torch only, works in both envs)."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch

POOL_VERSION = 'spatial-fp32-mean_grid4-exact-area-rowmajor-v1'


def pool_time(z: torch.Tensor) -> torch.Tensor:
    """THWD -> TD: mean over spatial tokens in float32."""
    if z.ndim != 4 or min(z.shape) < 1:
        raise ValueError(f'expected nonempty THWD, got {tuple(z.shape)}')
    return z.float().mean(dim=(1, 2))


@lru_cache(maxsize=32)
def _area_matrix(n: int) -> torch.Tensor:
    edges = np.arange(5, dtype=np.float64) * n / 4
    src = np.arange(n, dtype=np.float64)
    overlap = np.maximum(0, np.minimum(edges[1:, None], src[None] + 1) - np.maximum(edges[:-1, None], src[None]))
    return torch.from_numpy((overlap / (n / 4)).astype(np.float32))


def pool_grid4(z: torch.Tensor) -> torch.Tensor:
    """THWD -> T,16,D exact-area 4x4 spatial means, row-major (handles grids not divisible by 4, e.g. 22, 28, 19)."""
    if z.ndim != 4 or min(z.shape) < 1:
        raise ValueError(f'expected nonempty THWD, got {tuple(z.shape)}')
    t, h, w, d = z.shape
    z = z.float()
    if h % 4 == 0 and w % 4 == 0:
        return z.reshape(t, 4, h // 4, 4, w // 4, d).mean((2, 4)).reshape(t, 16, d)
    ah = _area_matrix(h).to(z.device)
    aw = _area_matrix(w).to(z.device)
    with torch.autocast(device_type=z.device.type, enabled=False):
        reduced = torch.einsum('ah,thwd->tawd', ah, z)
        return torch.einsum('bw,tawd->tabd', aw, reduced).reshape(t, 16, d)


def time_pool(z: torch.Tensor, k: int) -> torch.Tensor:
    """THWD -> (T/k)HWD mean over consecutive groups of k slices (e.g. VideoPrism tubelet 1: 64 -> 32 with k=2)."""
    t = z.shape[0]
    if t % k:
        raise ValueError(f'T={t} not divisible by {k}')
    return z.float().reshape(t // k, k, *z.shape[1:]).mean(1)
