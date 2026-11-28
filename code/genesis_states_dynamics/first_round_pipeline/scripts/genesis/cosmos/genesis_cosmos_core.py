"""the pipeline: Cosmos episode encoder on top of the the pipeline shared pipeline (data / pool / store).

encode_clip(ext, x, m, sigma_keys) -> ({'target','global','delta'}: (len(sigma_keys)*28, 2048) f32, info)
  x: (T,3,384,384) in [0,1] from data.prepare (T = 33 or 17, 4k+1); m: (T,384,384) mask coverage.
  pixel -> (x-0.5)/0.5 in [-1,1] (= spins_clips / previous rounds); mask is used only for pooling.
  token grid: Wan VAE /8 + patch (1,2,2) -> (F=1+(T-1)/4, 24, 24); weights = pool.mask_weights(m,(24,24),time_groups_wan(T))
  pooling: pool.pool_tokens(grid[l], w, delta_split_wan(F)) for every block l and sigma (sigma outer, block inner,
  = store.make_axis order).
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
from cosmos_genesis import ALL_POSITIONS, N_BLOCKS, CosmosGenesisExtractor

from mass_probe.genesis import pool as P
from mass_probe.genesis import store as S

LAYER_NAMES = [f"blocks.{i}" for i in range(N_BLOCKS)]
POOLS = ("target", "global", "delta")
GRID_STRIDE = 16


def sigma_t(key: str) -> int:
    t = int(round(S.SIGMA_GRID[key] * 1000))
    assert key == f"t{t}", key
    return t


@torch.no_grad()
def encode_clip(ext: CosmosGenesisExtractor, x: torch.Tensor, m: torch.Tensor, sigma_keys):
    T, _, H, W = x.shape
    groups = P.time_groups_wan(T)
    gh, gw = H // GRID_STRIDE, W // GRID_STRIDE
    w = P.mask_weights(m, (gh, gw), groups)
    split = P.delta_split_wan(len(groups))
    vid = ((x.to(ext.device, torch.float32) - 0.5) / 0.5).permute(1, 0, 2, 3)[None].contiguous()
    w_dev = w.to(ext.device)
    out = {p: [] for p in POOLS}
    ts = [sigma_t(k) for k in sigma_keys]
    seen = []
    for t, grid in ext.iter_sigma_grids(vid, ts):
        assert tuple(grid.shape[1:4]) == tuple(w.shape), (grid.shape, w.shape)
        seen.append(t)
        for l in range(grid.shape[0]):
            r = P.pool_tokens(grid[l], w_dev, split)
            for p in POOLS:
                out[p].append(r[p])
        del grid
    assert seen == ts
    res = {p: np.stack(v).astype("float32") for p, v in out.items()}
    tw = w.reshape(w.shape[0], -1)
    info = {"T": int(T), "latent_grid": [len(groups), gh, gw], "sum_w": float(tw.sum()),
            "sum_w_early": float(tw[split[0]].sum()), "sum_w_late": float(tw[split[1]].sum()),
            "sum_w_per_latent": [float(v) for v in tw.sum(1)], "delta_split": [list(split[0]), list(split[1])]}
    return res, info


def file_sha(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def code_sha() -> dict:
    return {n: file_sha(_HERE / n) for n in ("cosmos_genesis.py", "genesis_cosmos_core.py")}
