"""Fallback switch for instances without any qualifying patch (no existing file is changed; the function is only
replaced inside this process).

Original function mass_probe.v2_fair.common.material_object_weights (default behaviour, unchanged):
    w = (occ >= 0.5); if a row has n_hard == 0 then w = (occ > 0); valid = n_hard >= 1 (vectors of invalid rows are not used).
Fallback max_cover (active after install("max_cover")):
    rows with n_hard >= 1: w bit-identical to the original (same expression (occ >= 0.5)).
    rows with n_hard == 0: w = (occ == the row's maximum coverage ratio) and maximum coverage > 0 (ties: mean of those patches);
                           rows with maximum coverage = 0 (mask has no coverage on the grid) get w all 0 -> zero vector,
                           not treated as valid, and are recorded for review.
    The returned n_hard / occ_sum are exactly the original ones (true hard-patch count), so the store valid column is still
    the original rule n_hard >= 1; the "fallback used" flag and the post-fallback validity are computed separately by
    cover_info.py (depends only on masks and the 16x16 grid, not on features) and read in by the readout switch.
"""
from __future__ import annotations

import torch

import mass_probe.v2_fair.common as C
from mass_probe.features.mask_pooling import patch_occupancy

_ORIG = C.material_object_weights
MODE = "none"


def material_object_weights_max_cover(masks, grid_hw, threshold=C.MATERIAL_OCCUPANCY_THRESHOLD):
    occ = patch_occupancy(masks.to(torch.float32), grid_hw).flatten(1)
    hard = (occ >= threshold).to(torch.float32)
    n_hard = hard.sum(dim=1)
    mx = occ.max(dim=1, keepdim=True).values
    top = ((occ == mx) & (mx > 0)).to(torch.float32)
    w = torch.where((n_hard == 0).unsqueeze(1), top, hard)
    return w, n_hard.to(torch.int32), occ.sum(dim=1)


def install(mode: str) -> None:
    global MODE
    if mode in ("none", "", None):
        C.material_object_weights = _ORIG
        MODE = "none"
    elif mode == "max_cover":
        C.material_object_weights = material_object_weights_max_cover
        MODE = "max_cover"
    else:
        raise ValueError(f"unknown fallback mode {mode!r}")
    print(f"[h3_fallback] material_object_weights -> {MODE}", flush=True)
