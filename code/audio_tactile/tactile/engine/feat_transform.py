"""Per-fold feature transforms for the evaluation engine (config-table column ``feat_transform``).

""                -> identity (every S1 row; evaluate.py takes the unchanged code path).
"pca768_train"    -> PCA to 768 dims fitted, for every fold separately, on the frames the P1
                     training uses (index.usable_pair & material in the fold's *train* materials;
                     val and test materials never enter the fit). GPU float64 SVD
                     (touch_probe.encoders_pixel.fit_pca_on_train), applied to all rows as
                     (X - mean) @ components, cast back to float32. Used by the pixel baseline
                     (pixel32gray, 2048-d).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from touch_probe.encoders_pixel import fit_pca_on_train

KINDS = ("", "pca768_train")


def train_rows(index: pd.DataFrame, roles: dict) -> np.ndarray:
    tr = index[index.usable_pair & index.material_id.isin(set(roles["train"]))]
    bad = set(tr.material_id) & (set(roles["val"]) | set(roles["test"]))
    assert not bad, f"PCA fit rows touch val/test materials {sorted(bad)[:3]}"
    return tr.feat_row.to_numpy()


@torch.no_grad()
def fit_apply(kind: str, feats: np.ndarray, index: pd.DataFrame, roles: dict,
              device: str = "cuda") -> tuple[np.ndarray, dict]:
    """Return (transformed float32 features for all rows, state to save with the fold)."""
    if kind not in KINDS:
        raise ValueError(f"unknown feat_transform {kind!r}")
    if kind == "":
        return feats, {}
    k = int(kind[3:6])
    rows = train_rows(index, roles)
    X = torch.from_numpy(feats).to(device)
    mu, comp = fit_pca_on_train(X, torch.from_numpy(rows).to(device), k)
    if comp.shape[1] != k:
        raise ValueError(f"PCA: only {comp.shape[1]} components from {len(rows)} fit rows")
    Z = ((X.double() - mu) @ comp).float().cpu().numpy()
    if not np.isfinite(Z).all():
        raise ValueError("non-finite PCA output")
    state = {"kind": kind, "mean": mu.cpu(), "components": comp.cpu(), "n_fit_rows": len(rows),
             "fit_rows": "index.usable_pair & material_id in train materials",
             "train_materials": list(roles["train"])}
    return np.ascontiguousarray(Z), state
