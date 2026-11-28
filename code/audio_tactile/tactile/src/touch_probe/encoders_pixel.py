"""S2 control: pixel baseline on the IN-main input.

IN-main tensor [6, 224, 224] in [0, 1] (= [diff(frame_k), diff(frame_{k-2})], Sparsh preprocessing)
-> grayscale per 3-channel frame (ITU-R 601: 0.299 R + 0.587 G + 0.114 B)
-> bilinear resize to 32x32 (torch.nn.functional.interpolate, align_corners=False, antialias=True)
-> flatten [frame_k (1024), frame_{k-2} (1024)] = 2048-d raw pixel feature (no PCA here).
PCA -> 768 must be fitted on the training materials of every fold (``fit_pca_on_train``); it is not
part of the stored feature file.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

GRAY = (0.299, 0.587, 0.114)


class PixelEncoder(torch.nn.Module):
    dim = 2048

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        w = torch.tensor(GRAY, device=x.device, dtype=x.dtype).view(1, 1, 3, 1, 1)
        g = (x.view(x.shape[0], 2, 3, *x.shape[-2:]) * w).sum(dim=2)
        s = F.interpolate(g, size=(32, 32), mode="bilinear", align_corners=False, antialias=True)
        return {"raw": s.flatten(1)}


@torch.no_grad()
def fit_pca_on_train(X: torch.Tensor, train_rows, k: int = 768):
    """GPU fp64 PCA fitted on X[train_rows]; returns (mean [d], components [d, k]).
    Apply as (X - mean) @ components."""
    Xt = X[train_rows].double()
    mu = Xt.mean(0)
    _, _, Vh = torch.linalg.svd(Xt - mu, full_matrices=False)
    return mu, Vh[:k].T.contiguous()
