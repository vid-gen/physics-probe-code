"""Metric CIs: per-sample bootstrap 95% percentile CIs (B=2000, seed 0), computed on GPU; paired-difference CIs are
used for "tie" decisions.

Mass (sample = image):
  after sorting rows by row_id, resample with ``np.random.default_rng(seed).integers(0, n, size=(B, n))`` -- bit-identical
  to the resampling stream of v1 ``evaluation.bootstrap.group_bootstrap_ci`` (groups=row_id, one group per row),
  so the LOCO 95% CIs in the v1 tables are reproduced exactly; statistic = MAE_log2, a gathered mean on GPU.
Material (sample = image; pairs are dyadic, one image appears in several pairs):
  dyadic image-cluster bootstrap (definition of v1 ``image_cluster_bootstrap_ci``): each replicate resamples the full
  set of test images with replacement, pair weight = mult(image a)*mult(image b); B=2000, seed 0 (v1 used
  1000/20260909, unified here).
  The S2uu headline metric is the mean bacc over several folds: each replicate draws once over "the union of test
  images of all uu folds", and every fold uses the same weights to compute a weighted bacc, which is then averaged
  (the test images of the folds are disjoint on ABO/PACO, so this is equivalent to resampling each fold independently).
Ties (adjacent ranks): a paired bootstrap 95% CI of the metric difference of two models on the same sample set with the
same resampling weights; CI contains 0 -> marked as "tie".
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from mass_probe.evaluation.bootstrap import percentile_ci

from .config import BOOT_REPS, BOOT_SEED, CI_LEVEL

_DT = torch.float64


def _dev() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def mass_draws(n: int, n_reps: int = BOOT_REPS, seed: int = BOOT_SEED) -> np.ndarray:
    """= the resampling matrix [B, n] of v1 group_bootstrap_indices(groups=one group per row)."""
    return np.random.default_rng(seed).integers(0, n, size=(n_reps, n))


def _mae_samples(abs_err: np.ndarray, draws: np.ndarray, chunk: int = 500) -> np.ndarray:
    dev = _dev()
    e = torch.as_tensor(np.asarray(abs_err, np.float64), device=dev)
    out = []
    for r0 in range(0, draws.shape[0], chunk):
        D = torch.as_tensor(draws[r0:r0 + chunk], device=dev)
        out.append(e[D].mean(dim=1).cpu().numpy())
    return np.concatenate(out)


@dataclass
class CI:
    point: float
    lo: float
    hi: float
    n: int
    n_reps: int
    seed: int

    @property
    def half_width(self) -> float:
        return 0.5 * (self.hi - self.lo)

    def contains(self, v: float = 0.0) -> bool:
        return bool(np.isfinite(self.lo) and np.isfinite(self.hi) and self.lo <= v <= self.hi)

    def as_dict(self, prefix: str = "") -> Dict[str, float]:
        return {f"{prefix}point": self.point, f"{prefix}ci95_low": self.lo, f"{prefix}ci95_high": self.hi,
                f"{prefix}ci_n": self.n, f"{prefix}ci_reps": self.n_reps, f"{prefix}ci_seed": self.seed}


def mass_mae_ci(abs_err_sorted: np.ndarray, n_reps: int = BOOT_REPS, seed: int = BOOT_SEED) -> CI:
    """``abs_err_sorted``: per-image |err_log2| sorted by row_id."""
    a = np.asarray(abs_err_sorted, np.float64)
    s = _mae_samples(a, mass_draws(a.size, n_reps, seed))
    lo, hi = percentile_ci(s, CI_LEVEL)
    return CI(float(a.mean()), lo, hi, int(a.size), n_reps, seed)


def mass_paired_diff_ci(abs_err_a: np.ndarray, abs_err_b: np.ndarray, n_reps: int = BOOT_REPS,
                        seed: int = BOOT_SEED) -> CI:
    """Paired per-image bootstrap of MAE(a) - MAE(b) (same resampling matrix). Both arrays must share the row order (sorted by row_id)."""
    a = np.asarray(abs_err_a, np.float64)
    b = np.asarray(abs_err_b, np.float64)
    if a.shape != b.shape:
        raise ValueError("paired bootstrap requires the same sample set")
    s = _mae_samples(a - b, mass_draws(a.size, n_reps, seed))
    lo, hi = percentile_ci(s, CI_LEVEL)
    return CI(float(a.mean() - b.mean()), lo, hi, int(a.size), n_reps, seed)


class DyadicFoldBootstrap:
    """Image-cluster bootstrap over a set of test pairs (possibly spanning several folds); ``bacc_mean_samples(pred)`` ->
    [B] mean of the per-fold weighted bacc.

    pairs: img_a, img_b (image ids), fold (fold index; all 0 for a single split), y (label). The resampling matrix only
    depends on the full image set and the seed, so different models on the same pair set share the same weights (paired)."""

    def __init__(self, img_a: Sequence, img_b: Sequence, fold: Sequence[int], y: Sequence[int],
                 n_reps: int = BOOT_REPS, seed: int = BOOT_SEED, chunk: int = 250):
        img_a = np.asarray(img_a)
        img_b = np.asarray(img_b)
        images = np.unique(np.concatenate([img_a, img_b]))
        self.n_img = int(images.size)
        self.ia = np.searchsorted(images, img_a)
        self.ib = np.searchsorted(images, img_b)
        self.y = np.asarray(y).astype(int)
        self.fold = np.asarray(fold)
        self.folds = np.unique(self.fold)
        self.n_reps, self.seed, self.chunk = n_reps, seed, chunk
        rng = np.random.default_rng(seed)
        self.draws = np.stack([rng.integers(0, self.n_img, size=self.n_img) for _ in range(n_reps)])
        dev = _dev()
        self._ia = torch.as_tensor(self.ia, device=dev)
        self._ib = torch.as_tensor(self.ib, device=dev)
        fi = np.searchsorted(self.folds, self.fold)
        Fm = np.zeros((self.y.size, self.folds.size))
        Fm[np.arange(self.y.size), fi] = 1.0
        self._Fpos = torch.as_tensor(Fm * (self.y == 1)[:, None], device=dev)
        self._Fneg = torch.as_tensor(Fm * (self.y == 0)[:, None], device=dev)

    def _weights(self, r0: int, r1: int) -> torch.Tensor:
        dev = self._ia.device
        D = torch.as_tensor(self.draws[r0:r1], device=dev)
        mult = torch.zeros((D.shape[0], self.n_img), device=dev, dtype=_DT).scatter_add_(
            1, D, torch.ones_like(D, dtype=_DT))
        return mult[:, self._ia] * mult[:, self._ib]

    def _fold_bacc(self, W: torch.Tensor, pred: torch.Tensor) -> torch.Tensor:
        wp = W @ self._Fpos
        wn = W @ self._Fneg
        hp = W @ (self._Fpos * (pred == 1)[:, None])
        hn = W @ (self._Fneg * (pred == 0)[:, None])
        b = 0.5 * (hp / wp + hn / wn)
        bad = (wp <= 0) | (wn <= 0)
        return torch.where(bad, torch.full_like(b, float("nan")), b)

    def bacc_mean_samples(self, preds: Sequence[np.ndarray]) -> List[np.ndarray]:
        """For the preds of several models (same pair order), compute each model's [B] samples from one resampling (shared weights -> can be subtracted directly for paired differences)."""
        dev = self._ia.device
        P = [torch.as_tensor(np.asarray(p).astype(np.float64), device=dev) for p in preds]
        outs: List[List[np.ndarray]] = [[] for _ in P]
        for r0 in range(0, self.n_reps, self.chunk):
            W = self._weights(r0, min(r0 + self.chunk, self.n_reps))
            for j, p in enumerate(P):
                outs[j].append(self._fold_bacc(W, p).mean(dim=1).cpu().numpy())
            del W
        return [np.concatenate(o) for o in outs]

    def point(self, pred: np.ndarray) -> float:
        from mass_probe.evaluation.metrics import balanced_accuracy

        pred = np.asarray(pred).astype(int)
        return float(np.mean([balanced_accuracy(self.y[self.fold == f], pred[self.fold == f]) for f in self.folds]))

    def ci(self, pred: np.ndarray) -> CI:
        s = self.bacc_mean_samples([pred])[0]
        lo, hi = percentile_ci(s, CI_LEVEL)
        return CI(self.point(pred), lo, hi, int(self.y.size), self.n_reps, self.seed)

    def paired_diff_ci(self, pred_a: np.ndarray, pred_b: np.ndarray) -> CI:
        sa, sb = self.bacc_mean_samples([pred_a, pred_b])
        lo, hi = percentile_ci(sa - sb, CI_LEVEL)
        return CI(self.point(pred_a) - self.point(pred_b), lo, hi, int(self.y.size), self.n_reps, self.seed)


TIE_RULE = ("tie = the paired bootstrap 95% CI of the metric difference to the previous rank (same sample set, same resampling "
            "weights, B=2000, seed 0) contains 0; no tie = the CI excludes 0. Ranks are still ordered by point estimate; "
            "'tie' is only a label and ranks are not merged.")


def adjacent_ties(order: Sequence[str], diff_fn) -> Dict[str, Optional[CI]]:
    """``order``: models sorted by point estimate; ``diff_fn(upper, lower)`` -> CI (the lower - upper direction is decided by the caller).
    Returns {model: CI of the difference to the previous rank (None for the first)}."""
    out: Dict[str, Optional[CI]] = {}
    for i, m in enumerate(order):
        out[m] = None if i == 0 else diff_fn(order[i - 1], m)
    return out
