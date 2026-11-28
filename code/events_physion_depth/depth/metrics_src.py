"""Depth-probe metrics and alignment (2026-10-18).  Interface frozen after "metrics.py ready".

All functions are pure torch, device-agnostic (CPU or CUDA), and compute in float64 internally.
Shapes: images are (..., H, W); "image" alignment reduces over the last 2 dims, "sequence" alignment over the
last 3 dims (T, H, W) so that one (scale, shift) is shared by the whole clip (DepthCrafter / VDA protocol).

Conventions
-----------
* ``gt`` is a positive "depth-like" quantity (metric depth, or IntPhys near-ness when only affine-invariant
  numbers are wanted).  ``mask`` marks valid pixels (bool).  Pixels with gt <= 0 or non-finite are always invalid.
* ``align_space='depth'``  : least squares  s*pred + b ~= gt          (pred is depth-like).
  ``align_space='disparity'``: least squares  s*pred + b ~= 1/gt; aligned depth = 1/(s*pred+b)  (pred is
  disparity-like; DepthCrafter convention).  Aligned values are clamped to [clamp_min, clamp_max] before metrics.
* Metrics are per image (shape = batch shape); dataset numbers = mean over images; CIs = bootstrap over images
  (or over groups, e.g. clips/scenes, if ``groups`` is given).

Public API
----------
lstsq_scale_shift(pred, gt, mask, dims)                      -> scale, shift   (keepdim shapes)
affine_align(pred, gt, mask, per='image'|'sequence', space)  -> aligned, scale, shift
abs_rel / rmse / delta_acc(pred, gt, mask, thr)              -> per-image tensors
depth_metrics(pred, gt, mask, align='image'|'sequence'|'none', align_space='depth', thresholds=(1.25,1.05,1.10))
                                                             -> dict[str, per-image tensor] (+ 'scale','shift')
temporal_alignment_error(pred, gt, mask, rel_motion_thresh)  -> per-clip TAE (fixed camera, f = identity)
static_jitter(pred, gt, mask, static_abs_tol)                -> per-clip static-pixel jitter
bootstrap_ci(values, B=2000, alpha=0.05, seed=0, groups=None)        -> dict(mean, lo, hi, n)
paired_bootstrap_ci(a, b, B=2000, alpha=0.05, seed=0, groups=None)   -> dict for mean(a-b)
summarize(per_image: dict, B=2000, seed=0, groups=None)              -> {metric: bootstrap_ci(...)}
"""
from __future__ import annotations

import math
from typing import Dict, Iterable, Optional, Sequence, Tuple

import torch

Tensor = torch.Tensor
METRICS_VERSION = "1.1"
DEFAULT_THRESHOLDS = (1.25, 1.05, 1.10)
_EPS = 1e-12


def _f64(x: Tensor) -> Tensor:
    return x.to(torch.float64) if x.dtype != torch.float64 else x


def valid_mask(gt: Tensor, mask: Optional[Tensor] = None) -> Tensor:
    """Valid = user mask AND gt finite AND gt > 0."""
    g = _f64(gt)
    m = torch.isfinite(g) & (g > 0)
    if mask is not None:
        m = m & mask.to(device=g.device, dtype=torch.bool)
    return m


def _dims(per: str, ndim: int) -> Tuple[int, ...]:
    if per == "image":
        if ndim < 2:
            raise ValueError("need (..., H, W)")
        return (-2, -1)
    if per == "sequence":
        if ndim < 3:
            raise ValueError("sequence alignment needs (..., T, H, W)")
        return (-3, -2, -1)
    raise ValueError(f"per must be 'image' or 'sequence', got {per!r}")


def _masked_mean(x: Tensor, m: Tensor, dims: Tuple[int, ...]) -> Tensor:
    mf = m.to(x.dtype)
    n = mf.sum(dim=dims)
    s = (x * mf).sum(dim=dims)
    out = s / n.clamp_min(1)
    return torch.where(n > 0, out, torch.full_like(out, float("nan")))


def lstsq_scale_shift(pred: Tensor, target: Tensor, mask: Tensor, dims: Tuple[int, ...] = (-2, -1)
                      ) -> Tuple[Tensor, Tensor]:
    """Closed-form least squares  min_{s,b} sum_mask (s*pred + b - target)^2  over ``dims`` (keepdim).

    Degenerate groups (constant pred on the mask, or < 2 valid pixels) get s = 0, b = mean(target)."""
    p, t = _f64(pred), _f64(target)
    mf = mask.to(torch.float64)
    p = torch.where(mask, p, torch.zeros_like(p))
    t = torch.where(mask, t, torch.zeros_like(t))
    n = mf.sum(dim=dims, keepdim=True)
    sp = p.sum(dim=dims, keepdim=True)
    st = t.sum(dim=dims, keepdim=True)
    n1 = n.clamp_min(1)
    mp, mt = sp / n1, st / n1
    pc = (p - mp) * mf
    tc = (t - mt) * mf
    var = (pc * pc).sum(dim=dims, keepdim=True)
    cov = (pc * tc).sum(dim=dims, keepdim=True)
    ok = (var > _EPS * n1 * (mp.abs() + 1.0) ** 2) & (n >= 2)
    s = torch.where(ok, cov / torch.where(ok, var, torch.ones_like(var)), torch.zeros_like(var))
    b = mt - s * mp
    return s, b


def affine_align(pred: Tensor, gt: Tensor, mask: Optional[Tensor] = None, per: str = "image",
                 space: str = "depth", clamp_min: float = 1e-6, clamp_max: Optional[float] = None
                 ) -> Tuple[Tensor, Tensor, Tensor]:
    """Fit scale+shift of ``pred`` to ``gt`` (per image or per sequence) and return (aligned_depth, scale, shift).

    space='depth': aligned = s*pred + b.  space='disparity': fit to 1/gt, aligned = 1/(s*pred + b).
    Aligned values are clamped to [clamp_min, clamp_max] (float64)."""
    m = valid_mask(gt, mask)
    dims = _dims(per, gt.dim())
    p = _f64(pred).to(m.device)
    g = _f64(gt)
    if space == "depth":
        s, b = lstsq_scale_shift(p, g, m, dims)
        out = s * p + b
    elif space == "disparity":
        tgt = torch.where(m, 1.0 / g.clamp_min(_EPS), torch.zeros_like(g))
        s, b = lstsq_scale_shift(p, tgt, m, dims)
        disp = s * p + b
        out = 1.0 / disp.clamp_min(1.0 / clamp_max if clamp_max else _EPS)
    else:
        raise ValueError(f"space must be 'depth' or 'disparity', got {space!r}")
    out = out.clamp_min(clamp_min)
    if clamp_max is not None:
        out = out.clamp_max(clamp_max)
    return out, s, b


def abs_rel(pred: Tensor, gt: Tensor, mask: Optional[Tensor] = None) -> Tensor:
    m = valid_mask(gt, mask)
    p, g = _f64(pred), _f64(gt)
    return _masked_mean((p - g).abs() / g.clamp_min(_EPS), m, (-2, -1))


def rmse(pred: Tensor, gt: Tensor, mask: Optional[Tensor] = None) -> Tensor:
    m = valid_mask(gt, mask)
    p, g = _f64(pred), _f64(gt)
    return _masked_mean((p - g) ** 2, m, (-2, -1)).sqrt()


def delta_acc(pred: Tensor, gt: Tensor, mask: Optional[Tensor] = None, thr: float = 1.25) -> Tensor:
    """Fraction of valid pixels with max(pred/gt, gt/pred) < thr.  pred <= 0 counts as a miss."""
    m = valid_mask(gt, mask)
    p, g = _f64(pred), _f64(gt)
    ppos = p > 0
    ratio = torch.maximum(p / g.clamp_min(_EPS), g / torch.where(ppos, p, torch.ones_like(p)))
    hit = (ratio < thr) & ppos
    return _masked_mean(hit.to(torch.float64), m, (-2, -1))


def _thr_name(t: float) -> str:
    return f"delta_{t:g}"


def depth_metrics(pred: Tensor, gt: Tensor, mask: Optional[Tensor] = None, align: str = "image",
                  align_space: str = "depth", thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
                  clamp_min: float = 1e-6, clamp_max: Optional[float] = None,
                  eval_mask: Optional[Tensor] = None) -> Dict[str, Tensor]:
    """Align (``align`` in {'image','sequence','none'}) then compute per-image AbsRel, RMSE, delta_<thr>.

    ``mask`` = pixels used for fitting the alignment AND for metrics; ``eval_mask`` (optional, e.g. object mask)
    further restricts the metric pixels only (alignment still uses ``mask``).
    Returns dict with keys 'abs_rel','rmse','delta_1.25','delta_1.05','delta_1.1', 'n_valid', 'scale','shift'
    (each per image, shape = gt.shape[:-2]; scale/shift broadcast to that shape) and 'aligned' (the aligned map)."""
    g = _f64(gt)
    m = valid_mask(g, mask)
    if align == "none":
        aligned = _f64(pred).to(g.device).clamp_min(clamp_min)
        if clamp_max is not None:
            aligned = aligned.clamp_max(clamp_max)
        s = torch.ones(g.shape[:-2] + (1, 1), dtype=torch.float64, device=g.device)
        b = torch.zeros_like(s)
    else:
        aligned, s, b = affine_align(pred, g, m, per=align, space=align_space, clamp_min=clamp_min,
                                     clamp_max=clamp_max)
    me = m if eval_mask is None else (m & eval_mask.to(device=m.device, dtype=torch.bool))
    out: Dict[str, Tensor] = {
        "abs_rel": abs_rel(aligned, g, me),
        "rmse": rmse(aligned, g, me),
    }
    for t in thresholds:
        out[_thr_name(t)] = delta_acc(aligned, g, me, t)
    out["n_valid"] = me.sum(dim=(-2, -1)).to(torch.float64)
    out["scale"] = s.expand(g.shape)[..., 0, 0]
    out["shift"] = b.expand(g.shape)[..., 0, 0]
    out["aligned"] = aligned
    return out


def temporal_alignment_error(pred: Tensor, gt: Tensor, mask: Optional[Tensor] = None,
                             rel_motion_thresh: float = 0.05, pred_min: Optional[float] = 1.0) -> Tensor:
    """TAE for a FIXED camera (reprojection f = identity), per clip.

    pred, gt: (..., T, H, W), pred already aligned (normally per-sequence) and positive.
    For each adjacent pair (t, t+1), pixels are kept if valid in both frames and |gt_{t+1}-gt_t| / gt_t <=
    rel_motion_thresh (moving pixels removed).  TAE = mean over pairs of
        0.5 * [ AbsRel(pred_t -> pred_{t+1}) + AbsRel(pred_{t+1} -> pred_t) ],  AbsRel(a->b) = mean |a-b|/b.
    Pairs with no kept pixel are skipped (NaN if none at all).

    v1.1 (2026-10-18): TAE divides by the prediction, so aligned values sitting at the 1e-6 clamp make it explode
    (known pitfall).  ``pred`` is clamped to >= ``pred_min`` (default 1.0, in gt units = metres for IntPhys, whose
    nearest valid GT is ~2 m) before the ratios.  Pass ``pred_min=None`` to disable, or a dataset-appropriate floor
    (e.g. the minimum valid GT depth) for other datasets."""
    p, g = _f64(pred), _f64(gt)
    if pred_min is not None:
        p = p.clamp_min(float(pred_min))
    m = valid_mask(g, mask)
    if g.dim() < 3 or g.shape[-3] < 2:
        raise ValueError("need (..., T>=2, H, W)")
    g0, g1 = g[..., :-1, :, :], g[..., 1:, :, :]
    p0, p1 = p[..., :-1, :, :], p[..., 1:, :, :]
    keep = m[..., :-1, :, :] & m[..., 1:, :, :] & ((g1 - g0).abs() <= rel_motion_thresh * g0)
    keep = keep & (p0 > 0) & (p1 > 0)
    fwd = _masked_mean((p0 - p1).abs() / p1.clamp_min(_EPS), keep, (-2, -1))
    bwd = _masked_mean((p1 - p0).abs() / p0.clamp_min(_EPS), keep, (-2, -1))
    pair = 0.5 * (fwd + bwd)
    return torch.nanmean(pair, dim=-1)


def static_jitter(pred: Tensor, gt: Tensor, mask: Optional[Tensor] = None, static_abs_tol: float = 0.0
                  ) -> Tensor:
    """Static-pixel jitter per clip: mean over static pixels and pairs of |pred_{t+1}-pred_t| / gt_t.

    Static pixel = valid in both frames and |gt_{t+1}-gt_t| <= static_abs_tol (for quantized IntPhys GT use
    tol < one quantization step, e.g. 0 for raw uint16 near-ness).  pred should be per-sequence aligned.
    Pooled over all (pair, pixel) entries of the clip."""
    p, g = _f64(pred), _f64(gt)
    m = valid_mask(g, mask)
    g0, g1 = g[..., :-1, :, :], g[..., 1:, :, :]
    keep = m[..., :-1, :, :] & m[..., 1:, :, :] & ((g1 - g0).abs() <= static_abs_tol)
    d = (p[..., 1:, :, :] - p[..., :-1, :, :]).abs() / g0.clamp_min(_EPS)
    return _masked_mean(d, keep, (-3, -2, -1))


def _boot_indices(n: int, B: int, seed: int, device) -> Tensor:
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    return torch.randint(0, n, (B, n), generator=gen).to(device)


def _resampled_means(v: Tensor, B: int, seed: int, groups: Optional[Tensor]) -> Tensor:
    """Bootstrap means of v (1-D, finite).  If groups given: resample groups (cluster bootstrap), mean of pooled items."""
    if groups is None:
        idx = _boot_indices(v.numel(), B, seed, v.device)
        return v[idx].mean(dim=1)
    gid = torch.as_tensor(groups, device=v.device).reshape(-1)
    uniq, inv = torch.unique(gid, return_inverse=True)
    G = uniq.numel()
    gsum = torch.zeros(G, dtype=torch.float64, device=v.device).index_add_(0, inv, v)
    gcnt = torch.zeros(G, dtype=torch.float64, device=v.device).index_add_(0, inv, torch.ones_like(v))
    idx = _boot_indices(G, B, seed, v.device)
    return gsum[idx].sum(1) / gcnt[idx].sum(1)


def bootstrap_ci(values, B: int = 2000, alpha: float = 0.05, seed: int = 0, groups=None) -> Dict[str, float]:
    """Percentile bootstrap CI of the mean over images (default) or over ``groups`` (cluster bootstrap).
    Non-finite entries are dropped (together with their group labels)."""
    v = _f64(torch.as_tensor(values)).reshape(-1)
    keep = torch.isfinite(v)
    g = None
    if groups is not None:
        g = torch.as_tensor(groups).reshape(-1).to(v.device)[keep]
    v = v[keep]
    if v.numel() == 0:
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}
    bm = _resampled_means(v, B, seed, g)
    q = torch.quantile(bm, torch.tensor([alpha / 2, 1 - alpha / 2], dtype=torch.float64, device=bm.device))
    return {"mean": float(v.mean()), "lo": float(q[0]), "hi": float(q[1]), "n": int(v.numel())}


def paired_bootstrap_ci(a, b, B: int = 2000, alpha: float = 0.05, seed: int = 0, groups=None) -> Dict[str, float]:
    """CI of mean(a - b) with the SAME resampled images for both (paired).  a, b aligned per image."""
    a = _f64(torch.as_tensor(a)).reshape(-1)
    b = _f64(torch.as_tensor(b)).reshape(-1).to(a.device)
    if a.shape != b.shape:
        raise ValueError("paired inputs must have the same length")
    out = bootstrap_ci(a - b, B=B, alpha=alpha, seed=seed, groups=groups)
    out["excludes_zero"] = bool(out["n"] > 0 and (out["lo"] > 0 or out["hi"] < 0))
    return out


METRIC_KEYS = ("abs_rel", "rmse", "delta_1.25", "delta_1.05", "delta_1.1")


def summarize(per_image: Dict[str, Tensor], B: int = 2000, alpha: float = 0.05, seed: int = 0, groups=None,
              keys: Iterable[str] = METRIC_KEYS) -> Dict[str, Dict[str, float]]:
    """Bootstrap CI for each metric in ``per_image`` (output of depth_metrics, flattened over images)."""
    return {k: bootstrap_ci(per_image[k], B=B, alpha=alpha, seed=seed, groups=groups)
            for k in keys if k in per_image}


__all__ = [
    "valid_mask", "lstsq_scale_shift", "affine_align", "abs_rel", "rmse", "delta_acc", "depth_metrics",
    "temporal_alignment_error", "static_jitter", "bootstrap_ci", "paired_bootstrap_ci", "summarize",
    "METRIC_KEYS", "DEFAULT_THRESHOLDS", "METRICS_VERSION",
]
