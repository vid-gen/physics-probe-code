"""GPU (torch float64) port of touch_probe.metrics.bootstrap_metrics.

Same definitions, same bootstrap count matrix (numpy default_rng(0), touch_probe.metrics
.boot_counts), same prevalence normalisation, same tie handling. The point estimate is still
computed by the original CPU code (metrics_sorted). Only the 1000 replicates run on the GPU,
in chunks of replicates. Alignment vs the CPU implementation: engine/check_gpu_bootstrap.py.
"""
from __future__ import annotations

import numpy as np
import torch

from touch_probe import metrics as M

NM = len(M.METRIC_NAMES)
IDX = {m: i for i, m in enumerate(M.METRIC_NAMES)}


def _replicate_metrics(tp: torch.Tensor, fp: torch.Tensor) -> torch.Tensor:
    """tp/fp: (B, G) cumulative weighted counts at tie-group ends -> (B, 7) metrics
    (auroc, ap, eer, fpr_at_tpr90, acc_best, bal_acc_best) in METRIC_NAMES positions."""
    B, G = tp.shape
    dev = tp.device
    out = torch.full((B, NM), float("nan"), dtype=torch.float64, device=dev)
    p_tot = tp[:, -1:]
    n_tot = fp[:, -1:]
    ok = ((p_tot > 0) & (n_tot > 0)).squeeze(1)
    tpr = tp / p_tot
    fpr = fp / n_tot
    zero = torch.zeros((B, 1), dtype=torch.float64, device=dev)
    dfpr = torch.diff(fpr, dim=1, prepend=zero)
    tpr_prev = torch.cat([zero, tpr[:, :-1]], 1)
    auroc = (dfpr * (tpr + tpr_prev)).sum(1) * 0.5
    denom = tp + fp
    prec = torch.where(denom > 0, tp / torch.where(denom > 0, denom, torch.ones_like(denom)),
                       torch.ones_like(tp))
    ap = (torch.diff(tpr, dim=1, prepend=zero) * prec).sum(1)
    d = (1.0 - tpr) - fpr
    le = (d <= 0).to(torch.int8)
    i = torch.argmax(le, dim=1)
    ar = torch.arange(B, device=dev)
    im1 = (i - 1).clamp(min=0)
    d0 = torch.where(i == 0, torch.ones(B, dtype=torch.float64, device=dev), d[ar, im1])
    f0 = torch.where(i == 0, torch.zeros(B, dtype=torch.float64, device=dev), fpr[ar, im1])
    d1, f1 = d[ar, i], fpr[ar, i]
    t = torch.where(d0 != d1, d0 / torch.where(d0 != d1, d0 - d1, torch.ones_like(d0)),
                    torch.zeros_like(d0))
    eer = f0 + t * (f1 - f0)
    j = torch.argmax((tpr >= 0.9 - 1e-12).to(torch.int8), dim=1)
    fpr90 = fpr[ar, j]
    acc = (tp - fp + n_tot) / (p_tot + n_tot)
    acc_best = torch.maximum(acc.max(1).values, (n_tot / (p_tot + n_tot)).squeeze(1))
    bal = torch.clamp((tpr - fpr).max(1).values, min=0.0) * 0.5 + 0.5
    for name, v in (("auroc", auroc), ("ap", ap), ("eer", eer), ("fpr_at_tpr90", fpr90),
                    ("acc_best", acc_best), ("bal_acc_best", bal)):
        out[:, IDX[name]] = torch.where(ok, v, torch.full_like(v, float("nan")))
    return out


def bootstrap_metrics_gpu(universe: M.PairUniverse, scores: np.ndarray,
                          mask: np.ndarray | None = None, device: str = "cuda",
                          chunk: int = 0) -> tuple[dict, np.ndarray]:
    """Drop-in for touch_probe.metrics.bootstrap_metrics (same return values)."""
    scores = np.asarray(scores, dtype=np.float64)
    if len(scores) != len(universe):
        raise ValueError("scores length != universe length")
    sel = np.arange(len(universe)) if mask is None else np.flatnonzero(mask)
    ss = M.SortedScores.build(scores[sel], universe.labels[sel])
    point = M.metrics_sorted(ss)
    cl = universe.cluster[sel]
    k = len(universe.ckeys)
    sc = scores[sel]
    n = len(sel)
    if chunk <= 0:
        chunk = int(max(8, min(250, 1.0e8 // max(n, 1))))
    dev = torch.device(device)
    n_k = torch.as_tensor(np.bincount(cl, minlength=k).astype(np.float64), device=dev)
    s1_k = torch.as_tensor(np.bincount(cl, weights=sc, minlength=k), device=dev)
    s2_k = torch.as_tensor(np.bincount(cl, weights=sc * sc, minlength=k), device=dev)
    pos_k = torch.as_tensor(universe.c_a == universe.c_b, device=dev)
    lab_sel = universe.labels[sel]
    ratio_obs = float(lab_sel.sum()) / float((~lab_sel).sum())
    cl_sorted = torch.as_tensor(cl[ss.order], dtype=torch.long, device=dev)
    y = torch.as_tensor(ss.y, device=dev)
    ends = torch.as_tensor(np.append(ss.group_starts[1:] - 1, len(ss.s) - 1), dtype=torch.long,
                           device=dev)
    c_a = torch.as_tensor(universe.c_a, dtype=torch.long, device=dev)
    c_b = torch.as_tensor(universe.c_b, dtype=torch.long, device=dev)
    counts = torch.as_tensor(universe.counts.astype(np.float64), device=dev)
    reps = np.empty((universe.n_boot, NM), dtype=np.float64)
    for b0 in range(0, universe.n_boot, chunk):
        c = counts[b0:b0 + chunk]
        wc = c[:, c_a] * c[:, c_b]
        wn_ = wc * n_k
        wp_sum = (wn_ * pos_k).sum(1)
        wn_sum = (wn_ * ~pos_k).sum(1)
        okn = (wp_sum > 0) & (wn_sum > 0)
        scale = torch.where(okn, ratio_obs / torch.where(okn, wp_sum / wn_sum,
                                                         torch.ones_like(wp_sum)),
                            torch.ones_like(wp_sum))
        wc = torch.where(pos_k[None, :], wc * scale[:, None], wc)
        wn_ = wc * n_k
        wp_sum = (wn_ * pos_k).sum(1)
        w = wc[:, cl_sorted]
        wp = torch.where(y[None, :], w, torch.zeros_like(w))
        wn = w - wp
        tp = torch.cumsum(wp, 1)[:, ends]
        fp = torch.cumsum(wn, 1)[:, ends]
        del w, wp, wn
        r = _replicate_metrics(tp, fp)
        ws1, ws2 = wc * s1_k, wc * s2_k
        s1p, s1n = (ws1 * pos_k).sum(1), (ws1 * ~pos_k).sum(1)
        s2p, s2n = (ws2 * pos_k).sum(1), (ws2 * ~pos_k).sum(1)
        mp = s1p / wp_sum
        mn = s1n / wn_sum
        ss_p = torch.clamp(s2p - wp_sum * mp * mp, min=0.0)
        ss_n = torch.clamp(s2n - wn_sum * mn * mn, min=0.0)
        dof = wp_sum + wn_sum - 2.0
        sd = torch.sqrt((ss_p + ss_n) / torch.where(dof > 0, dof, torch.ones_like(dof)))
        sd = torch.where(dof > 0, sd, torch.full_like(sd, float("nan")))
        dd = torch.where(torch.isfinite(sd) & (sd > 0), (mp - mn) / sd,
                         torch.full_like(sd, float("nan")))
        nanv = torch.full_like(mp, float("nan"))
        r[:, IDX["cohen_d"]] = torch.where(okn, dd, nanv)
        r[:, IDX["mean_pos"]] = torch.where(okn, mp, nanv)
        r[:, IDX["mean_neg"]] = torch.where(okn, mn, nanv)
        reps[b0:b0 + chunk] = r.cpu().numpy()
    return point, reps
