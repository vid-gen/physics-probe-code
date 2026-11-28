"""Posed reprojection for TAE on moving-camera datasets (Depth Any Video / VDA definition):
TAE = mean over adjacent evaluated frame pairs of 0.5*[AbsRel(warp(d_a -> b), d_b) + AbsRel(warp(d_b -> a), d_a)],
warp = back-project with K_a and the aligned prediction, move with GT poses (T_b^-1 T_a), project with K_b, nearest pixel.
Pixels kept: valid GT in source and at the target pixel, in bounds, z>0, and (masked variant) GT-consistent:
the same warp applied to the GT itself agrees with the target GT within 5 % (removes moving objects / occlusions /
pose errors -- analogous to the IntPhys fixed-camera rule |dGT|/GT <= 0.05).  All pairs of a clip are batched."""
from __future__ import annotations

import torch

_EPS = 1e-6


def warp(d_a, K_a, K_b, T_ba):
    """d_a (B,H,W) float64; K_a,K_b (B,3,3); T_ba (B,4,4) -> (ui, vi, zb, inb) each (B,H,W)."""
    B, H, W = d_a.shape
    dev = d_a.device
    v, u = torch.meshgrid(torch.arange(H, device=dev, dtype=torch.float64),
                          torch.arange(W, device=dev, dtype=torch.float64), indexing="ij")
    fx, fy = K_a[:, 0, 0, None, None], K_a[:, 1, 1, None, None]
    cx, cy = K_a[:, 0, 2, None, None], K_a[:, 1, 2, None, None]
    x = (u - cx) / fx * d_a
    y = (v - cy) / fy * d_a
    P = torch.stack([x, y, d_a], 1).reshape(B, 3, -1)
    Q = T_ba[:, :3, :3] @ P + T_ba[:, :3, 3:4]
    zb = Q[:, 2].reshape(B, H, W)
    zs = zb.clamp_min(_EPS)
    ub = (K_b[:, 0, 0, None, None] * Q[:, 0].reshape(B, H, W) / zs + K_b[:, 0, 2, None, None]).round()
    vb = (K_b[:, 1, 1, None, None] * Q[:, 1].reshape(B, H, W) / zs + K_b[:, 1, 2, None, None]).round()
    inb = (zb > _EPS) & (ub >= 0) & (ub <= W - 1) & (vb >= 0) & (vb <= H - 1)
    ui = ub.clamp(0, W - 1).long(); vi = vb.clamp(0, H - 1).long()
    return ui, vi, zb, inb


def _gather(img, vi, ui):
    B = img.shape[0]
    return img[torch.arange(B, device=img.device)[:, None, None], vi, ui]


def _dir_err(p_a, p_b, g_a, g_b, v_a, v_b, K_a, K_b, T_ba, cons_thr):
    """batched over pairs -> per-pair mean error (B,) (nan if no pixel) and kept counts (B,)."""
    ui, vi, zb, inb = warp(p_a, K_a, K_b, T_ba)
    pb = _gather(p_b, vi, ui)
    keep = v_a & inb & _gather(v_b, vi, ui)
    if cons_thr is not None:
        gu, gv, gz, ginb = warp(g_a, K_a, K_b, T_ba)
        gb = _gather(g_b, gv, gu)
        keep = keep & ginb & _gather(v_b, gv, gu) & ((gz - gb).abs() <= cons_thr * gb.clamp_min(_EPS))
    e = (zb - pb).abs() / pb.clamp_min(_EPS)
    n = keep.sum((1, 2))
    s = (e * keep).sum((1, 2))
    return torch.where(n > 0, s / n.clamp_min(1), torch.full_like(s, float("nan"))), n


def posed_tae(pred, gt, valid, K, T_wc, pose_ok, frames, cons_thr=0.05, pred_min=0.1):
    """pred, gt, valid: (n,H,W) for evaluated frames `frames` (cache indices, ascending); K (65,3,3), T_wc (65,4,4);
    pairs = consecutive entries of `frames` with both poses ok.  Returns (tae, n_pairs_used, mean kept pixels)."""
    p = pred.double().clamp_min(pred_min); g = gt.double(); dev = p.device
    K = torch.as_tensor(K, dtype=torch.float64, device=dev); T = torch.as_tensor(T_wc, dtype=torch.float64, device=dev)
    ok = torch.as_tensor(pose_ok, device=dev).bool()
    fr = torch.as_tensor(frames, device=dev)
    ia = torch.arange(len(frames) - 1, device=dev); ib = ia + 1
    use = ok[fr[ia]] & ok[fr[ib]]
    ia, ib = ia[use], ib[use]
    if len(ia) == 0:
        return float("nan"), 0, 0.0
    fa, fb = fr[ia], fr[ib]
    T_ba = torch.linalg.inv(T[fb]) @ T[fa]
    T_ab = torch.linalg.inv(T_ba)
    e1, n1 = _dir_err(p[ia], p[ib], g[ia], g[ib], valid[ia], valid[ib], K[fa], K[fb], T_ba, cons_thr)
    e2, n2 = _dir_err(p[ib], p[ia], g[ib], g[ia], valid[ib], valid[ia], K[fb], K[fa], T_ab, cons_thr)
    good = (n1 > 0) & (n2 > 0)
    if not bool(good.any()):
        return float("nan"), 0, 0.0
    pair = 0.5 * (e1 + e2)[good]
    return float(pair.mean()), int(good.sum()), float((0.5 * (n1 + n2))[good].double().mean())


def gt_reproj_check(gt, valid, K, T_wc, pose_ok, frames):
    """GT self-consistency under the poses: mean over pairs of median rel. error and of fraction within 5 %."""
    g = gt.double(); dev = g.device
    K = torch.as_tensor(K, dtype=torch.float64, device=dev); T = torch.as_tensor(T_wc, dtype=torch.float64, device=dev)
    med, frac = [], []
    for i in range(len(frames) - 1):
        fa, fb = frames[i], frames[i + 1]
        if not (bool(pose_ok[fa]) and bool(pose_ok[fb])):
            continue
        T_ba = torch.linalg.inv(T[fb]) @ T[fa]
        ui, vi, zb, inb = warp(g[i:i + 1], K[fa:fa + 1], K[fb:fb + 1], T_ba[None])
        gb = _gather(g[i + 1:i + 2], vi, ui)
        keep = valid[i:i + 1] & inb & _gather(valid[i + 1:i + 2], vi, ui)
        if keep.sum() < 100:
            continue
        r = ((zb - gb).abs() / gb.clamp_min(_EPS))[keep]
        med.append(float(r.median())); frac.append(float((r <= 0.05).double().mean()))
    if not med:
        return float("nan"), float("nan"), 0
    return float(sum(med) / len(med)), float(sum(frac) / len(frac)), len(med)
