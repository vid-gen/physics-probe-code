"""VDA-B native depth: alignment / coefficients / metrics / temporal errors. All torch float64, chunked over frames, GPU or CPU.

Two alignment domains:
  'disp'  main = VDA/DepthCrafter literature protocol (Video-Depth-Anything benchmark/eval/eval.py eval_depthcrafter):
          p = clip(raw disparity, 1e-3); least squares s*p + b ~= 1/(GT+1e-8) on valid GT pixels; aligned disparity clipped
          >= 1e-3 -> depth = 1/aligned disparity -> clipped to [1e-3, 10] m; per-frame AbsRel, delta1 (max(p/g,g/p) < 1.25)
          -> frame average.
  'depth' secondary = depth domain (probe metrics.py v1.1 align_space='depth'): depth-like prediction q = 1/clip(raw, 1e-3);
          least squares s*q + b ~= GT; aligned value clamped >= 1e-6 (no upper bound); per-frame AbsRel, delta1 -> frame average.
Three coefficient types: 'oracle_window' one (s,b) per sequence fitted on all scored frames (main); 'prefix_N' fitted on the
  first N scored frames and kept fixed; 'oracle_frame' per-frame fit (upper-bound reference).
Least squares merges per-frame sufficient statistics (n, sum p, sum t, sum p^2, sum pt) = closed form of
  np.linalg.lstsq([p,1], t); degenerate cases (variance ~0 or n<2) as in metrics.py: s=0, b=mean(t).
Temporal errors:
  TAE = ext_geom.posed_tae (reprojection with GT poses; the main column masks pixels whose GT reprojection is inconsistent
        by >5%, the unmasked version is also reported), chunks of 32 pairs, pred_min=0.1 m.
  static jitter = mean |delta aligned depth| / GT over pixels of adjacent scored frames with |delta GT| <= 1% GT."""
from __future__ import annotations

import math

import numpy as np
import torch

import ext_geom as G

CLIP_P = 1e-3
MAX_DEPTH = 10.0
PRED_MIN_TAE = 0.1
CHUNK = 32
DOMAINS = ('disp', 'depth')


def _pred_target(raw, gt, domain):
    p = raw.double().clamp_min(CLIP_P)
    g = gt.double()
    if domain == 'disp':
        return p, 1.0 / (g + 1e-8)
    if domain == 'depth':
        return 1.0 / p, g
    raise ValueError(domain)


def frame_stats(raw, gt, valid, domain, chunk=CHUNK):
    """raw/gt (N,H,W) any dtype (same device), valid bool. Returns (N,5) float64: n, sum p, sum t, sum p^2, sum pt (valid pixels)."""
    out = []
    for a in range(0, raw.shape[0], chunk):
        p, t = _pred_target(raw[a:a + chunk], gt[a:a + chunk], domain)
        m = valid[a:a + chunk].double()
        t = torch.where(valid[a:a + chunk], t, torch.zeros_like(t))
        out.append(torch.stack([m.sum((1, 2)), (p * m).sum((1, 2)), (t * m).sum((1, 2)),
                                (p * p * m).sum((1, 2)), (p * t * m).sum((1, 2))], 1))
    return torch.cat(out).cpu()


def fit_from_stats(st):
    """st (5,) or (k,5) merged statistics -> (s, b)."""
    st = st.double()
    if st.dim() == 2:
        st = st.sum(0)
    n, sp, stt, spp, spt = [float(x) for x in st]
    if n < 2:
        return 0.0, (stt / n if n > 0 else 0.0)
    mp, mt = sp / n, stt / n
    var = spp - n * mp * mp
    cov = spt - n * mp * mt
    if not var > 1e-12 * n * (abs(mp) + 1.0) ** 2:
        return 0.0, mt
    s = cov / var
    return s, mt - s * mp


def coefficients(stats, scored_idx, prefixes=(1, 8, 32)):
    """stats (N,5); scored_idx scored frames (ascending, all with valid GT). Returns {coef_name: (N,2) (s,b) used per frame} and a coefficient record."""
    N = stats.shape[0]
    sc = list(scored_idx)
    res, rec = {}, {}
    s, b = fit_from_stats(stats[sc])
    res['oracle_window'] = np.tile([s, b], (N, 1)); rec['oracle_window'] = dict(scale=s, shift=b, n_frames=len(sc))
    for k in prefixes:
        pf = sc[:k]
        s, b = fit_from_stats(stats[pf])
        res[f'prefix_{k}'] = np.tile([s, b], (N, 1))
        rec[f'prefix_{k}'] = dict(scale=s, shift=b, n_frames=len(pf), frames=[int(x) for x in pf])
    pf = np.zeros((N, 2))
    for i in sc:
        pf[i] = fit_from_stats(stats[i])
    res['oracle_frame'] = pf
    rec['oracle_frame'] = dict(scale=[float(pf[i, 0]) for i in sc], shift=[float(pf[i, 1]) for i in sc], frames=[int(i) for i in sc])
    return res, rec


def aligned_depth(raw, sb, domain):
    """raw (n,H,W), sb (n,2) -> aligned depth (n,H,W) float64."""
    s = torch.as_tensor(sb[:, 0], dtype=torch.float64, device=raw.device)[:, None, None]
    b = torch.as_tensor(sb[:, 1], dtype=torch.float64, device=raw.device)[:, None, None]
    p = raw.double().clamp_min(CLIP_P)
    if domain == 'disp':
        a = (s * p + b).clamp_min(CLIP_P)
        return (1.0 / a).clamp(CLIP_P, MAX_DEPTH)
    q = 1.0 / p
    return (s * q + b).clamp_min(1e-6)


def frame_metrics(raw, gt, valid, sb, domain, chunk=CHUNK):
    """Per-frame AbsRel, delta1 (nan for frames without valid pixels). Returns numpy (N,) x2."""
    ar, d1 = [], []
    for a in range(0, raw.shape[0], chunk):
        d = aligned_depth(raw[a:a + chunk], sb[a:a + chunk], domain)
        g = gt[a:a + chunk].double(); m = valid[a:a + chunk]
        n = m.sum((1, 2)).double()
        e = torch.where(m, (d - g).abs() / g.clamp_min(1e-12), torch.zeros_like(d)).sum((1, 2))
        ratio = torch.maximum(d / g.clamp_min(1e-12), g / d)
        h = torch.where(m, (ratio < 1.25).double(), torch.zeros_like(d)).sum((1, 2))
        nan = torch.full_like(n, float('nan'))
        ar.append(torch.where(n > 0, e / n.clamp_min(1), nan)); d1.append(torch.where(n > 0, h / n.clamp_min(1), nan))
    return torch.cat(ar).cpu().numpy(), torch.cat(d1).cpu().numpy()


def posed_tae_chunked(depth_fn, gt, valid, K, T_wc, pose_ok, frames, cons_thr=0.05, pred_min=PRED_MIN_TAE, chunk=CHUNK):
    """Same definition as ext_geom.posed_tae (adjacent scored frame pairs, both directions averaged), computed in chunks.
    depth_fn(idx_list) -> aligned depth (len,H,W) float64 (same device). frames = scored frame indices (ascending).
    Returns (tae, n_pairs, mean_kept_px, per_pair array[(fa,fb,err)])."""
    dev = gt.device
    Kt = torch.as_tensor(np.broadcast_to(K, (len(pose_ok), 3, 3)).copy(), dtype=torch.float64, device=dev)
    T = torch.as_tensor(T_wc, dtype=torch.float64, device=dev)
    fr = [int(f) for f in frames]
    pairs = [(fr[i], fr[i + 1]) for i in range(len(fr) - 1) if pose_ok[fr[i]] and pose_ok[fr[i + 1]]]
    errs, kept, rows = [], [], []
    for a in range(0, len(pairs), chunk):
        pc = pairs[a:a + chunk]
        fa = [x for x, _ in pc]; fb = [y for _, y in pc]
        pa = depth_fn(fa).clamp_min(pred_min); pb = depth_fn(fb).clamp_min(pred_min)
        ga, gb = gt[fa].double(), gt[fb].double()
        va, vb = valid[fa], valid[fb]
        T_ba = torch.linalg.inv(T[fb]) @ T[fa]
        T_ab = torch.linalg.inv(T_ba)
        e1, n1 = G._dir_err(pa, pb, ga, gb, va, vb, Kt[fa], Kt[fb], T_ba, cons_thr)
        e2, n2 = G._dir_err(pb, pa, gb, ga, vb, va, Kt[fb], Kt[fa], T_ab, cons_thr)
        good = (n1 > 0) & (n2 > 0)
        pe = 0.5 * (e1 + e2)
        for j in range(len(pc)):
            if bool(good[j]):
                errs.append(float(pe[j])); kept.append(float(0.5 * (n1[j] + n2[j])))
                rows.append((pc[j][0], pc[j][1], float(pe[j])))
    if not errs:
        return float('nan'), 0, 0.0, rows
    return float(np.mean(errs)), len(errs), float(np.mean(kept)), rows


class TaePairs:
    """Fast posed TAE: the GT consistency mask (independent of the prediction) is cached per frame pair; each prediction needs
    one reprojection per direction and yields both the masked (cons_thr=0.05) and unmasked TAE. Same definition as
    ext_geom.posed_tae (unit test agreement 1e-12)."""

    def __init__(self, gt, valid, K, T_wc, pose_ok, frames, cons_thr=0.05, chunk=CHUNK):
        dev = gt.device
        self.gt, self.valid, self.chunk = gt, valid, chunk
        fr = [int(f) for f in frames]
        self.pairs = [(fr[i], fr[i + 1]) for i in range(len(fr) - 1) if pose_ok[fr[i]] and pose_ok[fr[i + 1]]]
        self.K = torch.as_tensor(K, dtype=torch.float64, device=dev)
        T = torch.as_tensor(T_wc, dtype=torch.float64, device=dev)
        self.Tba, self.cons_ab, self.cons_ba = [], [], []
        for a in range(0, len(self.pairs), chunk):
            pc = self.pairs[a:a + chunk]
            fa = [x for x, _ in pc]; fb = [y for _, y in pc]
            T_ba = torch.linalg.inv(T[fb]) @ T[fa]
            self.Tba.append(T_ba)
            Kb = self.K[None].expand(len(pc), 3, 3)
            for (s_, d_, Tm, store) in ((fa, fb, T_ba, self.cons_ab), (fb, fa, torch.linalg.inv(T_ba), self.cons_ba)):
                gs, gd = gt[s_].double(), gt[d_].double()
                gu, gv, gz, ginb = G.warp(gs, Kb, Kb, Tm)
                gb = G._gather(gd, gv, gu)
                store.append(ginb & G._gather(valid[d_], gv, gu) & ((gz - gb).abs() <= cons_thr * gb.clamp_min(G._EPS)))

    def _dir(self, p_s, p_d, v_s, v_d, Tm, cons):
        Kb = self.K[None].expand(p_s.shape[0], 3, 3)
        ui, vi, zb, inb = G.warp(p_s, Kb, Kb, Tm)
        pd = G._gather(p_d, vi, ui)
        keep = v_s & inb & G._gather(v_d, vi, ui)
        e = (zb - pd).abs() / pd.clamp_min(G._EPS)
        out = []
        for k in (keep & cons, keep):
            n = k.sum((1, 2)); s = (e * k).sum((1, 2))
            out.append((torch.where(n > 0, s / n.clamp_min(1), torch.full_like(s, float('nan'))), n))
        return out

    def __call__(self, depth_fn, pred_min=PRED_MIN_TAE):
        """Returns dict(tae, tae_unmasked, n_pairs, kept_px, n_pairs_unmasked)."""
        res = {0: ([], []), 1: ([], [])}
        for c, a in enumerate(range(0, len(self.pairs), self.chunk)):
            pc = self.pairs[a:a + self.chunk]
            fa = [x for x, _ in pc]; fb = [y for _, y in pc]
            pa = depth_fn(fa).clamp_min(pred_min); pb = depth_fn(fb).clamp_min(pred_min)
            va, vb = self.valid[fa], self.valid[fb]
            r1 = self._dir(pa, pb, va, vb, self.Tba[c], self.cons_ab[c])
            r2 = self._dir(pb, pa, vb, va, torch.linalg.inv(self.Tba[c]), self.cons_ba[c])
            for m in (0, 1):
                (e1, n1), (e2, n2) = r1[m], r2[m]
                good = (n1 > 0) & (n2 > 0)
                res[m][0].extend((0.5 * (e1 + e2))[good].tolist()); res[m][1].extend((0.5 * (n1 + n2))[good].double().tolist())
        f = lambda v: float(np.mean(v)) if v else float('nan')
        return dict(tae=f(res[0][0]), n_pairs=len(res[0][0]), kept_px=f(res[0][1]),
                    tae_unmasked=f(res[1][0]), n_pairs_unmasked=len(res[1][0]))


def static_jitter_chunked(depth_fn, gt, valid, frames, rel_tol=0.01, chunk=CHUNK):
    """Same definition as static_jitter_rel (adjacent scored frame pairs, same pixel), averaged over all (pair, pixel)."""
    fr = [int(f) for f in frames]
    s, n = 0.0, 0
    for a in range(0, len(fr) - 1, chunk):
        ia = fr[a:a + chunk + 1]
        if len(ia) < 2:
            break
        p = depth_fn(ia); g = gt[ia].double(); v = valid[ia]
        keep = v[:-1] & v[1:] & ((g[1:] - g[:-1]).abs() <= rel_tol * g[:-1])
        d = (p[1:] - p[:-1]).abs() / g[:-1].clamp_min(1e-6)
        s += float(d[keep].sum()); n += int(keep.sum())
    return s / n if n else float('nan')


def gt_reproj_check(gt, valid, K, T_wc, pose_ok, frames, max_pairs=200):
    """Pose self-check: relative error of the GT reprojected to the next scored frame with the poses (mean of medians,
    mean fraction <=5%). At most max_pairs pairs, uniformly spaced."""
    dev = gt.device
    fr = [int(f) for f in frames]
    pairs = [(fr[i], fr[i + 1]) for i in range(len(fr) - 1) if pose_ok[fr[i]] and pose_ok[fr[i + 1]]]
    if len(pairs) > max_pairs:
        sel = np.unique(np.linspace(0, len(pairs) - 1, max_pairs).round().astype(int))
        pairs = [pairs[i] for i in sel]
    Kt = torch.as_tensor(K, dtype=torch.float64, device=dev)[None]
    T = torch.as_tensor(T_wc, dtype=torch.float64, device=dev)
    med, frac = [], []
    for fa, fb in pairs:
        T_ba = (torch.linalg.inv(T[fb]) @ T[fa])[None]
        g_a = gt[fa:fa + 1].double(); g_b = gt[fb:fb + 1].double()
        ui, vi, zb, inb = G.warp(g_a, Kt, Kt, T_ba)
        gb = G._gather(g_b, vi, ui)
        keep = valid[fa:fa + 1] & inb & G._gather(valid[fb:fb + 1], vi, ui)
        if keep.sum() < 100:
            continue
        r = ((zb - gb).abs() / gb.clamp_min(1e-6))[keep]
        med.append(float(r.median())); frac.append(float((r <= 0.05).double().mean()))
    if not med:
        return dict(median_rel=float('nan'), frac_within5=float('nan'), n_pairs=0)
    return dict(median_rel=float(np.mean(med)), frac_within5=float(np.mean(frac)), n_pairs=len(med))


def nanmean(x):
    x = np.asarray(x, float)
    return float(np.nanmean(x)) if np.isfinite(x).any() else float('nan')
