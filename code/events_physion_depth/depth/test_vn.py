"""Unit test (fake outputs, CPU): alignment / coefficients / metrics / TAE / jitter against reference implementations. python test_vn.py"""
import sys
import numpy as np
import torch

sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import vn_metrics as M
import metrics_src as MS
import ext_geom as G

torch.manual_seed(0)
rng = np.random.default_rng(0)
N, H, W = 12, 48, 64
gt = torch.from_numpy(rng.uniform(0.5, 9.5, (N, H, W)))
gt[:, :5] = 0
gt[3] = 0
gt[5, 10:20, 10:20] = 12.0
valid = (gt > 1e-3) & (gt <= 10)
gt = torch.where(valid, gt, torch.zeros_like(gt))
raw = (1.0 / gt.clamp_min(0.3)) * 3.7 + 0.21 + torch.from_numpy(rng.normal(0, 0.05, (N, H, W)))
raw = raw.clamp_min(0).float()
scored = [i for i in range(N) if valid[i].any()]
res = {}


def vda_eval_ref(infs, gts, vm):
    """Core of eval_depthcrafter in Video-Depth-Anything benchmark/eval/eval.py (numpy, unchanged)."""
    gt_disp_masked = 1. / (gts[vm].reshape((-1, 1)).astype(np.float64) + 1e-8)
    infs = np.clip(infs, a_min=1e-3, a_max=None)
    pdm = infs[vm].reshape((-1, 1)).astype(np.float64)
    A = np.concatenate([pdm, np.ones_like(pdm)], axis=-1)
    X = np.linalg.lstsq(A, gt_disp_masked, rcond=None)[0]
    scale, shift = X
    al = np.clip(scale * infs + shift, 1e-3, None)
    pd = np.clip(1.0 / al, 1e-3, 10.0)
    keep = vm.sum((1, 2)) > 0
    ar, d1 = [], []
    for i in np.where(keep)[0]:
        m = vm[i]
        ar.append(np.mean(np.abs(pd[i][m] - gts[i][m]) / gts[i][m]))
        r = np.maximum(pd[i][m] / gts[i][m], gts[i][m] / pd[i][m]); d1.append(np.mean(r < 1.25))
    return float(np.mean(ar)), float(np.mean(d1)), float(scale[0]), float(shift[0])


st = M.frame_stats(raw, gt, valid, 'disp')
cf, rec = M.coefficients(st, scored)
ar, d1 = M.frame_metrics(raw, gt, valid, cf['oracle_window'], 'disp')
ref = vda_eval_ref(raw.double().numpy(), gt.numpy(), valid.numpy())
res['disp_window_absrel'] = abs(M.nanmean(ar[scored]) - ref[0])
res['disp_window_d1'] = abs(M.nanmean(d1[scored]) - ref[1])
res['disp_window_scale'] = abs(rec['oracle_window']['scale'] - ref[2])
pf = scored[:8]
ref_p = vda_eval_ref(raw[pf].double().numpy(), gt[pf].numpy(), valid[pf].numpy())
res['disp_prefix8_scale'] = abs(rec['prefix_8']['scale'] - ref_p[2]) + abs(rec['prefix_8']['shift'] - ref_p[3])
q = 1.0 / raw.double().clamp_min(1e-3)
st2 = M.frame_stats(raw, gt, valid, 'depth')
cf2, rec2 = M.coefficients(st2, scored)
ar2, d12 = M.frame_metrics(raw, gt, valid, cf2['oracle_window'], 'depth')
r = MS.depth_metrics(q[scored], gt[scored], valid[scored], align='sequence', align_space='depth')
res['depth_window_absrel'] = float(np.max(np.abs(ar2[scored] - r['abs_rel'].numpy())))
res['depth_window_d1'] = float(np.max(np.abs(d12[scored] - r['delta_1.25'].numpy())))
ar3, d13 = M.frame_metrics(raw, gt, valid, cf2['oracle_frame'], 'depth')
r = MS.depth_metrics(q[scored], gt[scored], valid[scored], align='image', align_space='depth')
res['depth_frame_absrel'] = float(np.max(np.abs(ar3[scored] - r['abs_rel'].numpy())))
res['depth_frame_d1'] = float(np.max(np.abs(d13[scored] - r['delta_1.25'].numpy())))
ar4, _ = M.frame_metrics(raw, gt, valid, cf['oracle_frame'], 'disp')
res['disp_frame_absrel'] = max(abs(ar4[i] - vda_eval_ref(raw[i:i + 1].double().numpy(), gt[i:i + 1].numpy(), valid[i:i + 1].numpy())[0]) for i in scored)
res['nogt_nan'] = 0.0 if np.isnan(ar[3]) else 1.0
K = np.array([[60.0, 0, 31.5], [0, 60.0, 23.5], [0, 0, 1]])
T = np.tile(np.eye(4), (N, 1, 1))
for i in range(N):
    T[i, :3, 3] = [0.01 * i, 0.005 * i, 0.002 * i]
ok = np.ones(N, bool); ok[7] = False
al = M.aligned_depth(raw, cf['oracle_window'], 'disp')
fn = lambda idx: al[idx]
for cons in (0.05, None):
    t1 = M.posed_tae_chunked(fn, gt, valid, K, T, ok, scored, cons_thr=cons, chunk=3)
    t0 = G.posed_tae(al[scored], gt[scored], valid[scored], np.tile(K, (N, 1, 1)), T, ok, scored, cons_thr=cons, pred_min=0.1)
    res[f'tae_cons{cons}'] = abs(t1[0] - t0[0]) + abs(t1[1] - t0[1]) if np.isfinite(t0[0]) and t0[1] > 5 else 1.0
    print('tae', cons, t1[:3])


def static_jitter_rel(pred, gt, valid, rel_tol=0.01):
    p, g = pred.double(), gt.double()
    keep = valid[:-1] & valid[1:] & ((g[1:] - g[:-1]).abs() <= rel_tol * g[:-1])
    d = (p[1:] - p[:-1]).abs() / g[:-1].clamp_min(1e-6)
    n = keep.sum()
    return float(d[keep].mean()) if n else float("nan")


gt_j = gt.clone(); gt_j[1:] = torch.where(valid[1:] & valid[:-1], gt[0:1].expand_as(gt[1:]) * 1.005, gt[1:])
tp = M.TaePairs(gt, valid, K, T, ok, scored, chunk=5)(fn)
t0m = G.posed_tae(al[scored], gt[scored], valid[scored], np.tile(K, (N, 1, 1)), T, ok, scored, cons_thr=0.05, pred_min=0.1)
t0u = G.posed_tae(al[scored], gt[scored], valid[scored], np.tile(K, (N, 1, 1)), T, ok, scored, cons_thr=None, pred_min=0.1)
res['taepairs'] = abs(tp['tae'] - t0m[0]) + abs(tp['tae_unmasked'] - t0u[0]) + abs(tp['n_pairs'] - t0m[1]) + abs(tp['kept_px'] - t0m[2])
res['jitter'] = abs(M.static_jitter_chunked(fn, gt_j, valid, scored, chunk=4) - static_jitter_rel(al[scored], gt_j[scored], valid[scored]))
bad = {k: v for k, v in res.items() if not (v <= 1e-9)}
print({k: f'{v:.2e}' for k, v in res.items()})
print('PASS' if not bad else f'FAIL {bad}')
sys.exit(1 if bad else 0)
