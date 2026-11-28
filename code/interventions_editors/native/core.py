"""Native-predictor intervention experiment: token-level LEACE on the V-JEPA 2.1 ViT-L native predictor (Genesis main set).

Model path = release native predictor code (copied to native_core.py, unchanged):
  encoder(x, masks=[visible]) -> z (1, 9216, 1024) context tokens  ->  predictor(z, [visible], [future]) -> (1, 9216, 1664).
Clip layout (64 frames, 32 fps): clip = video frames 1..64, so the 32 context frames are 1..32 and end exactly at the
last observed frame (32, t = 1 s, the frame every 'terminal' label refers to); predicted tokens cover frames 33..64,
i.e. the 1 s future of the future_* labels. Frame 0 is dropped.  Future frames never reach the first transformer
block (same mask path as native_core.predict_prefix; checked bitwise in smoke).
All heavy linear algebra in torch fp64 on GPU.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
sys.dont_write_bytecode = True
import os as _os
_HERE_RELEASE = Path(__file__).resolve().parent
_RELEASE_ROOT = _HERE_RELEASE.parents[2]
DATA_ROOT = Path(_os.environ.get('DATA_ROOT', 'data'))
MODEL_ROOT = Path(_os.environ.get('MODEL_ROOT', 'models'))
OUTPUT_ROOT = Path(_os.environ.get('OUTPUT_ROOT', 'outputs'))
T = OUTPUT_ROOT
PKG = Path(_os.environ.get('GENESIS_MAIN_ROOT', DATA_ROOT / 'genesis_main'))
NATIVE = _HERE_RELEASE
LABELS = Path(_os.environ.get('GENESIS_EDIT_LABELS', _RELEASE_ROOT / 'manifests' / 'interventions_editors' / 'labels_genesis_v1.csv'))
FEAT = OUTPUT_ROOT / 'features' / 'genesis' / 'vjepa21_vitl_native_tokens'
RES = OUTPUT_ROOT / 'results' / 'native_vjepa21_interventions'
SEEDS = [91801, 91802, 91803]
ALPHAS = [.001, .01, .1, 1., 10., 100., 1000.]
TT, HH, WW = 16, 24, 24
NTOK = TT * HH * WW

SCENES = {
    'friction': dict(task='friction', future=['future_displacement'],
                     vars=dict(friction_mu='param', speed_terminal='state', end_position_y='irrelevant',
                               future_displacement='oracle')),
    'rotation': dict(task='rotation', future=['future_angle', 'future_angle_abs'],
                     vars=dict(damping_c='param', omega_terminal='state', omega_terminal_abs='state_abs',
                               end_sin2yaw='irrelevant', future_angle='oracle', future_angle_abs='oracle')),
}
P14 = Path(_os.environ.get('GENESIS_DECORRELATED_ROOT', DATA_ROOT / 'genesis_decorrelated'))
SCENES['friction_p14'] = dict(task='friction', future=['future_displacement'],
                              vars=dict(friction_mu='param', speed_terminal='state', end_position_y='irrelevant',
                                        future_displacement='oracle'),
                              labels=Path(_os.environ.get('GENESIS_DECORRELATED_LABELS', _RELEASE_ROOT / 'manifests' / 'interventions_editors' / 'decorrelated_supplement' / 'labels_decorrelated.csv')),
                              manifest=Path(_os.environ.get('GENESIS_DECORRELATED_MANIFEST', _RELEASE_ROOT / 'manifests' / 'interventions_editors' / 'decorrelated_supplement' / 'manifest_decorrelated.json')), data=P14 / 'data')
CONTROL_ROLES = ('param', 'state')
DOSES = [0., .25, .5, .75, 1.]

if str(NATIVE) not in sys.path:
    sys.path.insert(0, str(NATIVE))



BCOLS = dict(friction_mu='mu', damping_c='damping', speed_terminal='terminal_speed', omega_terminal='omega_terminal',
             omega_terminal_abs='omega_terminal_abs', end_position_x='end_x', end_position_y='end_y',
             end_sin2yaw='end_yaw_sin', end_cos2yaw='end_yaw_cos', future_displacement='future_displacement',
             future_angle='future_angle', mass_log10='mass_log10')


def label_rows(scene):
    task = SCENES[scene]['task']
    with open(SCENES[scene].get('labels', LABELS)) as f:
        src = [r for r in csv.DictReader(f) if r['task'] == task]
    rows = []
    for r in src:
        if task == 'rotation':
            assert r['yaw_sym'] == '2'
        x = dict(episode_id=r['episode_id'], task=r['task'], group=r['group'], trajectory_id=r['trajectory_id'],
                 **{s: r[s] for s in ('split_91801', 'split_91802', 'split_91803')})
        x.update({k: float(r[b]) for k, b in BCOLS.items() if b in r})
        if 'future_angle' in x:
            x['future_angle_abs'] = abs(x['future_angle'])
        missing = [v for v in list(SCENES[scene]['vars']) + SCENES[scene]['future'] if v not in x]
        assert not missing, (scene, missing)
        rows.append(x)
    return rows


def manifest_sha(scene=None):
    path = SCENES.get(scene, {}).get('manifest', PKG / 'locked_manifest.json')
    m = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    return {r['episode_id']: r['video_sha'] for r in m}


def file_sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for part in iter(lambda: f.read(8 << 20), b''):
            h.update(part)
    return h.hexdigest()


def load_clip(task, episode_id, sha=None, root=None):
    p = (PKG / 'data' if root is None else Path(root)) / task / episode_id / 'video.npz'
    with np.load(p, allow_pickle=False) as d:
        rgb, mask = d['rgb'], d['target_mask']
    assert rgb.shape == (65, 384, 384, 3) and rgb.dtype == np.uint8
    return rgb[1:65].copy(), mask[1:65].astype(bool)


def token_coverage(mask32):
    """(32, 384, 384) bool -> (16*576,) float coverage per (2,16,16) tubelet token."""
    m = mask32.reshape(TT, 2, HH, 16, WW, 16).mean(axis=(1, 3, 5))
    return m.reshape(-1).astype(np.float32)


def split_masks(rows, seed):
    names = np.array([r[f'split_{seed}'] for r in rows])
    tr, va, te = (names == n for n in ('train', 'val', 'test'))
    g = np.array([r['group'] for r in rows])
    for a, b in ((tr, va), (tr, te), (va, te)):
        assert not set(g[a]) & set(g[b])
    return tr, va, te



def load_student(device='cuda'):
    import native_core as core
    return core.load_student('vjepa21_vitl', device=device)


def masks(device):
    import native_core as core
    return core.make_masks(device=device)


def encode(encoder, rgb64):
    """Context tokens z exactly as native_core.predict_prefix (mode='ordered')."""
    import torch
    import native_core as core
    device = next(encoder.parameters()).device
    visible, _ = masks(device)
    x = core.normalize_rgb(core.context_rgb(rgb64, 'ordered'), device)
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        z = encoder(x, masks=[visible])
    return z


def predict(predictor, z):
    """z (B, 9216, 1024) any float dtype -> predicted future tokens (B, 9216, 1664)."""
    import torch
    device = z.device
    visible, future = masks(device)
    B = z.shape[0]
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        p, _ = predictor(z, [visible.expand(B, -1)], [future.expand(B, -1)], mask_index=1)
    return p



PRED_POOLS = ('global', 'late', 'time4', 'grid3', 'ctxobj')
CTX_POOLS = ('global', 'obj', 'late_obj')


def pool_pred(p, ctx_last_cov):
    """p (B, 9216, 1664) -> dict of (B, D) float32.  ctx_last_cov: (B, 576) object coverage of the last context
    tubelet (frames 31-32 of the video; visible, no future information)."""
    import torch
    B = p.shape[0]
    x = p.float().reshape(B, TT, HH, WW, -1)
    out = {'global': x.mean((1, 2, 3)), 'late': x[:, TT // 2:].mean((1, 2, 3)),
           'time4': x.reshape(B, 4, TT // 4, HH, WW, -1).mean((2, 3, 4)).reshape(B, -1),
           'grid3': x.mean(1).reshape(B, 3, HH // 3, 3, WW // 3, -1).mean((2, 4)).reshape(B, -1)}
    w = ctx_last_cov.float().reshape(B, 1, HH, WW, 1)
    w = w / w.sum((2, 3), keepdim=True).clamp_min(1e-12)
    out['ctxobj'] = (x * w).sum((2, 3)).mean(1)
    return out


def pool_ctx(z, ctx_cov):
    """z (B, 9216, 1024) -> dict of (B, 1024): global mean, object-coverage weighted mean (all 16 tubelets),
    object-weighted mean over the last 4 tubelets."""
    B = z.shape[0]
    x = z.float()
    w = ctx_cov.float().reshape(B, -1, 1)
    obj = (x * w).sum(1) / w.sum(1).clamp_min(1e-12)
    xl = x.reshape(B, TT, HH * WW, -1)[:, -4:].reshape(B, -1, x.shape[-1])
    wl = w.reshape(B, TT, HH * WW, 1)[:, -4:].reshape(B, -1, 1)
    late = (xl * wl).sum(1) / wl.sum(1).clamp_min(1e-12)
    return {'global': x.mean(1), 'obj': obj, 'late_obj': late}



def _rep_fit(x):
    import torch
    mean = x.mean(0)
    scale = x.std(0, unbiased=False)
    scale = torch.where(scale < 1e-12, torch.ones_like(scale), scale)
    z = (x - mean) / scale
    _, _, vt = torch.linalg.svd(z, full_matrices=False)
    comps = vt[:min(16, len(x) - 1, x.shape[1])]
    return mean, scale, comps


def _rep_tf(rep, x):
    mean, scale, comps = rep
    return ((x - mean) / scale) @ comps.T


def _ridge(z, y, alpha):
    import torch
    mean = z.mean(0)
    u, s, vt = torch.linalg.svd(z - mean, full_matrices=False)
    ym = y.mean(0)
    w = vt.T @ ((s / (s * s + alpha)) * (u.T @ (y - ym)))
    return mean, ym, w


def fit_head(variants, y, tr, va, device='cuda'):
    """run_feature rule (pca16, ridge): per variant fit preprocessing on train, choose alpha by val MSE, refit
    preprocessing + ridge on train+val; choose variant by (val_loss, variant index, alpha).
    variants: list of (name, X (N,D) array); y (N,). Returns dict head (numpy) + selection info."""
    import torch
    y_t = torch.as_tensor(np.asarray(y, float), dtype=torch.float64, device=device)
    tr_t, va_t = torch.as_tensor(tr, device=device), torch.as_tensor(va, device=device)
    dev_t = tr_t | va_t
    best, grid = None, []
    for li, (name, X) in enumerate(variants):
        x = torch.as_tensor(np.asarray(X), dtype=torch.float64, device=device)
        rep = _rep_fit(x[tr_t])
        z = _rep_tf(rep, x)
        settings = []
        for a in ALPHAS:
            m, ym, w = _ridge(z[tr_t], y_t[tr_t], a)
            p = (z[va_t] - m) @ w + ym
            settings.append(dict(variant=name, layer=li + 1, alpha=a, val_loss=float(((p - y_t[va_t]) ** 2).mean())))
        grid += settings
        st = min(settings, key=lambda s: (s['val_loss'], s['alpha']))
        rep2 = _rep_fit(x[dev_t])
        z2 = _rep_tf(rep2, x)
        m, ym, w = _ridge(z2[dev_t], y_t[dev_t], st['alpha'])
        key = (st['val_loss'], li + 1, st['alpha'])
        if best is None or key < best[0]:
            best = (key, st, rep2, (m, ym, w))
    _, st, rep2, (m, ym, w) = best
    yv = y_t[va_t]
    head = dict(variant=st['variant'], alpha=st['alpha'], val_loss=st['val_loss'],
                val_r2=1 - st['val_loss'] / float(((yv - yv.mean()) ** 2).mean()),
                pp_mean=rep2[0].cpu().numpy(), pp_scale=rep2[1].cpu().numpy(), components=rep2[2].cpu().numpy(),
                mean=m.cpu().numpy(), intercept=float(ym), weight=w.cpu().numpy())
    return head, grid


def head_predict(head, X):
    X = np.asarray(X, float)
    z = ((X - head['pp_mean']) / head['pp_scale']) @ head['components'].T
    return (z - head['mean']) @ head['weight'] + head['intercept']


def r2(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    d = float(np.sum((y - y.mean()) ** 2))
    return float(1 - np.sum((y - p) ** 2) / d) if d > 1e-18 else None


def swap_metrics(y, base, p, donor):
    """interventions.swap_metrics (physics_bl_comparison_20260922), verbatim logic."""
    desired = y[donor] - y
    change = p - base
    valid = np.abs(desired) > 1e-9
    return dict(donor_mae=float(np.mean(abs(p - y[donor]))), original_donor_mae=float(np.mean(abs(base - y[donor]))),
                direction_accuracy=float(np.mean(change[valid] * desired[valid] > 0)) if valid.any() else None,
                change_mae=float(np.mean(abs(change - desired))))



class TokenStats:
    """Dev-set (weighted) token moments.  Every context token of every dev video is one sample labelled with its
    video's value; token weight w = 1 ('all') or w = object coverage of the token ('obj', primary: the concept and
    future heads read object-pooled features, and with w = 1 the ~99% background tokens dominate the statistics)."""

    def __init__(self, zs, weights=None, device='cuda'):
        import torch
        d = zs[0].shape[-1]
        s = torch.zeros(d, dtype=torch.float64, device=device)
        S = torch.zeros(d, d, dtype=torch.float64, device=device)
        sums, Ws = [], []
        self.n_tok, self.n_tok_pos = 0, 0
        for i, z in enumerate(zs):
            x = z.reshape(-1, d).to(device=device, dtype=torch.float64)
            w = (torch.ones(len(x), dtype=torch.float64, device=device) if weights is None
                 else weights[i].reshape(-1).to(device=device, dtype=torch.float64))
            s += w @ x
            S += (x * w[:, None]).T @ x
            sums.append(w @ x)
            Ws.append(w.sum())
            self.n_tok += len(x)
            self.n_tok_pos += int((w > 0).sum())
        self.W = torch.stack(Ws)
        self.video_sums = torch.stack(sums)
        Wt = self.W.sum()
        self.mean = s / Wt
        self.cov = S / Wt - torch.outer(self.mean, self.mean)
        self.cov = (self.cov + self.cov.T) / 2
        lam, V = torch.linalg.eigh(self.cov)
        keep = lam > 1e-12 * lam.max()
        self.lam, self.V = lam[keep], V[:, keep]
        self.rank = int(keep.sum())
        self.cond = float(self.lam.max() / self.lam.min())

    def _cross(self, sums, y):
        import torch
        y = torch.as_tensor(np.asarray(y, float), dtype=torch.float64, device=self.mean.device)
        yc = y - (self.W * y).sum() / self.W.sum()
        return ((sums - self.W[:, None] * self.mean) * yc[:, None]).sum(0) / self.W.sum()

    def fit(self, y):
        """Rank-1 LEACE for scalar per-video labels y (n_dev,): returns (mean, a, b) with component(x) = ((x-mean)@a) b^T,
        identical algebra to edit_math.LeaceBasis (a = V lam^-1/2 q, b = V lam^1/2 q, q = unit whitened cross-cov)."""
        cross = self._cross(self.video_sums, y)
        wc = (self.V.T @ cross) / self.lam.sqrt()
        nrm = wc.norm()
        if float(nrm) <= 1e-14:
            return None
        q = wc / nrm
        a = self.V @ (q / self.lam.sqrt())
        b = self.V @ (q * self.lam.sqrt())
        return self.mean.clone(), a, b

    def check(self, eraser, y):
        """||weighted token cross-covariance after erasure|| / before (should be ~0), and a.b (should be 1)."""
        mean, a, b = eraser
        sm = self.video_sums
        erased = sm - ((sm - self.W[:, None] * mean) @ a)[:, None] * b[None]
        return float(self._cross(erased, y).norm() / self._cross(sm, y).norm()), float(a @ b)


def component(eraser, z):
    """z (..., d) float -> concept component, float64 math, returned float32."""
    import torch
    mean, a, b = eraser
    zz = z.to(torch.float64)
    return (((zz - mean) @ a)[..., None] * b).float()


def random_delta(x_src, ref_delta, direction):
    """Token-level copy of edit_math.random_delta: project source onto the unit direction, rescale every token's
    projection to the norm of the reference (real-edit) delta of the same token.  x_src, ref_delta: (N, d) fp64."""
    import torch
    target = ref_delta.norm(dim=1)
    proj = (x_src @ direction)[:, None] * direction[None]
    nrm = proj.norm(dim=1)
    zero = nrm == 0
    if bool(zero.any()):
        proj[zero] = direction[None]
        nrm = proj.norm(dim=1)
    return proj * (target / nrm)[:, None]


def save_npz(path, **kw):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp, **kw)
    tmp.replace(path)


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=float), encoding='utf-8')
    tmp.replace(path)
