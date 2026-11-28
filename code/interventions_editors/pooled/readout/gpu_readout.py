"""GPU torch fp64 port of readouts.run_feature (genesis_protocol/physics_clearcontrast/readouts.py:199-298).

Only the linear algebra moves to the GPU (per-layer standardisation + PCA16 via SVD, the SVD of the 16-d scores and the
Ridge closed form for all 7 alphas, batched over layers).  Everything else is the original code, called unchanged:
split_masks, y_for, fit_classifier (sklearn Logistic on CPU, contact only), metric, bootstrap, constant_prediction,
dump, sha.  Selection rules are copied verbatim: per layer min (val_loss, alpha); across layers min (val_loss, layer, alpha).
Output layout and file contents are identical to the original (locked_head.npz, predictions.npz, summary.json,
validation_grid.json); summary.json gets one extra key 'readout_impl'.
Aligned against the CPU original on synthetic and real features (alignment scripts not released).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from pkgbridge import pkg

IMPL = 'GPU torch fp64 port of readouts.run_feature (same selection/refit; Logistic + metrics on CPU original)'


class _Prep:
    """Same attributes as probe_math.Representation after fit (mean, scale, components)."""

    def __init__(self, mean, scale, components):
        self.mean, self.scale, self.components = mean, scale, components


def _rep_fit(X, k_req=16):
    """X: (L, n, D) fp64 on device.  Representation.fit(x, 'pca16') for every layer at once.
    k_req = K of 'pcaK'; k_req=None -> 'raw' (standardisation only, identity components)."""
    n, D = X.shape[1], X.shape[2]
    mean = X.mean(1)
    scale = X.std(1, correction=0)
    scale = torch.where(scale < 1e-12, torch.ones_like(scale), scale)
    if k_req is None:
        return mean, scale, None
    Z = (X - mean[:, None]) / scale[:, None]
    _, _, vh = torch.linalg.svd(Z, full_matrices=False)
    k = min(k_req, n - 1, D)
    return mean, scale, vh[:, :k]


def _space_k(space):
    if space == 'raw':
        return None
    assert space.startswith('pca') and space[3:].isdigit(), space
    return int(space[3:])


def _decomp(Z):
    """probe_math.decomposition for (L, n, k)."""
    m = Z.mean(1)
    u, s, vh = torch.linalg.svd(Z - m[:, None], full_matrices=False)
    return m, u, s, vh


def _ridge_all(factor, y, alphas):
    """fit_decomposed for every alpha: returns mean (L,k), ym, weights (A, L, k[,2])."""
    m, u, s, vh = factor
    ym = y.mean(0)
    yc = y - ym
    if y.ndim == 1:
        uy = torch.einsum('lnk,n->lk', u, yc)
    else:
        uy = torch.einsum('lnk,nc->lkc', u, yc)
    a = torch.as_tensor(alphas, dtype=s.dtype, device=s.device)
    shrink = s[None] / (s[None] ** 2 + a[:, None, None])
    if y.ndim == 1:
        w = torch.einsum('lkj,alk->alj', vh, shrink * uy[None])
    else:
        w = torch.einsum('lkj,alkc->aljc', vh, shrink[..., None] * uy[None])
    return m, ym, w


def _predict(Z, m, ym, w):
    """regress_predict for (L,N,k) inputs and (A,L,k[,2]) weights -> (A,L,N[,2])."""
    zc = Z - m[:, None]
    if w.ndim == 3:
        return torch.einsum('lnk,alk->aln', zc, w) + ym
    return torch.einsum('lnk,alkc->alnc', zc, w) + ym


def run_feature_gpu(rows, x, task, seed, space, mode, *, repetitions=1000, output_root, device=None, save_all_layer_heads=False):
    ns = pkg()
    R, M = ns['R'], ns['M']
    kq = _space_k(space)
    output = Path(output_root) / f'{task}_{seed}_{space}_{mode}'
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'summary.json').exists():
        return json.loads((output / 'summary.json').read_text())
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    train, val, test = R.split_masks(rows, seed)
    dev = train | val
    groups = np.array([str(row['group']) for row in rows])
    labels = {target: R.y_for(rows, target) for target in R.TARGETS[task]}
    if task == 'direction':
        directions = np.round(np.arctan2(labels['direction'][:, 1], labels['direction'][:, 0]), 8)
        assert len(np.unique(directions)) >= 16, 'the direction task needs at least 16 distinct directions'
        assert not set(directions[dev]) & set(directions[test]), 'test directions must not occur in the development set'
    x = np.asarray(x, dtype=np.float64)
    assert x.ndim == 3 and x.shape[0] == len(rows) and np.isfinite(x).all(), x.shape
    grids = {target: [] for target in labels}
    curves = {target: [] for target in labels}
    best, skipped = {}, {}
    for target, y in labels.items():
        if np.sum((y[train] - y[train].mean(0)) ** 2) < 1e-18:
            skipped[target] = 'training labels have no variance; this quantity cannot be tested and no spurious R^2 is reported'
    L = x.shape[1]
    tr_i, va_i, dv_i = (torch.as_tensor(np.flatnonzero(b), device=device) for b in (train, val, dev))
    with torch.no_grad():
        X = torch.as_tensor(np.ascontiguousarray(x.transpose(1, 0, 2)), device=device)
        pm, ps, pc = _rep_fit(X[:, tr_i], kq)
        Z = (X - pm[:, None]) / ps[:, None] if pc is None else torch.einsum('lnd,lkd->lnk', (X - pm[:, None]) / ps[:, None], pc)
        tf = _decomp(Z[:, tr_i])
        rm, rs, rc = _rep_fit(X[:, dv_i], kq)
        Zd = (X - rm[:, None]) / rs[:, None] if rc is None else torch.einsum('lnd,lkd->lnk', (X - rm[:, None]) / rs[:, None], rc)
        df = _decomp(Zd[:, dv_i])
        del X
        Z_np, Zd_np = Z.cpu().numpy(), Zd.cpu().numpy()
        rm_np, rs_np = rm.cpu().numpy(), rs.cpu().numpy()
        rc_np = None if rc is None else rc.cpu().numpy()
        reg = {}
        for target, y in labels.items():
            if target in skipped or target == 'future_contact':
                continue
            yt = torch.as_tensor(y, device=device)
            m, ym, w = _ridge_all(tf, yt[tr_i], M.ALPHAS)
            pv = _predict(Z[:, va_i], m, ym, w)
            err = (pv - yt[va_i]) ** 2
            loss = err.reshape(err.shape[0], err.shape[1], -1).mean(-1).cpu().numpy()
            dm, dym, dw = _ridge_all(df, yt[dv_i], M.ALPHAS)
            pall = _predict(Zd, dm, dym, dw).cpu().numpy()
            reg[target] = (loss, dm.cpu().numpy(), dym.cpu().numpy(), dw.cpu().numpy(), pall)
    layer_heads = {target: [] for target in labels}
    for layer in range(L):
        z, z_dev = Z_np[layer], Zd_np[layer]
        refit_preprocessing = _Prep(rm_np[layer], rs_np[layer], None if rc_np is None else rc_np[layer])
        for target, y in labels.items():
            if target in skipped:
                continue
            settings = []
            for ai, alpha in enumerate(M.ALPHAS):
                if target == 'future_contact':
                    model = R.fit_classifier(z[train], y[train], alpha)
                    prediction = model.predict_proba(z[val])[:, 1]
                    loss = float(R.log_loss(y[val], prediction, labels=[0, 1]))
                else:
                    loss = float(reg[target][0][ai, layer])
                settings.append(dict(layer=layer + 1, alpha=alpha, val_loss=loss))
            setting = min(settings, key=lambda item: (item['val_loss'], item['alpha']))
            grids[target].extend(settings)
            if target == 'future_contact':
                model = R.fit_classifier(z_dev[dev], y[dev], setting['alpha'])
                prediction = model.predict_proba(z_dev)[:, 1]
                parameters = dict(mean=np.zeros(z_dev.shape[1]), intercept=model.intercept_, weight=model.coef_.T)
            else:
                ai = M.ALPHAS.index(setting['alpha'])
                _, dm, dym, dw, pall = reg[target]
                prediction = pall[ai, layer]
                parameters = dict(mean=dm[layer], intercept=np.asarray(dym), weight=dw[ai, layer])
                if np.ndim(parameters['intercept']) == 0:
                    parameters['intercept'] = np.float64(parameters['intercept'])
            curves[target].append(dict(setting=setting, test=R.metric(y[test], prediction[test], target, groups[test])))
            if save_all_layer_heads:
                layer_heads[target].append(dict(alpha=setting['alpha'], **{k: np.asarray(v) for k, v in parameters.items()}))
            candidate_key = (setting['val_loss'], setting['layer'], setting['alpha'])
            previous_key = tuple(best[target]['setting'][n] for n in ('val_loss', 'layer', 'alpha')) if target in best else None
            if previous_key is None or candidate_key < previous_key:
                best[target] = dict(setting=setting, prediction=prediction.copy(),
                                    parameters=parameters, preprocessing=refit_preprocessing)
    if save_all_layer_heads:
        np.savez_compressed(output / 'layer_preprocessing.npz', pp_mean=rm_np, pp_scale=rs_np,
                            components=np.empty((0, 0)) if rc_np is None else rc_np)
    summaries = []
    for target, y in labels.items():
        target_path = output / target
        if save_all_layer_heads and layer_heads.get(target):
            target_path.mkdir(exist_ok=True)
            lh = layer_heads[target]
            np.savez_compressed(target_path / 'layer_heads.npz', **{k: np.stack([h[k] for h in lh]) for k in lh[0]})
        target_path.mkdir(exist_ok=True)
        if target in skipped:
            result = dict(task=task, target=target, seed=seed, space=space, mode=mode,
                          status='not_testable', reason=skipped[target])
            R.dump(target_path / 'summary.json', result)
            summaries.append(result)
            continue
        selected = best[target]
        prediction = selected['prediction']
        pp = selected['preprocessing']
        constant = R.constant_prediction(y[dev], len(rows), target)
        np.savez_compressed(target_path / 'locked_head.npz', pp_mean=pp.mean, pp_scale=pp.scale,
                            components=np.empty((0, 0)) if pp.components is None else pp.components,
                            head_kind='logistic' if target == 'future_contact' else 'ridge',
                            **selected['parameters'])
        np.savez_compressed(target_path / 'predictions.npz', truth=y, prediction=prediction,
                            constant=constant, episode_id=np.array([row['episode_id'] for row in rows]),
                            trajectory_id=np.array([row['trajectory_id'] for row in rows]), group=groups,
                            split=np.array([R.split_value(row, seed) for row in rows]))
        summary = dict(task=task, target=target, seed=seed, space=space, mode=mode,
                       status='complete', setting=selected['setting'], frozen_encoder=True,
                       head_kind='logistic' if target == 'future_contact' else 'ridge',
                       train_samples=int(train.sum()), val_samples=int(val.sum()), test_samples=int(test.sum()),
                       train_groups=len(np.unique(groups[train])), val_groups=len(np.unique(groups[val])),
                       test_groups=len(np.unique(groups[test])),
                       metrics=R.metric(y[test], prediction[test], target, groups[test]),
                       constant=R.metric(y[test], constant[test], target, groups[test]),
                       bootstrap=R.bootstrap(y[test], prediction[test], groups[test], target, seed, repetitions),
                       all_layers=curves[target], head_sha=R.sha(target_path / 'locked_head.npz'),
                       selection='only validation loss; refit train+val; test not used for selection',
                       readout_impl=IMPL)
        R.dump(target_path / 'validation_grid.json', grids[target])
        R.dump(target_path / 'summary.json', summary)
        summaries.append(summary)
    R.dump(output / 'summary.json', summaries)
    return summaries
