"""(Original non-English docstring omitted in the public release.)"""
from __future__ import annotations

import numpy as np

from pkgbridge import pkg, seed_plan

_PLAN = None


def calibration_ids(seed, task):
    """(train_episode_ids, val_episode_ids) of the 25% budget."""
    global _PLAN
    if _PLAN is None:
        _PLAN = seed_plan()
    c = _PLAN['seeds'][str(seed)]['tasks'][task]['calibration_25pct']
    return list(c['train']['episode_ids']), list(c['val']['episode_ids'])


def calibration_meta(seed, task):
    global _PLAN
    if _PLAN is None:
        _PLAN = seed_plan()
    c = _PLAN['seeds'][str(seed)]['tasks'][task]['calibration_25pct']
    return {s: dict(groups=len(c[s]['selected_groups']), videos=len(c[s]['episode_ids']),
                    actual_group_fraction=c[s]['actual_group_fraction']) for s in ('train', 'val')}


def fit_calibrator(p_train, y_train, p_val, y_val, target):
    """Returns (head dict, info).  Raises on the F stop conditions (constant labels, missing class, non-convergence)."""
    FM = pkg()['FM']
    train = FM.calibration_input(p_train, target)
    val = FM.calibration_input(p_val, target)
    y_train, y_val = np.asarray(y_train, float), np.asarray(y_val, float)
    if len(train) < 2 or len(val) < 1:
        raise ValueError('开发样本不足')
    if np.sum((y_train - y_train.mean(0)) ** 2) < 1e-18:
        raise ValueError('训练标签常量；本格 incomplete')
    grid = []
    prep = FM.preprocess_fit(train, pca16=False)
    z = FM.transform(train, prep)
    for alpha in FM.ALPHAS:
        head = dict(prep, **FM.fit_linear(z, y_train, alpha, target, True))
        grid.append(dict(layer=1, alpha=alpha, val_loss=FM.loss(y_val, FM.predict(val, head), target)))
    chosen = min(grid, key=lambda r: (r['val_loss'], r['layer'], r['alpha']))
    final_x = np.concatenate((train, val))
    final_y = np.concatenate((y_train, y_val))
    prep = FM.preprocess_fit(final_x, pca16=False)
    head = dict(prep, **FM.fit_linear(FM.transform(final_x, prep), final_y, chosen['alpha'], target, True))
    degenerate = bool(np.all(final_x.std(0) < 1e-12))
    info = dict(alpha=chosen['alpha'], val_loss=chosen['val_loss'], validation_grid=grid,
                degenerate_all_prediction_dimensions=degenerate,
                zero_variance_input_dimensions_final=np.flatnonzero(final_x.std(0) < 1e-12).tolist(),
                n_fit_train=len(train), n_select_val=len(val), n_final_refit=len(final_x))
    return head, info


def apply_calibrator(p, head, target):
    FM = pkg()['FM']
    return FM.predict(FM.calibration_input(p, target), head)


def calibrate(p_all, y_all, ids_all, seed, task, target):
    """Fit on the 25% train/val ids (must be a subset of ids_all), return calibrated predictions for ALL rows.
    Returns (pred or None, head or None, info) — status 'complete' / 'degenerate' / 'failed:<reason>'."""
    tr_ids, va_ids = calibration_ids(seed, task)
    pos = {e: i for i, e in enumerate(ids_all)}
    missing = [e for e in tr_ids + va_ids if e not in pos]
    assert not missing, f'calibration ids missing from rows: {missing[:3]}'
    tr = np.array([pos[e] for e in tr_ids])
    va = np.array([pos[e] for e in va_ids])
    try:
        head, info = fit_calibrator(p_all[tr], y_all[tr], p_all[va], y_all[va], target)
        pred = apply_calibrator(p_all, head, target)
        info['status'] = 'degenerate' if info['degenerate_all_prediction_dimensions'] else 'complete'
        return pred, head, info
    except Exception as exc:
        return None, None, dict(status=f'failed: {type(exc).__name__}: {exc}')
