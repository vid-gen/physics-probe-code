"""Graded LEACE deletion on the FIXED future readout + three matched-norm random-direction controls.

Same computation as graded_edits.py:run_one (deletion part), on one (model, scene, split seed, future):
  z      = PCA16 coordinates of the future head  z = ((x - pp_mean) / pp_scale) @ components.T   (x = raw layer feature)
  LEACE  x' = x - a * P_leace (x - mu), a in {0.25, .5, .75, 1}; erasers fit on dev (train+val) z (LeaceBasis)
  edits  P = scene parameter, S = state (speed / omega), I = equal-readability irrelevant variable, F = ORACLE (future target)
  effect future_frac_oracle = (R2_base - R2_edit) / (R2_base - R2_oracle(a=1))  on the test split, fixed future head
Controls (each: 100 draws per alpha, per-sample norm matched to the LEACE displacement at the same alpha,
edit_math.random_delta = random rank-1 direction q, delta_i = sign((x_i - c) . q) * q * ||ref_i||, applied as x - delta):
  random_support  q uniform in the dev-feature support of z (basis = LeaceBasis.v)  -- = graded_edits.py control, same rng
                  (Table 20 "Support random")
  random_full     q uniform in the full PCA16 coordinate space (basis=None)  -- the original "random_full" definition
                  (genesis_protocol/physics_bl_comparison/interventions.py, fixed_readout_edits.py:
                  random_delta(..., basis=None) on z)  (Table 20 "PCA16 full random")
  random_raw      q uniform in the ORIGINAL full-dimensional standardized feature space of the head layer
                  (s = (x - pp_mean) / pp_scale, dimension D); ref lifted to that space (ref @ components, same norm because
                  the PCA components are orthonormal); the head only sees the part components @ q of the displacement.
                  (needs the raw layer features; not printed in the paper)
The rng of random_support / label-shuffle follows graded_edits.py exactly (seed + 7919 * (edit index + 1)); random_full
and random_raw use their own generators (+ 104729 / + 1299709), so the previous numbers are reproduced draw for draw.
"""
from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get('OUTPUT_ROOT', 'outputs'))
TB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TB / 'readout'))
sys.path.insert(0, str(TB / 'edits'))
import tfeats as TF
from pkgbridge import pkg
import fixed_readout_edits as FE

ALPHAS = [0.25, 0.5, 0.75, 1.0]
N_RAND, N_SHUF = 100, 100
KINDS = ('random_support', 'random_full', 'random_raw')


def r2(M, y, p):
    v = M.r2(y, p)
    return None if v is None else float(v)


def rows_with_labels(task, label_csv=None):
    """expA.labelled_rows (previous labels) or, with label_csv, the same rows with label values replaced by the csv
    (P's recomputed window labels; matched on episode_id)."""
    rows = FE.labelled_rows(task)
    if label_csv is None:
        return rows
    with open(label_csv, newline='') as f:
        lab = {r['episode_id']: r for r in csv.DictReader(f)}
    for r in rows:
        L = lab[r['episode_id']]
        for k in list(r):
            if k in L and k not in ('episode_id', 'task', 'group', 'trajectory_id', 'branch', 'branch_label') \
                    and not k.startswith('split_') and isinstance(r[k], (int, float)) and L[k] not in ('', None):
                r[k] = float(L[k])
        if 'future_angle_abs' in L and L['future_angle_abs'] != '':
            r['future_angle_abs'] = float(L['future_angle_abs'])
        else:
            r['future_angle_abs'] = abs(r['future_angle'])
    return rows


def run_cell(model, task, seed, future, rows, z, head, out=None, s_raw=None, comps=None, meta=None):
    """z: (N,16) PCA16 coords of all task rows (manifest order); head = (mean, intercept, weight) of the locked future head;
    s_raw / comps: standardized raw features (N,D) at the head layer and the (16,D) PCA components (enables random_raw)."""
    ns = pkg()
    R, M = ns['R'], ns['M']
    E = FE._E()
    sc = FE.SCENES[task]
    tr, va, te = R.split_masks(rows, seed)
    dev = tr | va
    predict = lambda q: M.regress_predict(head, q)
    yrow = lambda k: np.array([r[k] for r in rows], dtype=float)
    y = yrow(future)
    groups_all = np.array([r['group'] for r in rows])
    branch_all = np.array([r['branch_label'] for r in rows])
    x, yt = z[te], y[te]
    base = predict(x)
    r2b = r2(M, yt, base)
    basis = E.LeaceBasis(z[dev])
    edits = {'P': sc['P'], 'S': sc['S'], 'I': sc['I'], 'F': future}
    erasers, strata_dev_of = {}, {}
    for tag, var in edits.items():
        yv = yrow(var)
        const_in_group = all(np.ptp(yv[te][groups_all[te] == g]) < 1e-9 for g in np.unique(groups_all[te]))
        strata_dev_of[tag] = branch_all[dev] if const_in_group else groups_all[dev]
        er = basis.fit(yv[dev])
        assert er.rank == 1, (tag, var, er.rank)
        erasers[tag] = er
    oracle1 = r2(M, yt, predict(erasers['F'].erase(x, 1.0)))
    fr = lambda e: FE.frac(r2b, e, oracle1) if None not in (r2b, e, oracle1) else None
    have_raw = s_raw is not None
    if have_raw:
        s_te = s_raw[te]
        s_c = s_te - s_raw[dev].mean(0)
        assert np.allclose(s_raw @ comps.T, z, atol=1e-6 * max(1.0, float(np.abs(z).max()))), 'z != s @ comps.T'
    summ, long = {}, []
    for ti, (tag, var) in enumerate(edits.items()):
        er = erasers[tag]
        yv = yrow(var)
        rng = np.random.default_rng(seed + 7919 * (ti + 1))
        rng_full = np.random.default_rng(seed + 7919 * (ti + 1) + 104729)
        rng_raw = np.random.default_rng(seed + 7919 * (ti + 1) + 1299709)
        for it in range(N_SHUF):
            sh = yv[dev].copy()
            sd = strata_dev_of[tag]
            for s in np.unique(sd):
                ix = np.flatnonzero(sd == s)
                sh[ix] = rng.permutation(sh[ix])
        erased1 = er.erase(x, 1.0)
        recs = []
        for a in ALPHAS:
            xa = er.erase(x, a)
            fe = r2(M, yt, predict(xa))
            rec = dict(alpha=a, future_r2=fe, future_frac_oracle=fr(fe),
                       displacement_norm_median=float(np.median(np.linalg.norm(xa - x, axis=1))))
            ref = a * (erased1 - x)
            draws = {k: [] for k in KINDS}
            dz_norm = {k: [] for k in KINDS}
            for it in range(N_RAND):
                dx = -E.random_delta(x - er.mean, ref, rng, basis=basis.v)
                draws['random_support'].append(r2(M, yt, predict(x + dx)))
                dz_norm['random_support'].append(float(np.median(np.linalg.norm(dx, axis=1))))
            for it in range(N_RAND):
                dx = -E.random_delta(x - er.mean, ref, rng_full, basis=None)
                draws['random_full'].append(r2(M, yt, predict(x + dx)))
                dz_norm['random_full'].append(float(np.median(np.linalg.norm(dx, axis=1))))
            if have_raw:
                ref_raw = ref @ comps
                for it in range(N_RAND):
                    ds = -E.random_delta(s_c, ref_raw, rng_raw, basis=None)
                    dx = ds @ comps.T
                    draws['random_raw'].append(r2(M, yt, predict(x + dx)))
                    dz_norm['random_raw'].append(float(np.median(np.linalg.norm(dx, axis=1))))
            for k in KINDS:
                v = np.array([c for c in draws[k] if c is not None], float)
                if not len(v):
                    continue
                med = float(np.median(v))
                rec[k] = dict(n=len(v), future_r2_median=med, future_frac_oracle_median=fr(med),
                              future_frac_oracle_q025=fr(float(np.quantile(v, .975))),
                              future_frac_oracle_q975=fr(float(np.quantile(v, .025))),
                              leace_more_damaging_p=float((1 + np.sum(v <= fe)) / (len(v) + 1)) if fe is not None else None,
                              readout_space_displacement_norm_median=float(np.median(dz_norm[k])))
                long.append(dict(edit=tag, variable=var, kind=k, alpha=a, future_r2=med, future_frac_oracle=fr(med),
                                 p_control_ge_leace=rec[k]['leace_more_damaging_p'], n=len(v)))
            long.append(dict(edit=tag, variable=var, kind='leace', alpha=a, future_r2=fe, future_frac_oracle=fr(fe)))
            recs.append(rec)
        summ[tag] = dict(variable=var, deletion=recs)
    res = dict(model=model, task=task, seed=seed, future=future, test_videos=int(te.sum()), dev_videos=int(dev.sum()),
               test_groups=int(len(np.unique(groups_all[te]))), baseline_future_r2=r2b, oracle_future_r2=oracle1,
               random_raw_available=have_raw, raw_dim=int(s_raw.shape[1]) if have_raw else None, edits=summ,
               **(meta or {}))
    if out is not None:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        (out / 'summary.json').write_text(json.dumps(res, indent=1, default=float))
        with (out / 'dose_long.csv').open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=['edit', 'variable', 'kind', 'alpha', 'future_r2', 'future_frac_oracle',
                                              'p_control_ge_leace', 'n'], extrasaction='ignore')
            w.writeheader()
            w.writerows(long)
    return res
