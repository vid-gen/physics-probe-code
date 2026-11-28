"""Representation edits on the FIXED future readout (base protocol of the pooled-representation interventions).

Base = genesis_protocol/physics_bl_comparison/interventions.py:run_one (rank-1 LEACE in the future head's PCA16 space,
group donor exchange, 100x matched-norm random directions in the full / dev-support space, within-stratum label
shuffle, base-group bootstrap).  The original P-edit numbers (baseline / erased future R^2) are reproduced as anchor.
Extensions:
  * each scene edits 3 variables: scene parameter P, current state S, equal-readability irrelevant variable I
    (end-of-observation lateral position y for mass/friction, end orientation sin(2 yaw) for the rotation bar);
    plus the ORACLE edit F = the future target itself (upper bound of the drop);
  * each edit reports 3 readouts: the edited variable itself (fixed ridge head fitted on unedited dev z; plus refit),
    a true non-target readout N (P/S/F edits: N = I; I edit: N = P), and the future target (fixed future head);
    the old auxiliary (terminal speed / omega_terminal) is kept for continuity;
  * exchange doses 0, .25, .5, .75, 1;
  * effects as fraction of the oracle: deletion  (R2_base - R2_edit) / (R2_base - R2_oracle);
    exchange (MAE_donor_base - MAE_donor_edit) / (MAE_donor_base - MAE_donor_oracle) (same donors);
  * controls per edit: random_full, random_dev_support (matched per-sample norm, 100 iters), label shuffle within
    the pairing strata (100 iters).
Donor pairing (fixed rule, never looks at model outputs): within each test stratum, sort by the edited variable and
pair rank i with rank n-1-i (min<->max, 2nd<->2nd-last; odd middle sample keeps itself).  Strata = base group
(original), except edits whose variable is constant inside groups (mass I = end_y): strata = mass branch (same mass,
different groups).
The helpers of this module (SCENES, labelled_rows, pair_donors, swap_metrics, frac, future_head, _E = loader of
../../edit_math.py) are shared by graded_edits.py, graded_edits_global_permutation.py and random_controls.py.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'readout'))
import tfeats as TF
from pkgbridge import pkg, load_npz

RES = TF.T / ('results/genesis_main' if TF.DATASET == 'main' else 'results/genesis_decorrelated')
READ = RES / 'readouts'
SHARED = Path(os.environ.get('GENESIS_LABELS_CSV', str(HERE.parents[3] / 'manifests/interventions_editors/labels_genesis_v1.csv')))
DOSES = [0.0, 0.25, 0.5, 0.75, 1.0]
N_CTRL = 100
SCENES = {
    'mass': dict(future='future_displacement', P='mass_log10', S='terminal_speed', I='end_y', aux='terminal_speed'),
    'friction': dict(future='future_displacement', P='mu', S='terminal_speed', I='end_y', aux='terminal_speed'),
    'rotation': dict(future='future_angle', P='damping', S='omega_terminal', I='end_yaw_sin', aux='omega_terminal'),
}
EXTRA_FUTURE = {'rotation': ['future_angle_abs']}


def _E():
    import importlib.util
    p = Path(__file__).resolve().parents[2] / 'edit_math.py'
    spec = importlib.util.spec_from_file_location('b_edit_math', str(p))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def labelled_rows(task):
    rows = TF.task_rows(task)
    if TF.DATASET != 'main':
        for r in rows:
            r['future_angle_abs'] = abs(r['future_angle'])
            r['branch_label'] = int(r['branch'])
        return rows
    with SHARED.open() as f:
        lab = {r['episode_id']: r for r in csv.DictReader(f)}
    for r in rows:
        L = lab[r['episode_id']]
        for k, v in L.items():
            if k in ('episode_id', 'task', 'group', 'trajectory_id') or k.startswith('split_'):
                continue
            if k in r and isinstance(r[k], (int, float)) and abs(float(r[k]) - float(v)) > 1e-6 * max(1, abs(float(v))):
                raise AssertionError((r['episode_id'], k, r[k], v))
            r[k] = float(v)
        r['future_angle_abs'] = abs(r['future_angle'])
        r['branch_label'] = int(r['branch'])
    return rows


def pair_donors(values, strata):
    donor = np.arange(len(values))
    for s in np.unique(strata):
        ix = np.flatnonzero(strata == s)
        order = ix[np.lexsort((ix, values[ix]))]
        n = len(order)
        for i in range(n // 2):
            a, b = order[i], order[n - 1 - i]
            donor[a], donor[b] = b, a
    assert np.array_equal(donor[donor], np.arange(len(values)))
    return donor


def swap_metrics(y, base, p, donor):
    desired = y[donor] - y
    change = p - base
    valid = np.abs(desired) > 1e-9
    return dict(donor_mae=float(np.mean(abs(p - y[donor]))), original_donor_mae=float(np.mean(abs(base - y[donor]))),
                direction_accuracy=float(np.mean(change[valid] * desired[valid] > 0)) if valid.any() else None,
                change_mae=float(np.mean(abs(change - desired))), mean_abs_change=float(np.mean(abs(change))))


def frac(base, edit, oracle):
    den = base - oracle
    return float((base - edit) / den) if abs(den) > 1e-12 else None


def future_head(model, task, seed, future):
    sub = 'readouts' if future in pkg()['R'].TARGETS[task] else 'readouts_extra'
    d = READ / model / sub / f'{task}_{seed}_pca16_ordered_target' / future
    info = json.loads((d / 'summary.json').read_text())
    return d, info


def run_one(model, task, seed, future, out_root):
    ns = pkg()
    R, M = ns['R'], ns['M']
    E = _E()
    sc = SCENES[task]
    out = out_root / model / f'{task}_{seed}_{future}'
    if (out / 'summary.json').exists():
        return json.loads((out / 'summary.json').read_text())
    out.mkdir(parents=True, exist_ok=True)
    rows = labelled_rows(task)
    tr, va, te = R.split_masks(rows, seed)
    dev = tr | va
    src, info = future_head(model, task, seed, future)
    layer = info['setting']['layer'] - 1
    x_all, axis = TF.load(model, task, 'ordered_target', rows)
    feats = x_all[:, layer]
    p = load_npz(src / 'locked_head.npz')
    z = (feats - p['pp_mean']) / p['pp_scale']
    z = z @ p['components'].T
    head = (p['mean'], p['intercept'], p['weight'])
    predict = lambda q: M.regress_predict(head, q)
    yrow = lambda k: np.array([r[k] for r in rows], dtype=float)
    y = yrow(future)
    with np.load(src / 'predictions.npz') as saved:
        assert np.array_equal(saved['episode_id'], np.array([r['episode_id'] for r in rows]))
        assert np.allclose(predict(z), saved['prediction'], rtol=1e-9, atol=1e-9)
    groups_all = np.array([r['group'] for r in rows])
    branch_all = np.array([r['branch_label'] for r in rows])
    x, yt = z[te], y[te]
    base = predict(x)
    basis = E.LeaceBasis(z[dev])
    edits = {'P': sc['P'], 'S': sc['S'], 'I': sc['I'], 'F': future}
    nontarget = {'P': sc['I'], 'S': sc['I'], 'I': sc['P'], 'F': sc['I']}
    heads = {}
    for v in set(edits.values()) | {sc['aux']}:
        heads[v] = E.LinearHead().fit(z[dev], yrow(v)[dev], 1.)
    res_edits, preds = {}, dict(truth=yt, baseline=base, episode_id=np.array([r['episode_id'] for r in rows])[te],
                                group=groups_all[te])
    erasers = {}
    for tag, var in edits.items():
        yv = yrow(var)
        const_in_group = all(np.ptp(yv[te][groups_all[te] == g]) < 1e-9 for g in np.unique(groups_all[te]))
        strata_te = branch_all[te] if const_in_group else groups_all[te]
        strata_dev = branch_all[dev] if const_in_group else groups_all[dev]
        eraser = basis.fit(yv[dev])
        assert eraser.rank == 1, (tag, var, eraser.rank)
        erasers[tag] = eraser
        edev = eraser.erase(z[dev])
        center = yv[dev] - yv[dev].mean()
        cov = lambda a: (a - a.mean(0)).T @ center
        ratio = float(np.linalg.norm(cov(edev)) / np.linalg.norm(cov(z[dev])))
        assert ratio < 1e-7
        recover = E.LinearHead().fit(edev, yv[dev], 1.)
        donor = pair_donors(yv[te], strata_te)
        erased = eraser.erase(x)
        pe = predict(erased)
        nt = nontarget[tag]
        readouts = dict(
            edited=dict(variable=var, baseline_r2=M.r2(yv[te], heads[var].predict(x)),
                        erased_fixed_head_r2=M.r2(yv[te], heads[var].predict(erased)),
                        erased_refit_test_r2=M.r2(yv[te], recover.predict(erased))),
            nontarget=dict(variable=nt, baseline_r2=M.r2(yrow(nt)[te], heads[nt].predict(x)) if nt in heads else None,
                           erased_r2=M.r2(yrow(nt)[te], heads[nt].predict(erased)) if nt in heads else None),
            aux=dict(variable=sc['aux'], baseline_r2=M.r2(yrow(sc['aux'])[te], heads[sc['aux']].predict(x)),
                     erased_r2=M.r2(yrow(sc['aux'])[te], heads[sc['aux']].predict(erased))),
            future=dict(variable=future, baseline=R.metric(yt, base, future, groups_all[te]),
                        erased=R.metric(yt, pe, future, groups_all[te])))
        doses = []
        for d_ in DOSES:
            sw = eraser.swap(x, x[donor], d_)
            ps = predict(sw)
            doses.append(dict(dose=d_, future_r2=M.r2(yt, ps), **swap_metrics(yt, base, ps, donor),
                              edited_toward_donor=swap_metrics(yv[te], heads[var].predict(x), heads[var].predict(sw), donor),
                              nontarget_mean_abs_change=float(np.mean(abs(heads[nt].predict(sw) - heads[nt].predict(x))))
                              if nt in heads else None,
                              nontarget_sd=float(np.std(yrow(nt)[te])) if nt in heads else None))
            if d_ == 1.0:
                preds[f'{tag}_swapped'] = ps
        preds[f'{tag}_erased'] = pe
        preds[f'{tag}_donor'] = donor
        rng = np.random.default_rng(seed + 1000 * (list(edits).index(tag) + 1))
        swapped = eraser.swap(x, x[donor])
        actual_r2 = M.r2(yt, pe)
        actual_swap = swap_metrics(yt, base, predict(swapped), donor)
        ctrls = []
        for it in range(N_CTRL):
            for kind, span in [('random_full', None), ('random_dev_support', basis.v)]:
                dx = -E.random_delta(x - eraser.mean, erased - x, rng, basis=span)
                ds = E.random_delta(x, swapped - x, rng, basis=span, donor=donor)
                ctrls.append(dict(kind=kind, it=it, erased_r2=M.r2(yt, predict(x + dx)),
                                  **swap_metrics(yt, base, predict(x + ds), donor)))
            shuffled = yv[dev].copy()
            for s in np.unique(strata_dev):
                ix = np.flatnonzero(strata_dev == s)
                shuffled[ix] = rng.permutation(shuffled[ix])
            null = basis.fit(shuffled)
            if null.rank == 1:
                ctrls.append(dict(kind='label_shuffle', it=it, erased_r2=M.r2(yt, predict(null.erase(x))),
                                  **swap_metrics(yt, base, predict(null.swap(x, x[donor])), donor)))
        csum = {}
        for kind in ['random_full', 'random_dev_support', 'label_shuffle']:
            cc = [r for r in ctrls if r['kind'] == kind]
            if not cc:
                continue
            csum[kind] = dict(n=len(cc), erased_r2_median=float(np.median([r['erased_r2'] for r in cc])),
                              erasure_more_damaging_fraction=(1 + sum(r['erased_r2'] <= actual_r2 for r in cc)) / (len(cc) + 1),
                              swap_donor_mae_median=float(np.median([r['donor_mae'] for r in cc])),
                              swap_at_least_as_good_fraction=(1 + sum(r['donor_mae'] <= actual_swap['donor_mae'] for r in cc)) / (len(cc) + 1))
        res_edits[tag] = dict(variable=var, strata='branch (cross-group)' if const_in_group else 'group',
                              covariance_ratio=ratio, readouts=readouts, doses=doses, controls=csum,
                              n_pairs=int(np.sum(donor != np.arange(len(donor))) // 2))
    r2b = M.r2(yt, base)
    r2o = res_edits['F']['readouts']['future']['erased']['r2']
    for tag in edits:
        e = res_edits[tag]
        e['deletion_fraction_of_oracle'] = frac(r2b, e['readouts']['future']['erased']['r2'], r2o)
        for drow in e['doses']:
            orc = predict(erasers['F'].swap(x, x[preds[f'{tag}_donor']], drow['dose']))
            om = float(np.mean(abs(orc - yt[preds[f'{tag}_donor']])))
            drow['oracle_donor_mae'] = om
            drow['exchange_fraction_of_oracle'] = frac(drow['original_donor_mae'], drow['donor_mae'], om)
    rng = np.random.default_rng(seed + 22)
    gt = groups_all[te]
    units = [np.flatnonzero(gt == g) for g in np.unique(gt)]
    boots = {tag: [] for tag in edits if tag != 'F'}
    for _ in range(1000):
        ix = np.concatenate([units[j] for j in rng.integers(len(units), size=len(units))])
        a, o = M.r2(yt[ix], base[ix]), M.r2(yt[ix], preds['F_erased'][ix])
        for tag in boots:
            b = M.r2(yt[ix], preds[f'{tag}_erased'][ix])
            if None not in (a, b, o) and abs(a - o) > 1e-12:
                boots[tag].append((a - b) / (a - o))
    for tag, v in boots.items():
        res_edits[tag]['deletion_fraction_ci95'] = np.quantile(v, [.025, .975]).tolist() if v else None
    val_r2 = 1 - info['setting']['val_loss'] / float(np.var(y[va]))
    result = dict(model=model, task=task, seed=seed, future=future, layer=info['setting']['layer'],
                  layer_name=axis[layer], alpha=info['setting']['alpha'], test_videos=int(te.sum()),
                  test_groups=len(units), validation_future_r2=val_r2, future_head_qualified=bool(val_r2 > .2),
                  baseline_future_r2=r2b, oracle_future_r2=r2o, edits=res_edits,
                  definitions=dict(edits=edits, nontarget=nontarget, doses=DOSES, n_controls=N_CTRL),
                  limit='feature editing in a frozen linear readout space; not an isolated physical intervention')
    np.savez_compressed(out / 'predictions.npz', **preds)
    pkg()['C'].dump(out / 'summary.json', result)
    return result


def ensure_extra_heads(model, task, seeds):
    """Own future heads for EXTRA_FUTURE targets with the unchanged run_feature protocol (patched TARGETS)."""
    sc = SCENES[task]
    extra = EXTRA_FUTURE.get(task, []) + [sc['P'], sc['S'], sc['I']]
    from gpu_readout import run_feature_gpu
    R = pkg()['R']
    rows = labelled_rows(task)
    x, axis = TF.load(model, task, 'ordered_target', rows)
    old = R.TARGETS[task]
    try:
        R.TARGETS[task] = list(extra)
        for seed in seeds:
            run_feature_gpu(rows, x, task, seed, 'pca16', 'ordered_target', output_root=READ / model / 'readouts_extra')
    finally:
        R.TARGETS[task] = old


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, choices=list(TF.MODELS))
    ap.add_argument('--tasks', default='mass,friction,rotation')
    ap.add_argument('--seeds', default='91801,91802,91803')
    ap.add_argument('--out', type=Path, default=RES / 'expA')
    a = ap.parse_args()
    pkg()
    seeds = [int(s) for s in a.seeds.split(',')]
    for task in a.tasks.split(','):
        ensure_extra_heads(a.model, task, seeds)
        for seed in seeds:
            for fut in [SCENES[task]['future']] + EXTRA_FUTURE.get(task, []):
                t0 = time.time()
                r = run_one(a.model, task, seed, fut, a.out)
                e = r['edits']
                print(json.dumps(dict(model=a.model, task=task, seed=seed, future=fut, base=round(r['baseline_future_r2'], 3),
                                      oracle=round(r['oracle_future_r2'], 3),
                                      erased={k: round(v['readouts']['future']['erased']['r2'], 3) for k, v in e.items()},
                                      s=round(time.time() - t0, 1))), flush=True)


if __name__ == '__main__':
    main()
