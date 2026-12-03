"""an earlier pipeline stage (T5 = reverse_view_and_material_controls): Genesis reverse playback and new camera views, protocol of the night
round's temporal table reused unchanged: temporal_and_shape_controls/temporal_controls/readout/genesis_tc.py (imported read-only; its loader
module PF is replaced by vfeat, which maps the `cond` argument to view + frame order; all numerics are genesis_tc / lw_core).

Conditions: reverse (original camera, input window reversed), yaw35 / elev15 (new camera, normal order), and anchor_normal
(original camera, normal order, re-extracted this round).
Readouts: MLP (PCA16 -> 128 -> 1) and ridge (standardise -> PCA16 -> ridge), 3 group splits 91801/91802/91803, all layers,
  common layer = best 3-split mean VALIDATION R^2 (test never used); LTX-2.5 / Cosmos at sigma* t671.
  Fixed = the night round's normal-condition heads + its val-selected common layer (T4/results/genesis_temporal/per_model/<m>/<task>/
          normal/heads, layerwise_<m>.json), applied unchanged.
  Refit = genesis_tc.run on the condition (heads retrained on its own train split, layer and hyper-parameters on its own val split).
Stages:
  check   --model m                      feature counts -> T5/features/genesis_rv/EXTRACT_OK_<m>.json (exit 1 if incomplete)
  anchor  --model m                      anchor 1: (a) night heads on re-extracted normal features (all batches available) vs the
                                         night numbers; (b) Refit on the re-extracted friction batch reproduces the night
                                         layerwise table. -> per_model/<m>/anchor/anchor_check.json + ANCHOR_OK | ANCHOR_FAIL (exit 1)
  run     --model m --task t --cond c    Refit (+ head verification); reverse also writes feature_diff.json (reverse vs ordered)
  fixed   --model m --task t             Fixed for reverse / yaw35 / elev15 -> per_model/<m>/<t>/fixed.json
"""
from __future__ import annotations

import os
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, os.path.join(os.environ.get('DATA_ROOT', '.'), 'temporal_and_shape_controls/temporal_controls/readout'))
import vfeat as VF
import genesis_tc as GT

FL = GT.FL
GT.PF = VF
T4RES = GT.RES
RES = VF.T5 / 'results/genesis_reverse_viewpoint/per_model'
GT.RES = RES
GT.COND_DIR.update(anchor_normal='anchor_normal', reverse='reverse', yaw35='yaw35', elev15='elev15')
NEWCONDS = ('reverse', 'yaw35', 'elev15')
TARGETS, NROWS, SEEDS = GT.TARGETS, GT.NROWS, GT.SEEDS
TOL = {'frame': 1e-3, 'venc': 1e-6, 'store': 1e-6}
log, r2 = GT.log, GT.r2


def anchor_tasks(model):
    """batches whose normal-order features were re-extracted (friction always; frame / venc models all three)."""
    return [t for t in TARGETS if VF.count(model, 'anchor_normal', t)[0] == NROWS[t]]


def need(model):
    out = [(c, t) for c in NEWCONDS for t in TARGETS] + [('anchor_normal', 'friction')]
    if VF.KIND[model] != 'store':
        out += [('anchor_normal', t) for t in ('mass', 'kinematics')]
    return out


def check(model):
    rep, ok = [], True
    for c, t in need(model):
        n, tot = VF.count(model, c, t)
        rep.append(dict(cond=c, task=t, n=n, total=tot))
        ok &= n == tot
    for c in ('anchor_normal',) + NEWCONDS:
        rs = VF.rows('friction', VF.WINDOW[model])[:2]
        if VF.count(model, c, 'friction')[0]:
            x, axis = VF.load(model, VF.WINDOW[model], c, rs)
            rep.append(dict(spot=c, shape=list(x.shape), n_axis=len(axis), first=axis[0], last=axis[-1]))
    print(json.dumps(rep, indent=1))
    if not ok:
        sys.exit(1)
    (VF.FE / f'EXTRACT_OK_{model}.json').write_text(json.dumps(dict(model=model, at=time.strftime('%F %T'), counts=rep), indent=1))
    print('EXTRACT_OK', model)


def apply_fixed(model, task, cond, out_dir, J):
    """night normal heads -> condition features; per target/readout: common-layer cell + per-layer 3-split test R^2."""
    R = FL.pkg()['R']
    nd = T4RES / model / task / 'normal'
    GT.conf(model, task, cond, out=out_dir)
    rs, x, axis = GT._load(model)
    assert axis == J['axis'], (axis[:2], J['axis'][:2])
    cells = []
    for target in TARGETS[task]:
        y = R.y_for(rs, target)
        per = {}
        for seed in SEEDS:
            _, _, te = R.split_masks(rs, seed)
            P = GT.apply_heads(x, axis, nd / 'heads', task, seed, target)
            for rdn in ('ridge', 'mlp'):
                per.setdefault(rdn, {})[seed] = [r2(y[te], P[rdn][j][te]) for j in range(len(axis))]
            np.savez_compressed(out_dir / f'fixed_pred_{cond}_{target}_{seed}.npz', ridge=P['ridge'], mlp=P['mlp'], truth=y,
                                episode_id=np.array([r['episode_id'] for r in rs]),
                                split=np.array([R.split_value(r, seed) for r in rs]), axis=np.array(axis))
        for rdn in ('ridge', 'mlp'):
            sel = J['selected'][target][rdn]
            ci = sel['common_idx']
            ps_idx = [J['layer'].index(L) for L in sel['per_seed_layers']]
            cells.append(dict(cond=cond, target=target, readout=rdn, mode='fixed', layer=sel['common_layer'], idx=ci,
                              test_r2_mean3=float(np.mean([per[rdn][s][ci] for s in SEEDS])),
                              test_r2_per_seed=[per[rdn][s][ci] for s in SEEDS], per_seed_layers=sel['per_seed_layers'],
                              per_seed_sel_test_r2_mean3=float(np.mean([per[rdn][s][i] for i, s in zip(ps_idx, SEEDS)])),
                              normal_test_r2_mean3=sel['common_test_r2'], normal_test_r2_per_seed=sel['common_test_r2_per_seed'],
                              per_layer_test_r2_mean3=[float(np.mean([per[rdn][s][j] for s in SEEDS])) for j in range(len(axis))],
                              layers=J['layer']))
            log(model=model, task=task, cond=cond, target=target, readout=rdn, layer=sel['common_layer'],
                fixed=round(cells[-1]['test_r2_mean3'], 4), normal=round(sel['common_test_r2'], 4))
    return cells


def fixed(model, task):
    J = json.loads((T4RES / model / task / 'normal' / f'layerwise_{model}.json').read_text())
    od = RES / model / task
    od.mkdir(parents=True, exist_ok=True)
    res = dict(model=model, task=task, window=VF.WINDOW[model], heads=str(T4RES / model / task / 'normal' / 'heads'), cells=[])
    for cond in NEWCONDS:
        res['cells'] += apply_fixed(model, task, cond, od, J)
    (od / 'fixed.json').write_text(json.dumps(res, indent=1))
    (od / 'FIXED_DONE').write_text(time.strftime('%F %T'))


def feature_diff(model, task):
    """reverse vs ordered features on the original camera (where both were extracted)."""
    win = VF.WINDOW[model]
    rs = VF.rows(task, win)
    if VF.count(model, 'anchor_normal', task)[0] != len(rs):
        return None
    xo, ax = VF.load(model, win, 'anchor_normal', rs)
    xr, ax2 = VF.load(model, win, 'reverse', rs)
    assert ax == ax2
    d = np.abs(xr - xo)
    rel_norm = np.linalg.norm(xr - xo, axis=-1) / np.maximum(np.linalg.norm(xo, axis=-1), 1e-12)
    rep = dict(model=model, task=task, n=len(rs), layers=ax, max_abs=float(d.max()),
               max_abs_rel=float(d.max() / np.abs(xo).max()), rel_norm_median=float(np.median(rel_norm)),
               rel_norm_max=float(rel_norm.max()), rel_norm_median_per_layer=[float(v) for v in np.median(rel_norm, 0)],
               exactly_equal=bool(np.array_equal(xr, xo)),
               note='frame models: time mean over the same 32 per-frame vectors in reversed order (frames encoded one by one); '
                    'differences come only from the floating-point summation order' if VF.KIND[model] == 'frame' else '')
    log(model=model, task=task, stage='feature_diff', max_abs_rel=rep['max_abs_rel'], rel_norm_median=rep['rel_norm_median'])
    return rep


def run(model, task, cond):
    J = GT.run(model, task, cond)
    if cond == 'reverse':
        fd = feature_diff(model, task)
        if fd is not None:
            (RES / model / task / 'reverse' / 'feature_diff.json').write_text(json.dumps(fd, indent=1))
    return J


def anchor(model):
    ad = RES / model / 'anchor'
    ad.mkdir(parents=True, exist_ok=True)
    for f in ('ANCHOR_OK', 'ANCHOR_FAIL'):
        (ad / f).unlink(missing_ok=True)
    tol = TOL[VF.KIND[model]]
    rep = dict(model=model, kind=VF.KIND[model], tolerance=tol, window=VF.WINDOW[model], fixed_heads=[], refit=[])
    tasks = anchor_tasks(model)
    assert 'friction' in tasks, tasks
    worst = 0.0
    layer_mismatch = []
    for task in tasks:
        J = json.loads((T4RES / model / task / 'normal' / f'layerwise_{model}.json').read_text())
        od = ad / task
        od.mkdir(parents=True, exist_ok=True)
        for c in apply_fixed(model, task, 'anchor_normal', od, J):
            ps = [a - b for a, b in zip(c['test_r2_per_seed'], c['normal_test_r2_per_seed'])]
            ent = dict(task=task, target=c['target'], readout=c['readout'], layer=c['layer'], night=c['normal_test_r2_mean3'],
                       now=c['test_r2_mean3'], diff=c['test_r2_mean3'] - c['normal_test_r2_mean3'],
                       per_seed_max_abs_diff=max(abs(v) for v in ps))
            rep['fixed_heads'].append(ent)
            worst = max(worst, abs(ent['diff']), ent['per_seed_max_abs_diff'])
    Jn = GT.run(model, 'friction', 'anchor_normal')
    Jo = json.loads((T4RES / model / 'friction' / 'normal' / f'layerwise_{model}.json').read_text())
    for target in TARGETS['friction']:
        for rd in ('ridge', 'mlp'):
            sn, so = Jn['selected'][target][rd], Jo['selected'][target][rd]
            pl = max(abs(a[rd][k] - b[rd][k]) for a, b in zip(Jn['per_layer'][target], Jo['per_layer'][target])
                     for k in ('mean3_val_r2', 'mean3_test_r2'))
            ent = dict(task='friction', target=target, readout=rd, layer_night=so['common_layer'], layer_now=sn['common_layer'],
                       night=so['common_test_r2'], now=sn['common_test_r2'], diff=sn['common_test_r2'] - so['common_test_r2'],
                       per_layer_max_abs_diff=pl)
            rep['refit'].append(ent)
            worst = max(worst, abs(ent['diff']), pl)
            if so['common_layer'] != sn['common_layer']:
                layer_mismatch.append((target, rd, so['common_layer'], sn['common_layer']))
    rep['worst_abs_diff'] = worst
    rep['bitwise_identical'] = worst == 0.0
    rep['refit_layer_mismatch'] = layer_mismatch
    rep['anchor_ok'] = bool(worst <= tol and not layer_mismatch)
    (ad / 'anchor_check.json').write_text(json.dumps(rep, indent=1))
    (ad / ('ANCHOR_OK' if rep['anchor_ok'] else 'ANCHOR_FAIL')).write_text(
        time.strftime('%F %T') + f"\nworst_abs_diff={worst}\nlayer_mismatch={layer_mismatch}\n")
    log(model=model, stage='anchor', ok=rep['anchor_ok'], worst=worst, bitwise=rep['bitwise_identical'], tasks=tasks)
    if not rep['anchor_ok']:
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, choices=list(VF.KIND))
    ap.add_argument('--stage', required=True, choices=['check', 'anchor', 'run', 'fixed'])
    ap.add_argument('--task', choices=list(TARGETS))
    ap.add_argument('--cond', choices=list(NEWCONDS))
    a = ap.parse_args()
    if a.stage == 'check':
        return check(a.model)
    FL.pkg()
    if a.stage == 'anchor':
        anchor(a.model)
    elif a.stage == 'run':
        run(a.model, a.task, a.cond)
    else:
        fixed(a.model, a.task)
    log(done=True, model=a.model, stage=a.stage, task=a.task, cond=a.cond)


if __name__ == '__main__':
    main()
