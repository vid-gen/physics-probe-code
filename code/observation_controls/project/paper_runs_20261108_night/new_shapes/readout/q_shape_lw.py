"""an earlier pipeline stage: new-shape columns (box / upright cylinder) of the Genesis temporal-and-shape table, 6 models, every layer.

Scenes / variables (new-shape package genesis_new_shapes_pack, incl. 05_mass_batch_supplement):
  mass batch       (100 videos / 25 groups per shape) : mass_log10
  friction batch   (128 videos / 32 groups per shape) : speed_mean, friction (mu)
  kinematics batch (192 videos / 48 groups per shape) : vx, vy
Input window = P's rule: 32-frame models frames 0..31 (labels c=32), LTX-2.5 / Cosmos frames 0..32 (labels c=33); normal order.
Readouts = an earlier pipeline stage's lw_core (imported read-only, numerics unchanged; same as P's genesis_tc): ridge (standardise -> PCA16 ->
ridge, alpha on val) and MLP (16->128->1, wd x epochs on val), every layer, 3 group splits (91801/2/3).
  refit : heads retrained on the new-shape set (task x shape), layer = best 3-split mean VALIDATION R^2 (common layer)
  fixed : P's normal-sequence heads of the main set (T4/results/genesis_temporal/per_model/<m>/<task>/normal/heads), applied
          unchanged; layer = P's normal-condition val-selected common layer; scored on the new set's 3 test splits (= the
          videos Refit is tested on) and on all videos.
  anchor: previous window (prefix 33; 32-frame models fed rint(linspace(0,32,32))) + previous labels on the friction and
          kinematics new-shape sets, restricted to the layers the previous round selected for Refit -> must reproduce
          paper_runs_20261107_fill/results/genesis_shape/cells.csv (box_refit / cylinder_refit).
Results: T4/results/genesis_new_shapes/per_model/<m>/{anchor_old,<task>/<shape>/refit,fixed}/
usage: python -I q_shape_lw.py --model m --stage anchor|anchorcheck|refit|fixed [--task t --shape s]
"""
from __future__ import annotations

import os
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, os.path.join(os.environ.get('DATA_ROOT', '.'), 'paper_runs_20261107_fill/layerwise_core/readout'))
import qfeat as QF
import lw_core as FL

T4 = QF.T4
RES = T4 / 'results/genesis_new_shapes/per_model'
P_RES = T4 / 'results/genesis_temporal/per_model'
OLD_CELLS = QF.ROOT / 'paper_runs_20261107_fill/results/genesis_shape/cells.csv'
TARGETS = {'mass': ['mass_log10'], 'friction': ['speed_mean', 'friction'], 'kinematics': ['vx', 'vy']}
SHAPES = ('box', 'cylinder')
SEEDS = FL.SEEDS
FL.TARGET_DESC.update(mass_log10='log10 of the mass (kg)')
CTX = dict(win=None, rows=None, positions=None)


def log(**kw):
    print(json.dumps(dict(t=time.strftime('%H:%M:%S'), **kw), ensure_ascii=False), flush=True)


def _load(model, positions=None):
    rs = CTX['rows']()
    x, axis = QF.load(model, 'shape', CTX['win'], 'ordered', rs, positions if positions is not None else CTX['positions'])
    return rs, x, axis


FL.load = _load


def conf(model, task, shape, win, out, positions=None):
    CTX.update(win=win, rows=lambda: QF.shape_rows(task, shape, win), positions=positions)
    n = len(CTX['rows']())
    FL.configure(task, TARGETS[task], out, QF.FE, f'Genesis new-shape set, {task} batch, shape={shape} ({n} videos), window {win}',
                 rows_fn=CTX['rows'])
    return out


def r2(y, p):
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


def anchor(model, task, shape):
    """previous window + previous labels, EVERY layer (the MLP trains all layers jointly, so its random stream depends on the
    layer set; restricting the layers does not reproduce the previous MLP numbers -- checked on Qwen kinematics/box: all layers
    -> identical to 1e-16)."""
    out = RES / model / 'anchor_old' / f'{task}_{shape}'
    import shutil
    if out.exists():
        shutil.rmtree(out)
    conf(model, task, shape, 'old', out)
    out.mkdir(parents=True, exist_ok=True)
    FL.full(model, out)
    (out / 'ANCHOR_RUN_DONE').write_text(time.strftime('%F %T'))


def anchorcheck(model):
    old = [r for r in csv.DictReader(OLD_CELLS.open()) if r['model'] == model]
    rep = dict(model=model, window='old (prefix 33; 32-frame models rint(linspace(0,32,32))), labels c=33, every layer',
               reference=str(OLD_CELLS), checks=[])
    for task in ('friction', 'kinematics'):
        for shape in SHAPES:
            J = json.loads((RES / model / 'anchor_old' / f'{task}_{shape}' / f'layerwise_{model}.json').read_text())
            for r in old:
                if r['task'] != task:
                    continue
                s = J['selected'][r['target']][r['readout']]
                rep['checks'].append(dict(task=task, shape=shape, target=r['target'], readout=r['readout'],
                                          old_layer=int(r[f'{shape}_refit_layer']), new_layer=s['common_layer'],
                                          old_test_r2=float(r[f'{shape}_refit']), new_test_r2=s['common_test_r2'],
                                          diff=s['common_test_r2'] - float(r[f'{shape}_refit'])))
    tol = dict(ridge=0.01, mlp=0.02)
    for c in rep['checks']:
        c['layer_match'] = c['old_layer'] == c['new_layer']
        c['ok'] = abs(c['diff']) <= tol[c['readout']]
    rep['tolerance'] = tol
    rep['max_abs_diff'] = {rd: max(abs(c['diff']) for c in rep['checks'] if c['readout'] == rd) for rd in tol}
    rep['n_layer_match'] = sum(c['layer_match'] for c in rep['checks'])
    rep['anchor_ok'] = all(c['ok'] for c in rep['checks'])
    d = RES / model / 'anchor_old'
    (d / 'anchor_check.json').write_text(json.dumps(rep, indent=1))
    if rep['anchor_ok']:
        (d / 'ANCHOR_OK').write_text(time.strftime('%F %T'))
    else:
        (d / 'ANCHOR_OK').unlink(missing_ok=True)
    log(model=model, stage='anchorcheck', ok=rep['anchor_ok'], max_abs_diff=rep['max_abs_diff'], layer_match=rep['n_layer_match'])
    return rep


def refit(model, task, shape):
    out = RES / model / task / shape / 'refit'
    conf(model, task, shape, QF.WINDOW[model], out)
    out.mkdir(parents=True, exist_ok=True)
    J = FL.full(model, out)
    ok = FL.verify_heads(model, out)
    (out / 'ANCHOR_NOT_ALIGNED').unlink(missing_ok=True)
    assert ok, 'refit heads check failed'
    (out / 'REFIT_HEADS_OK').write_text(time.strftime('%F %T'))
    return J


def apply_heads(x, axis, heads_dir, task, seed, target):
    """per-layer predictions (L, N) of saved heads (= temporal_controls/readout/genesis_tc.apply_heads)."""
    from pkgbridge import load_npz
    N = FL.pkg()['N']
    rd = heads_dir / 'ridge' / f'{task}_{seed}_pca16_{FL.KEY}'
    ax = json.loads((rd / 'feature_axis.json').read_text())['feature_axis']
    assert list(ax) == list(axis), ('axis mismatch', ax[:3], axis[:3])
    lp = load_npz(rd / 'layer_preprocessing.npz')
    lh = load_npz(rd / target / 'layer_heads.npz')
    md = heads_dir / 'mlp' / f'{task}_{seed}'
    mp = load_npz(md / 'layer_preprocessing.npz')
    H = load_npz(md / target / 'layer_heads_mlp.npz')
    pr, pm = [], []
    for j in range(len(axis)):
        z = ((x[:, j] - lp['pp_mean'][j]) / lp['pp_scale'][j]) @ lp['components'][j].T
        pr.append((z - lh['mean'][j]) @ lh['weight'][j] + lh['intercept'][j])
        params = {k: H[k][j] for k in ('0.weight', '0.bias', '2.weight', '2.bias')}
        h = N.load_parameters(params, H['label_mean'][j], H['label_scale'][j], False, False)
        zz = ((x[:, j] - mp['pp_mean'][j]) / mp['pp_scale'][j]) @ mp['components'][j].T
        pm.append(N.predict(h, zz))
    return dict(ridge=np.stack(pr), mlp=np.stack(pm))


def fixed(model):
    R = FL.pkg()['R']
    out = RES / model / 'fixed'
    out.mkdir(parents=True, exist_ok=True)
    win = QF.WINDOW[model]
    res = dict(model=model, window=win, cells=[])
    for task in ('mass', 'friction', 'kinematics'):
        nd = P_RES / model / task / 'normal'
        assert (nd / 'HEADS_VERIFIED').exists(), nd
        J = json.loads((nd / f'layerwise_{model}.json').read_text())
        for shape in SHAPES:
            conf(model, task, shape, win, out)
            rows, x, axis = _load(model)
            assert axis == J['axis'], (axis[:2], J['axis'][:2])
            for target in TARGETS[task]:
                y = R.y_for(rows, target)
                per = {}
                for seed in SEEDS:
                    _, _, te = R.split_masks(rows, seed)
                    P = apply_heads(x, axis, nd / 'heads', task, seed, target)
                    for rdn in ('ridge', 'mlp'):
                        per.setdefault(rdn, {})[seed] = dict(test=[r2(y[te], P[rdn][j][te]) for j in range(len(axis))],
                                                             all=[r2(y, P[rdn][j]) for j in range(len(axis))])
                    np.savez_compressed(out / f'pred_{task}_{shape}_{target}_{seed}.npz', ridge=P['ridge'], mlp=P['mlp'], truth=y,
                                        episode_id=np.array([r['episode_id'] for r in rows]),
                                        split=np.array([R.split_value(r, seed) for r in rows]), axis=np.array(axis))
                for rdn in ('ridge', 'mlp'):
                    sel = J['selected'][target][rdn]
                    ci = sel['common_idx']
                    ps_idx = [J['layer'].index(L) for L in sel['per_seed_layers']]
                    cell = dict(task=task, shape=shape, target=target, readout=rdn, mode='fixed', layer=sel['common_layer'],
                                idx=ci, test_r2_mean3=float(np.mean([per[rdn][s]['test'][ci] for s in SEEDS])),
                                test_r2_per_seed=[per[rdn][s]['test'][ci] for s in SEEDS],
                                all_r2_mean3=float(np.mean([per[rdn][s]['all'][ci] for s in SEEDS])),
                                per_seed_layers=sel['per_seed_layers'],
                                per_seed_sel_test_r2_mean3=float(np.mean([per[rdn][s]['test'][i] for i, s in zip(ps_idx, SEEDS)])),
                                normal_main_test_r2_mean3=sel['common_test_r2'],
                                per_layer_test_r2_mean3=[float(np.mean([per[rdn][s]['test'][j] for s in SEEDS])) for j in range(len(axis))],
                                layers=J['layer'])
                    res['cells'].append(cell)
                    log(model=model, task=task, shape=shape, target=target, readout=rdn, layer=cell['layer'],
                        fixed=round(cell['test_r2_mean3'], 4), normal_main=round(cell['normal_main_test_r2_mean3'], 4))
    (out / 'fixed.json').write_text(json.dumps(res, indent=1))
    (out / 'FIXED_DONE').write_text(time.strftime('%F %T'))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, choices=list(QF.KIND))
    ap.add_argument('--stage', required=True, choices=['anchor', 'anchorcheck', 'refit', 'fixed'])
    ap.add_argument('--task', default=None, choices=list(TARGETS))
    ap.add_argument('--shape', default=None, choices=SHAPES)
    a = ap.parse_args()
    FL.pkg()
    if a.stage == 'anchor':
        anchor(a.model, a.task, a.shape)
    elif a.stage == 'anchorcheck':
        anchorcheck(a.model)
    elif a.stage == 'refit':
        refit(a.model, a.task, a.shape)
    else:
        fixed(a.model)
    log(done=True, model=a.model, stage=a.stage, task=a.task, shape=a.shape)


if __name__ == '__main__':
    main()
