"""an earlier pipeline stage (paper_runs_20261108_night): Genesis main set, temporal controls x Fixed/Refit x MLP/ridge, every layer.

Variables (target names of the package readouts):
  mass batch (100 videos, 25 groups)       : mass_log10                       ("质量")
  friction batch (128 videos, 32 groups)   : speed_mean, friction (= mu)      ("平均速率", "摩擦系数 μ")
  kinematics batch (192 videos, 48 groups) : vx, vy                           ("带符号速度")
Conditions: ordered (normal), static (first frame repeated), terminal (last window frame repeated), shuffle (two-frame blocks
permuted by the fixed BLOCK_PERM of the previous rounds).  Windows: see pfeat.py (32-frame models frames 0..31, labels w32;
LTX-2.5 / Cosmos frames 0..32, labels = previous).
Readouts = an earlier pipeline stage's lw_core (paper_runs_20261107_fill/layerwise_core/readout/lw_core.py, imported read-only; numerics unchanged):
  ridge = B's GPU fp64 run_feature (standardise -> PCA16 -> ridge, alpha on val per layer), heads of every layer saved;
  MLP   = 16->128->1, wd x epochs selected on val per layer (main), original config (wd .01, 400 ep) kept as mlp_fixed.
  Layer: one common layer per model x target x readout x condition = best 3-split mean VALIDATION R^2 (test never used);
         per-split selection reported too.
  Refit = heads retrained on the condition's own train split (layer and hyper-parameters on its own val split).
  Fixed = the normal-condition heads (layer = the normal condition's val-selected common layer) applied unchanged.
Stages:
  anchor  --model m          previous window + previous labels: ridge on the previous positions vs P0-3 (per split),
                             temporal fixed/refit vs the previous round's table, MLP all layers split 91801 vs an earlier pipeline stage / L.
  run     --model m --task t --cond c   lw_core.full (3 splits) + head verification  -> RES/<m>/<t>/<c>/
  fixed   --model m --task t            Fixed cells for static/terminal/shuffle      -> RES/<m>/<t>/fixed.json
Results root RES = T4/results/genesis_temporal/per_model.  Layer numbering: 1-based block index (blocks.i -> i+1, DINOv3 Lnn -> nn,
VGGT Lk -> aggregator block-pair k); 0 = VGGT enc.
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
import pfeat as PF
import lw_core as FL

ROOT = PF.ROOT
T4 = PF.T4
RES = T4 / 'results/genesis_temporal/per_model'
TARGETS = {'mass': ['mass_log10'], 'friction': ['speed_mean', 'friction'], 'kinematics': ['vx', 'vy']}
NROWS = {'mass': 100, 'friction': 128, 'kinematics': 192}
CONDS = ('ordered', 'static', 'terminal', 'shuffle')
COND_DIR = {'ordered': 'normal', 'static': 'static', 'terminal': 'terminal', 'shuffle': 'shuffle'}
SEEDS = FL.SEEDS
OLD_SEC5 = ROOT / 'paper_runs_20261107_fill/results/cosmos_temporal/sec5/per_label_long.csv'
OLD_FRIC = ROOT / 'paper_runs_20261106_layerwise/results/genesis_friction'
OLD_KIN = ROOT / 'paper_runs_20261107_fill/results/genesis_shape'
FL.TARGET_DESC.update(mass_log10='log10 of the mass (kg)')
CTX = dict(win=None, mode='ordered', positions=None)


def log(**kw):
    print(json.dumps(dict(t=time.strftime('%H:%M:%S'), **kw), ensure_ascii=False), flush=True)


def _load(model, positions=None):
    rs = PF.rows(FL.TASK, CTX['win'])
    assert len(rs) == NROWS[FL.TASK]
    x, axis = PF.load(model, CTX['win'], CTX['mode'], rs, positions if positions is not None else CTX['positions'])
    return rs, x, axis


FL.load = _load


def conf(model, task, cond, win=None, out=None, positions=None):
    win = win or PF.WINDOW[model]
    CTX.update(win=win, mode=cond, positions=positions)
    out = out or RES / model / task / COND_DIR[cond]
    FL.configure(task, TARGETS[task], out, PF.FE, f'Genesis main set, {task} batch ({NROWS[task]} videos), window {win}, '
                 f'condition {cond}')
    return out


def run(model, task, cond):
    out = conf(model, task, cond)
    out.mkdir(parents=True, exist_ok=True)
    J = FL.full(model, out)
    ok = FL.verify_heads(model, out)
    (out / 'ANCHOR_NOT_ALIGNED').unlink(missing_ok=True)
    assert ok, 'heads check failed'
    (out / 'HEADS_VERIFIED').write_text(time.strftime('%F %T'))
    return J


def apply_heads(x, axis, heads_dir, task, seed, target):
    """per-layer predictions (L, N) of saved heads (ridge per-layer refit heads, MLP val-selected config)."""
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


def r2(y, p):
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


def fixed(model, task):
    R = FL.pkg()['R']
    nd = RES / model / task / 'normal'
    J = json.loads((nd / f'layerwise_{model}.json').read_text())
    res = dict(model=model, task=task, window=PF.WINDOW[model], heads=str(nd / 'heads'), cells=[])
    for cond in ('static', 'terminal', 'shuffle'):
        conf(model, task, cond)
        rs, x, axis = _load(model)
        assert axis == J['axis']
        for target in TARGETS[task]:
            y = R.y_for(rs, target)
            per = {}
            for seed in SEEDS:
                _, _, te = R.split_masks(rs, seed)
                P = apply_heads(x, axis, nd / 'heads', task, seed, target)
                for rdn in ('ridge', 'mlp'):
                    per.setdefault(rdn, {})[seed] = [r2(y[te], P[rdn][j][te]) for j in range(len(axis))]
                np.savez_compressed(RES / model / task / f'fixed_pred_{cond}_{target}_{seed}.npz', ridge=P['ridge'], mlp=P['mlp'],
                                    truth=y, episode_id=np.array([r['episode_id'] for r in rs]),
                                    split=np.array([R.split_value(r, seed) for r in rs]), axis=np.array(axis))
            for rdn in ('ridge', 'mlp'):
                sel = J['selected'][target][rdn]
                ci = sel['common_idx']
                ps_idx = [J['layer'].index(L) for L in sel['per_seed_layers']]
                res['cells'].append(dict(
                    cond=cond, target=target, readout=rdn, mode='fixed', layer=sel['common_layer'], idx=ci,
                    test_r2_mean3=float(np.mean([per[rdn][s][ci] for s in SEEDS])),
                    test_r2_per_seed=[per[rdn][s][ci] for s in SEEDS], per_seed_layers=sel['per_seed_layers'],
                    per_seed_sel_test_r2_mean3=float(np.mean([per[rdn][s][i] for i, s in zip(ps_idx, SEEDS)])),
                    normal_test_r2_mean3=sel['common_test_r2'],
                    per_layer_test_r2_mean3=[float(np.mean([per[rdn][s][j] for s in SEEDS])) for j in range(len(axis))],
                    layers=J['layer']))
                log(model=model, task=task, cond=cond, target=target, readout=rdn, layer=sel['common_layer'],
                    fixed=round(res['cells'][-1]['test_r2_mean3'], 4), normal=round(sel['common_test_r2'], 4))
    (RES / model / task / 'fixed.json').write_text(json.dumps(res, indent=1))
    (RES / model / task / 'FIXED_DONE').write_text(time.strftime('%F %T'))
    return res


def _old_sec5():
    out = {}
    with OLD_SEC5.open() as f:
        for r in csv.DictReader(f):
            out[(r['model'], r['mode'], r['task'], r['target'])] = r
    return out


def anchor(model):
    """Previous window + previous labels + previous positions -> previous numbers."""
    from gpu_readout import run_feature_gpu
    from pkgbridge import load_npz, predict_head
    R = FL.pkg()['R']
    cand = PF.CAND.get(model)
    aroot = RES / model / 'anchor_old'
    aroot.mkdir(parents=True, exist_ok=True)
    sec5 = _old_sec5()
    rep = dict(model=model, window='old (prefix 33; 32-frame models rint(linspace(0,32,32)))', positions=cand or 'all',
               ridge_normal=[], temporal=[], mlp=[])
    for task, tg in TARGETS.items():
        conf(model, task, 'ordered', win='old', out=aroot / task, positions=cand)
        rs, x0, axis = _load(model)
        heads = {}
        for seed in SEEDS:
            run_feature_gpu(rs, x0, task, seed, 'pca16', FL.KEY, output_root=aroot / task / 'ridge_normal')
            for target in tg:
                d = aroot / task / 'ridge_normal' / f'{task}_{seed}_pca16_{FL.KEY}' / target
                s = json.loads((d / 'summary.json').read_text())
                heads[(seed, target)] = (s['setting']['layer'] - 1, load_npz(d / 'locked_head.npz'), s['metrics']['r2'])
                o = FL.old_ridge(model, seed, target)
                row = dict(task=task, target=target, seed=seed, new=s['metrics']['r2'], new_layer=s['setting']['layer'])
                if o is not None:
                    with np.load(d / 'predictions.npz') as z:
                        row.update(old=o['r2'], old_layer=o['layer'], diff=s['metrics']['r2'] - o['r2'],
                                   pred_maxdiff=float(np.abs(z['prediction'] - o['pred']).max()))
                rep['ridge_normal'].append(row)
        for cond in ('static', 'terminal', 'shuffle'):
            CTX['mode'] = cond
            _, xc, axc = _load(model)
            assert axc == axis
            for target in tg:
                y = R.y_for(rs, target)
                fx, rf = [], []
                for seed in SEEDS:
                    _, _, te = R.split_masks(rs, seed)
                    i, h, _ = heads[(seed, target)]
                    fx.append(r2(y[te], predict_head(xc[:, i], h)[te]))
                    s = run_feature_gpu(rs, xc, task, seed, 'pca16', f'{cond}_target', output_root=aroot / task / f'ridge_{cond}')
                    d = aroot / task / f'ridge_{cond}' / f'{task}_{seed}_pca16_{cond}_target' / target
                    rf.append(json.loads((d / 'summary.json').read_text())['metrics']['r2'])
                o = sec5.get((model, cond, task, target))
                row = dict(task=task, target=target, cond=cond, fixed_new=float(np.mean(fx)), refit_new=float(np.mean(rf)),
                           normal_new=float(np.mean([heads[(s, target)][2] for s in SEEDS])))
                if o:
                    row.update(fixed_old=float(o['fixed_r2']), refit_old=float(o['refit_r2']), normal_old=float(o['normal_r2']))
                    row.update(fixed_diff=row['fixed_new'] - row['fixed_old'], refit_diff=row['refit_new'] - row['refit_old'],
                               normal_diff=row['normal_new'] - row['normal_old'])
                rep['temporal'].append(row)
        CTX['mode'] = 'ordered'
    for task in ('friction', 'kinematics'):
        old = (OLD_FRIC / model / f'layerwise_{model}.json') if task == 'friction' else (OLD_KIN / model / 'orig_kinematics' / f'layerwise_{model}.json')
        if not old.exists():
            continue
        OJ = json.loads(old.read_text())
        conf(model, task, 'ordered', win='old', out=aroot / task, positions=None)
        rs, x, axis = _load(model)
        assert axis == OJ['axis'], (axis[:3], OJ['axis'][:3])
        mt = FL.mlp(model, rs, x, axis, aroot / task / 'mlp_all_layers', seeds=[91801])
        for target in TARGETS[task]:
            new = [l['test_r2'] for l in mt[91801][target]['layers']]
            oldv = [e['mlp']['91801']['test_r2'] for e in OJ['per_layer'][target]]
            d = np.abs(np.array(new) - np.array(oldv))
            rep['mlp'].append(dict(task=task, target=target, seed=91801, n_layers=len(new), median_abs_diff=float(np.median(d)),
                                   max_abs_diff=float(d.max()), sel_layer_new=mt[91801][target]['selected_idx'] + 1,
                                   sel_test_new=mt[91801][target]['selected_test_r2'],
                                   sel_test_old=OJ['selected'][target]['mlp']['per_seed_test_r2'][0],
                                   sel_layer_old=OJ['selected'][target]['mlp']['per_seed_layers'][0]))
    rd = [abs(r['diff']) for r in rep['ridge_normal'] if 'diff' in r]

    def tol(new, old):
        return abs(new - old) <= max(0.02, 0.02 * abs(old))
    tf = [r for r in rep['temporal'] if 'fixed_old' in r]
    rep['ridge_normal_max_abs_diff'] = max(rd) if rd else None
    rep['temporal_cells_compared'] = len(tf)
    rep['temporal_cells_out_of_tol'] = [(r['task'], r['target'], r['cond'], round(r['fixed_diff'], 4), round(r['refit_diff'], 4))
                                        for r in tf if not (tol(r['fixed_new'], r['fixed_old']) and tol(r['refit_new'], r['refit_old']))]
    rep['mlp_median_abs_diff_max'] = max((r['median_abs_diff'] for r in rep['mlp']), default=None)
    rep['anchor_ok'] = bool(rd) and max(rd) <= 0.01 and len(tf) > 0 and not rep['temporal_cells_out_of_tol'] and \
        (rep['mlp_median_abs_diff_max'] is None or rep['mlp_median_abs_diff_max'] <= 0.01)
    (aroot / 'anchor_check.json').write_text(json.dumps(rep, indent=1))
    if rep['anchor_ok']:
        (aroot / 'ANCHOR_OK').write_text(time.strftime('%F %T'))
    log(model=model, stage='anchor', ok=rep['anchor_ok'], ridge=rep['ridge_normal_max_abs_diff'],
        temporal_bad=rep['temporal_cells_out_of_tol'], mlp=rep['mlp_median_abs_diff_max'])
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, choices=list(PF.KIND))
    ap.add_argument('--stage', required=True, choices=['anchor', 'run', 'fixed'])
    ap.add_argument('--task', choices=list(TARGETS))
    ap.add_argument('--cond', choices=list(CONDS))
    a = ap.parse_args()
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
