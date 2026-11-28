"""Genesis readouts on the extracted layer features (GPU fp64 port of the original readouts.run_feature, aligned to the
CPU original).  These runs produce the fixed future readout heads used by the interventions (and Table 5, Genesis columns).

stages
  e0       ordered main key (target; direction: delta), all pseudo-layers (sigma x layer for diffusion rows), 3 seeds
           -> RES/<model>/readouts/<task>_<seed>_pca16_<key>/<target>/{summary.json, predictions.npz, locked_head.npz, ...}
  sigstar  diffusion rows: sigma* per task by the original vote rule (select_sigma, val only) on the e0 results,
           written to RES/<model>/selected_sigma.json (+ comparison with the original sigma*), then e0@sigma*
           -> RES/<model>/readouts_sigstar/ (reference heads of the fixed-head controls)
  static   static/terminal features: retrained heads (run_feature) -> RES/<model>/readouts_static/  and
           fixed heads = ordered locked heads (e0 for no-sigma rows, e0@sigma* for diffusion rows) applied to them
           -> RES/<model>/static_fixed/<task>_<seed>_<mode>/<target>/summary.json
RES = T/results/genesis_main/readouts.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tfeats as TF
from pkgbridge import pkg, predict_head, load_npz
from gpu_readout import run_feature_gpu

RES = TF.T / ('results/genesis_main/readouts' if TF.DATASET == 'main' else 'results/genesis_decorrelated/readouts')
SIGMA_MODELS = ('cosmos25_2b', 'ltx25_22b')


def log(**kw):
    print(json.dumps(dict(t=time.strftime('%H:%M:%S'), **kw), ensure_ascii=False), flush=True)


def run_dir(model, task, seed, key, sub='readouts'):
    return RES / model / sub / f'{task}_{seed}_pca16_{key}'


def write_axis(folder: Path, axis):
    p = folder / 'feature_axis.json'
    if not p.exists():
        folder.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(dict(feature_axis=list(axis)), indent=0))


def stage_e0(model, tasks, seeds):
    for task in tasks:
        rows = TF.task_rows(task)
        key = TF.feature_key(task, 'ordered')
        t0 = time.time()
        x, axis = TF.load(model, task, key, rows)
        tl = time.time() - t0
        for seed in seeds:
            run_feature_gpu(rows, x, task, seed, 'pca16', key, output_root=RES / model / 'readouts')
            write_axis(run_dir(model, task, seed, key), axis)
        log(model=model, stage='e0', task=task, shape=list(x.shape), load_s=round(tl, 1), s=round(time.time() - t0, 1))


def stage_e0modes(model, tasks, seeds, modes=('terminal', 'global')):
    """Camera transfer: e0 heads for the terminal_* (e12) and ordered_global (e0) keys of frame models, same
    run_feature protocol / output root as stage_e0 (the earlier readouts had these keys; stage e0 only fits ordered)."""
    for task in tasks:
        rows = TF.task_rows(task)
        for mode in modes:
            key = TF.feature_key(task, mode)
            t0 = time.time()
            x, axis = TF.load(model, task, key, rows)
            for seed in seeds:
                run_feature_gpu(rows, x, task, seed, 'pca16', key, output_root=RES / model / 'readouts')
                write_axis(run_dir(model, task, seed, key), axis)
            log(model=model, stage='e0modes', task=task, key=key, shape=list(x.shape), s=round(time.time() - t0, 1))


def select_sigma(model, task, axis):
    """er_readout.select_sigma copied verbatim in logic: vote of the val-selected pseudo-layer's sigma over
    (seed, target); ties -> smallest mean ratio (best val loss in sigma / best overall), then smaller sigma."""
    R = pkg()['R']
    sig_of = {i + 1: a.split('/', 1)[0] for i, a in enumerate(axis)}
    sigmas = sorted(set(sig_of.values()), key=lambda s: TF.SIGMA.index(s))
    votes = {s: 0 for s in sigmas}
    ratios = {s: [] for s in sigmas}
    for seed in TF.SEEDS:
        d = run_dir(model, task, seed, TF.feature_key(task, 'ordered'))
        for target in R.TARGETS[task]:
            s = json.loads((d / target / 'summary.json').read_text())
            if s['status'] != 'complete':
                continue
            votes[sig_of[s['setting']['layer']]] += 1
            grid = json.loads((d / target / 'validation_grid.json').read_text())
            best = {sg: min(g['val_loss'] for g in grid if sig_of[g['layer']] == sg) for sg in sigmas}
            lo = min(best.values())
            for sg in sigmas:
                ratios[sg].append(best[sg] / lo if lo > 0 else 1.0)
    top = max(votes.values())
    tied = [s for s in sigmas if votes[s] == top]
    pick = min(tied, key=lambda s: (np.mean(ratios[s]), TF.SIGMA.index(s)))
    return pick, dict(votes=votes, tied=tied, mean_val_ratio={s: float(np.mean(v)) for s, v in ratios.items()})


def stage_sigstar(model, tasks, seeds):
    assert model in SIGMA_MODELS
    orig = json.loads((TF.T / 'B/extract_c/selected_sigma_orig.json').read_text())[model]
    sel_path = RES / model / 'selected_sigma.json'
    sel = json.loads(sel_path.read_text()) if sel_path.exists() else {}
    for task in tasks:
        rows = TF.task_rows(task)
        key = TF.feature_key(task, 'ordered')
        axis = json.loads((run_dir(model, task, seeds[0], key) / 'feature_axis.json').read_text())['feature_axis']
        pick, info = select_sigma(model, task, axis)
        sel[task] = dict(ours=pick, original=orig[task], same=pick == orig[task], **info)
        use = orig[task]
        x, ax = TF.load(model, task, key, rows, sigma=use)
        for seed in seeds:
            run_feature_gpu(rows, x, task, seed, 'pca16', key, output_root=RES / model / 'readouts_sigstar')
            write_axis(run_dir(model, task, seed, key, 'readouts_sigstar'), ax)
        log(model=model, stage='sigstar', task=task, ours=pick, original=orig[task])
    sel_path.parent.mkdir(parents=True, exist_ok=True)
    sel_path.write_text(json.dumps(sel, indent=1))


def stage_static(model, tasks, seeds, modes=('static', 'terminal')):
    ns = pkg()
    R, B = ns['R'], ns['B']
    ref_sub = 'readouts_sigstar' if model in SIGMA_MODELS else 'readouts'
    for task in tasks:
        rows = TF.task_rows(task)
        groups = np.array([str(r['group']) for r in rows])
        nkey = TF.feature_key(task, 'ordered')
        xo, axo = TF.load(model, task, nkey, rows,
                          sigma=(json.loads((TF.T / 'B/extract_c/selected_sigma_orig.json').read_text())[model][task]
                                 if model in SIGMA_MODELS else None))
        for mode in modes:
            key = TF.feature_key(task, mode)
            x, ax = TF.load(model, task, key, rows)
            assert ax == axo, 'static/terminal axis differs from the reference head axis'
            for seed in seeds:
                run_feature_gpu(rows, x, task, seed, 'pca16', key, output_root=RES / model / 'readouts_static')
                _, _, te = R.split_masks(rows, seed)
                normal = run_dir(model, task, seed, nkey, ref_sub)
                for target in R.TARGETS[task]:
                    out = RES / model / 'static_fixed' / f'{task}_{seed}_{mode}' / target
                    if (out / 'summary.json').exists():
                        continue
                    out.mkdir(parents=True, exist_ok=True)
                    s = json.loads((normal / target / 'summary.json').read_text())
                    if s['status'] != 'complete':
                        R.dump(out / 'summary.json', dict(model=model, task=task, target=target, seed=seed, mode=mode,
                                                          status=s['status']))
                        continue
                    h = load_npz(normal / target / 'locked_head.npz')
                    old = load_npz(normal / target / 'predictions.npz')
                    y = R.y_for(rows, target)
                    L = s['setting']['layer'] - 1
                    assert np.allclose(predict_head(xo[:, L], h), old['prediction'], rtol=1e-8, atol=1e-8)
                    p = predict_head(x[:, L], h)
                    B.save_predictions(out / 'predictions.npz', rows, seed, y, p, old['constant'])
                    rs = json.loads((run_dir(model, task, seed, key, 'readouts_static') / target / 'summary.json').read_text())
                    R.dump(out / 'summary.json', dict(
                        model=model, task=task, target=target, seed=seed, mode=mode, status='complete',
                        fixed_metrics=R.metric(y[te], p[te], target, groups[te]), normal_metrics=s['metrics'],
                        retrained_metrics=rs.get('metrics'), fixed_layer=s['setting']['layer'], reference=ref_sub,
                        fixed_minus_normal_ci=B.paired_ci(y[te], old['prediction'][te], p[te], groups[te], target, seed)))
            log(model=model, stage='static', task=task, mode=mode)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, choices=list(TF.MODELS))
    ap.add_argument('--stage', required=True, choices=['e0', 'sigstar', 'static', 'temporal', 'e0modes'])
    ap.add_argument('--tasks', default=','.join(TF.TASKS))
    ap.add_argument('--seeds', default='91801,91802,91803')
    ap.add_argument('--modes', default='terminal,global', help='e0modes only')
    a = ap.parse_args()
    tasks, seeds = a.tasks.split(','), [int(s) for s in a.seeds.split(',')]
    pkg()
    if a.stage == 'temporal':
        stage_static(a.model, tasks, seeds, modes=('shuffle', 'reverse'))
    else:
        if a.stage == 'e0modes':
            stage_e0modes(a.model, tasks, seeds, modes=tuple(a.modes.split(',')))
        else:
            dict(e0=stage_e0, sigstar=stage_sigstar, static=stage_static)[a.stage](a.model, tasks, seeds)
    log(done=True, model=a.model, stage=a.stage)


if __name__ == '__main__':
    main()
