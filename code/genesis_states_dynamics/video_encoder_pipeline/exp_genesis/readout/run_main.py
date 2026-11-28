"""Main-set readouts (42 labels x 3 seeds, linear PCA16 + Ridge/Logistic, GPU fp64 port) for all six feature modes,
then the input controls with three heads (fixed / retrained / F-calibrated, exploratory).

usage: python run_main.py --ckpt <ckpt> [--tasks ...] [--modes ...] [--no-controls]
Output (idempotent; existing summary.json files are reused):
  results/<ckpt>/main/readouts/<task>_<seed>_pca16_<key>/<target>/{locked_head.npz, predictions.npz, summary.json, validation_grid.json}
      keys: ordered_{target|delta}, static_*, terminal_*, shuffle_*, reverse_*, ordered_global
  results/<ckpt>/main/controls/<task>_<seed>_<control>/<target>/{summary.json, predictions_fixed.npz,
      predictions_calibrated.npz, calibrator.npz}
  results/<ckpt>/main/DONE.json
Fixed head = ordered locked head at its own layer applied to the control features (temporal_readouts.py:9-42);
retrained = run_feature on the control features (readouts/<task>_<seed>_pca16_<control key>);
calibrated = F 25% calibration of the fixed head's predictions (fcal.py) — exploratory, borrowed camera list.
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
from pkgbridge import pkg, predict_head, load_npz
import feats as FT
import fcal
from gpu_readout import run_feature_gpu

MODES = ['ordered', 'static', 'terminal', 'shuffle', 'reverse', 'global']
CONTROLS = ['static', 'terminal', 'shuffle', 'reverse']
NOTE_CAL = '探索性，借用新机位校准名单（F 25% 组名单 seed_identity_plan.draft.json）'


def log(**kw):
    print(json.dumps(dict(t=time.strftime('%H:%M:%S'), **kw), ensure_ascii=False), flush=True)


def controls_for_task(ckpt, task, rows, xs, out, seeds):
    ns = pkg()
    R, B = ns['R'], ns['B']
    groups = np.array([str(r['group']) for r in rows])
    ids = [r['episode_id'] for r in rows]
    res = []
    for seed in seeds:
        tr, va, te = R.split_masks(rows, seed)
        ctr, cva = fcal.calibration_ids(seed, task)
        split = {e: R.split_value(r, seed) for e, r in zip(ids, rows)}
        assert all(split[e] == 'train' for e in ctr) and all(split[e] == 'val' for e in cva), 'calibration ids not in split'
        normal = out / 'readouts' / f'{task}_{seed}_pca16_{FT.feature_key(task, "ordered")}'
        for c in CONTROLS:
            key = FT.feature_key(task, c)
            x = xs[c]
            for target in R.TARGETS[task]:
                folder = normal / target
                dest = out / 'controls' / f'{task}_{seed}_{c}' / target
                if (dest / 'summary.json').exists():
                    continue
                dest.mkdir(parents=True, exist_ok=True)
                s = json.loads((folder / 'summary.json').read_text())
                base = dict(model=ckpt, task=task, target=target, seed=seed, control=c, feature_key=key)
                if s['status'] != 'complete':
                    R.dump(dest / 'summary.json', dict(base, status=s['status'], reason=s.get('reason')))
                    continue
                h = load_npz(folder / 'locked_head.npz')
                old = load_npz(folder / 'predictions.npz')
                assert list(old['episode_id']) == ids and np.array_equal(old['split'] == 'test', te)
                y = R.y_for(rows, target)
                assert np.array_equal(y, old['truth'])
                layer = s['setting']['layer']
                assert np.allclose(predict_head(xs['ordered'][:, layer - 1], h), old['prediction'], rtol=1e-9, atol=1e-9)
                p = predict_head(x[:, layer - 1], h)
                B.save_predictions(dest / 'predictions_fixed.npz', rows, seed, y, p, old['constant'])
                rdir = out / 'readouts' / f'{task}_{seed}_pca16_{key}' / target
                rs = json.loads((rdir / 'summary.json').read_text())
                rp = load_npz(rdir / 'predictions.npz')['prediction'] if rs['status'] == 'complete' else None
                pc, ch, info = fcal.calibrate(p, y, ids, seed, task, target)
                if pc is not None:
                    B.save_predictions(dest / 'predictions_calibrated.npz', rows, seed, y, pc, old['constant'])
                    np.savez_compressed(dest / 'calibrator.npz', **ch)
                degenerate = (c == 'static' and task == 'direction')
                result = dict(base, status='complete', test_groups=len(np.unique(groups[te])),
                              normal_metrics=s['metrics'],
                              fixed_metrics=R.metric(y[te], p[te], target, groups[te]),
                              retrained_metrics=rs.get('metrics'), retrained_setting=rs.get('setting'),
                              calibrated_metrics=R.metric(y[te], pc[te], target, groups[te]) if pc is not None else None,
                              calibration=dict(info, **{k: v for k, v in [('budget', fcal.calibration_meta(seed, task))]},
                                               note=NOTE_CAL),
                              fixed_minus_normal_ci=B.paired_ci(y[te], old['prediction'][te], p[te], groups[te], target, seed),
                              retrained_minus_normal_ci=B.paired_ci(y[te], old['prediction'][te], rp[te], groups[te], target, seed) if rp is not None else None,
                              calibrated_minus_normal_ci=B.paired_ci(y[te], old['prediction'][te], pc[te], groups[te], target, seed) if pc is not None else None,
                              fixed_head_sha=s['head_sha'], fixed_layer=layer, fixed_alpha=s['setting']['alpha'],
                              flags=dict(calibrated_exploratory=True,
                                         direction_static_degenerate=degenerate,
                                         calibration_degenerate=info.get('status') == 'degenerate'),
                              note=('重复首帧下方向任务：退化（delta 池化无运动信息；校准只能缩放平移近常数输出）' if degenerate else ''))
                R.dump(dest / 'summary.json', result)
                res.append(result)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--tasks', default=','.join(FT.TASKS))
    ap.add_argument('--modes', default=','.join(MODES))
    ap.add_argument('--seeds', default='91801,91802,91803')
    ap.add_argument('--no-controls', action='store_true')
    ap.add_argument('--out', type=Path, default=HERE / 'results')
    a = ap.parse_args()
    ns = pkg()
    out = a.out / a.ckpt / 'main'
    seeds = [int(s) for s in a.seeds.split(',')]
    modes = a.modes.split(',')
    t0 = time.time()
    for task in a.tasks.split(','):
        rows = FT.task_rows(task)
        xs = {}
        for mode in modes:
            key = FT.feature_key(task, mode)
            t = time.time()
            xs[mode] = FT.main_x(a.ckpt, task, key, rows)
            tl = time.time() - t
            t = time.time()
            for seed in seeds:
                run_feature_gpu(rows, xs[mode], task, seed, 'pca16', key, output_root=out / 'readouts')
            log(ckpt=a.ckpt, task=task, mode=mode, key=key, shape=list(xs[mode].shape), load_s=round(tl, 1),
                fit_s=round(time.time() - t, 1))
        if not a.no_controls and set(CONTROLS + ['ordered']) <= set(modes):
            t = time.time()
            controls_for_task(a.ckpt, task, rows, xs, out, seeds)
            log(ckpt=a.ckpt, task=task, stage='controls', s=round(time.time() - t, 1))
    full = a.tasks == ','.join(FT.TASKS) and set(modes) == set(MODES) and seeds == FT.SEEDS and not a.no_controls
    if full:
        n = len(list((out / 'readouts').glob('*/*/summary.json')))
        nc = len(list((out / 'controls').glob('*/*/summary.json')))
        assert n == 42 * 3 * len(MODES), n
        assert nc == 42 * 3 * len(CONTROLS), nc
        ns['C'].dump(out / 'DONE.json', dict(ckpt=a.ckpt, readout_heads=n, control_cells=nc,
                                             seconds=round(time.time() - t0, 1), finished=time.strftime('%F %T')))
    log(ckpt=a.ckpt, done=True, seconds=round(time.time() - t0, 1))


if __name__ == '__main__':
    main()
