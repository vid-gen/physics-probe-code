"""Deletion experiment with the full-space random controls on re-extracted Genesis main-set features (raw-feature-space control; not printed in the paper).

usage: python run_random_controls_raw_space.py --model M --win old|new [--device cpu|cuda]
  old : previous observation window (pfeat window 'old' = frames of the previous rounds), previous labels, the previous
        locked future heads (paper_runs_20261105/results/pooled_interventions/main/heads/<m>/<cell>/future_head.npz, same layer / alpha /
        PCA16 / ridge weights).  z is recomputed from the re-extracted raw layer feature and compared with the saved z;
        LEACE, random_support, random_full and random_raw are all computed on the re-extracted features.
        Cells whose head layer is not in this round's store (LTX / Cosmos heads at a sigma other than sigma* = t671)
        are skipped here (they keep the saved-z reproduction, without random_raw).
  new : this round's window (pfeat.WINDOW: 32-frame models frames 0..31 + w32 labels; LTX / Cosmos frames 0..32, labels
        unchanged), new fixed future heads fitted with the unchanged protocol (run_feature: per-layer standardisation,
        PCA16 on train, ridge alpha grid, layer and alpha chosen on validation, refit on train+val) over ALL layers of
        this round's store (sigma* only for LTX / Cosmos); then the same deletion / controls.
Outputs: T4/res/random_controls/<old_window_reextracted|new_window>/<m>/<cell>/{summary.json,dose_long.csv}
         heads (kept): T4/results/deletion_full_space_random_controls/readout_heads/<window>/<m>/<cell>/{future_head.npz, leace.npz}
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import random_controls as RC

T4 = RC.ROOT / 'paper_runs_20261108_night'
sys.path.insert(0, os.environ.get('NIGHT_FEATURE_LOADER_DIR', str(T4 / 'feature_loader')))
import pfeat

SAVED_RUN = RC.ROOT / 'paper_runs_20261105/results/pooled_interventions/main'
RES = T4 / 'res/random_controls'
HEADS = T4 / 'results/deletion_full_space_random_controls/readout_heads'
FUT = {'mass': ['future_displacement'], 'friction': ['future_displacement'], 'rotation': ['future_angle', 'future_angle_abs']}
SEEDS = [91801, 91802, 91803]
LAB_W32 = Path(os.environ.get('GENESIS_LABELS_W32_CSV', str(T4 / 'results/genesis_temporal/labels/labels_genesis_w32.csv')))


def save_heads(dst, H, layer_name, z, rows, extra=None):
    dst.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst / 'future_head.npz', **{k: H[k] for k in H})
    np.savez_compressed(dst / 'z_pca16.npz', z_pca16=z, episode_id=np.array([r['episode_id'] for r in rows]))
    (dst / 'future_head.json').write_text(json.dumps(dict(layer_name=layer_name, **(extra or {})), indent=1, default=str))


def old(model):
    out = RES / 'old_window_reextracted' / model
    log = []
    for task in ('mass', 'friction', 'rotation'):
        rows = RC.rows_with_labels(task)
        cells = sorted(c for c in (SAVED_RUN / 'heads' / model).iterdir() if c.name.startswith(task + '_'))
        names = {c.name: json.loads((c / 'future_head.json').read_text())['layer_name'] for c in cells}
        avail = {}
        for n in sorted(set(names.values())):
            try:
                x, ax = pfeat.load(model, 'old', 'ordered', rows, positions=[n])
                avail[n] = x[:, 0]
            except (ValueError, IndexError) as e:
                print(f'[old] {model} {task} layer {n} not in this round\'s store ({type(e).__name__}) -> skipped', flush=True)
        for c in cells:
            n = names[c.name]
            if n not in avail:
                log.append(dict(cell=c.name, layer=n, status='layer not in store (kept saved-z result only)'))
                continue
            seed, fut = int(c.name.split('_')[1]), c.name.split('_', 2)[2]
            H = dict(np.load(c / 'future_head.npz'))
            s = (avail[n] - H['pp_mean']) / H['pp_scale']
            z = s @ H['components'].T
            zs = np.load(c / 'leace.npz')['z_pca16']
            dz = float(np.abs(z - zs).max() / zs.std())
            t0 = time.time()
            res = RC.run_cell(model, task, seed, fut, rows, z, (H['mean'], H['intercept'], H['weight']), out=out / c.name,
                               s_raw=s, comps=H['components'],
                               meta=dict(window='old', layer_name=n, head_source=str(c), z_max_abs_diff_vs_saved_over_sd=dz))
            save_heads(HEADS / 'old_window' / model / c.name, H, n, z, rows, dict(source=str(c)))
            log.append(dict(cell=c.name, layer=n, status='ok', z_max_abs_diff_vs_saved_over_sd=dz,
                            base_r2=res['baseline_future_r2'], s=round(time.time() - t0, 1)))
            print(json.dumps(log[-1]), flush=True)
    (out / 'run_log.json').write_text(json.dumps(log, indent=1))


def new(model, device):
    from gpu_readout import run_feature_gpu
    R = RC.pkg()['R']
    win = pfeat.WINDOW[model]
    out = RES / 'new_window' / model
    fit_root = RES / 'new_window_heads_fit' / model
    log = []
    for task in ('mass', 'friction', 'rotation'):
        rows = RC.rows_with_labels(task, LAB_W32 if win == 'w32' else None)
        x, axis = pfeat.load(model, win, 'ordered', rows)
        old_t = R.TARGETS[task]
        try:
            R.TARGETS[task] = list(FUT[task])
            for seed in SEEDS:
                run_feature_gpu(rows, x, task, seed, 'pca16', 'ordered_target', output_root=fit_root, device=device)
        finally:
            R.TARGETS[task] = old_t
        for seed in SEEDS:
            for fut in FUT[task]:
                d = fit_root / f'{task}_{seed}_pca16_ordered_target' / fut
                info = json.loads((d / 'summary.json').read_text())
                li = info['setting']['layer'] - 1
                H = dict(np.load(d / 'locked_head.npz'))
                s = (x[:, li] - H['pp_mean']) / H['pp_scale']
                z = s @ H['components'].T
                cell = f'{task}_{seed}_{fut}'
                yv = np.array([r[fut] for r in rows], float)
                _, va, _ = R.split_masks(rows, seed)
                val_r2 = 1 - info['setting']['val_loss'] / float(np.var(yv[va]))
                t0 = time.time()
                res = RC.run_cell(model, task, seed, fut, rows, z, (H['mean'], H['intercept'], H['weight']), out=out / cell,
                                   s_raw=s, comps=H['components'],
                                   meta=dict(window=win, layer_name=axis[li], layer=li + 1, n_layers=len(axis),
                                             alpha=info['setting']['alpha'], validation_future_r2=val_r2))
                save_heads(HEADS / 'new_window' / model / cell, H, axis[li], z, rows,
                           dict(window=win, layer=li + 1, alpha=info['setting']['alpha'], axis=axis))
                log.append(dict(cell=cell, layer=axis[li], base_r2=res['baseline_future_r2'], val_r2=val_r2,
                                s=round(time.time() - t0, 1)))
                print(json.dumps(log[-1]), flush=True)
        del x
    out.mkdir(parents=True, exist_ok=True)
    (out / 'run_log.json').write_text(json.dumps(log, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--win', required=True, choices=('old', 'new'))
    ap.add_argument('--device', default=None)
    a = ap.parse_args()
    RC.pkg()
    if a.win == 'old':
        old(a.model)
    else:
        new(a.model, a.device)
    (RES / ('old_window_reextracted' if a.win == 'old' else 'new_window') / a.model / 'DONE').write_text(time.strftime('%F %T'))


if __name__ == '__main__':
    main()
