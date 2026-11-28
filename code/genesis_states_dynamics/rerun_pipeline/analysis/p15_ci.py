"""rerun: bootstrap CIs (R^2 labels: fixed-denominator R^2 = 1 - MSE_boot/Var_test) for the Genesis table (40-label mean and per-label 3-seed means) from the saved per-sample
predictions of B's E0 readouts.  Resampling unit = base-condition group of the test set (as the original bootstrap),
drawn independently per (task, seed); each replicate recomputes every label's test metric, averages the 3 seeds,
then the 40 R^2 labels.  1000 replicates, rng = default_rng(20261105).
usage: python p15_ci.py --models a,b   -> T/results/rerun/{ci_mean40.csv, per_label_ci_<model>.csv}
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'readout'))
import tfeats as TF
from pkgbridge import pkg, load_npz

B = 1000


def r2(y, p):
    d = np.sum((y - y.mean(0)) ** 2)
    return 1 - np.sum((y - p) ** 2) / d if d > 1e-18 else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', default=','.join(['vjepa21_vitl', 'qwen3vl_8b_vis', 'dinov3_vitl16', 'vggt_1b', 'cosmos25_2b', 'ltx25_22b']))
    ap.add_argument('--sub', default='readouts')
    a = ap.parse_args()
    R = pkg()['R']
    from sklearn.metrics import roc_auc_score
    out = TF.T / 'results/rerun_ci'
    out.mkdir(parents=True, exist_ok=True)
    rows40 = []
    for model in a.models.split(','):
        base = TF.T / 'results/rerun_main/readouts' / model / a.sub
        if not base.exists():
            continue
        rng = np.random.default_rng(20261105)
        labels, point, boots = [], [], []
        ok = True
        for task in TF.TASKS:
            key = TF.feature_key(task, 'ordered')
            per_seed = []
            for seed in TF.SEEDS:
                d = base / f'{task}_{seed}_pca16_{key}'
                preds = {}
                for target in R.TARGETS[task]:
                    f = d / target / 'predictions.npz'
                    if not f.exists():
                        ok = False
                        break
                    z = load_npz(f)
                    te = z['split'] == 'test'
                    preds[target] = (z['truth'][te], z['prediction'][te])
                    g = z['group'][te]
                if not ok:
                    break
                units = [np.flatnonzero(g == u) for u in np.unique(g)]
                draws = [np.concatenate([units[j] for j in rng.integers(len(units), size=len(units))]) for _ in range(B)]
                per_seed.append((preds, draws))
            if not ok:
                break
            for target in R.TARGETS[task]:
                def m(y, p):
                    if target == 'future_contact':
                        return roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan
                    if target == 'direction':
                        return float(R.angular_errors(y, p).mean())
                    return r2(y, p)
                pt = np.mean([m(*ps[target]) for ps, _ in per_seed])
                if target in ('future_contact', 'direction'):
                    bs = np.array([np.nanmean([m(ps[target][0][dr[b]], ps[target][1][dr[b]]) for ps, dr in per_seed]) for b in range(B)])
                else:
                    bs = np.array([np.mean([1 - np.mean((ps[target][0][dr[b]] - ps[target][1][dr[b]]) ** 2)
                                            / np.var(ps[target][0]) for ps, dr in per_seed]) for b in range(B)])
                labels.append((task, target))
                point.append(pt)
                boots.append(bs)
        if not ok:
            print(model, 'incomplete, skipped')
            continue
        idx40 = [i for i, (t, g) in enumerate(labels) if g not in ('future_contact', 'direction')]
        m40 = float(np.mean([point[i] for i in idx40]))
        b40 = np.nanmean(np.stack([boots[i] for i in idx40]), 0)
        lo, hi = np.nanquantile(b40, [.025, .975])
        rows40.append(dict(model=model, mean40=m40, ci_lo=float(lo), ci_hi=float(hi), basic_lo=float(2 * m40 - hi),
                           basic_hi=float(2 * m40 - lo), boot_bias=float(np.nanmean(b40) - m40), n_labels=len(idx40), reps=B))
        with (out / f'per_label_ci_{model}.csv').open('w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['task', 'target', 'metric', 'mean3', 'ci_lo', 'ci_hi'])
            for (t, g), p, bs in zip(labels, point, boots):
                q = np.nanquantile(bs, [.025, .975])
                w.writerow([t, g, 'auroc' if g == 'future_contact' else 'angle_mae_deg' if g == 'direction' else 'r2',
                            f'{p:.4f}', f'{q[0]:.4f}', f'{q[1]:.4f}'])
        print(model, f'{m40:.3f} pct [{lo:.3f}, {hi:.3f}] basic [{2 * m40 - hi:.3f}, {2 * m40 - lo:.3f}]', flush=True)
    with (out / f'ci_mean40{"_" + a.sub if a.sub != "readouts" else ""}.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['model', 'mean40', 'ci_lo', 'ci_hi', 'basic_lo', 'basic_hi', 'boot_bias', 'n_labels', 'reps'])
        w.writeheader()
        w.writerows(rows40)


if __name__ == '__main__':
    main()
