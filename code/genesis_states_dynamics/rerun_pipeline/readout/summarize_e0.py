"""Summaries of B's E0 readouts: per-label 3-seed means, 40-label mean, contact AUROC, direction error,
and comparison with the old (release / v_next) results of the same row (anchor check).

usage: python summarize_e0.py [--models a,b] [--sub readouts]
writes T/results/rerun/anchor/{per_label_<model>.csv, anchor_summary.csv, summary.txt}
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tfeats as TF
from pkgbridge import pkg

RES = TF.T / 'results/rerun_main'
VE_TAB = TF.ROOT / 'release_video_encoders/tables/01_genesis_per_label.csv'
ANCHOR = {'vjepa21_vitl': 0.796, 'ltx25_22b': 0.801, 'qwen3vl_8b_vis': 0.647, 'dinov3_vitl16': 0.473,
          'vggt_1b': 0.533, 'cosmos25_2b': 0.841, 'videomaev2_g': 0.779}


def metric_of(s, target):
    m = s['metrics']
    return m['auroc'] if target == 'future_contact' else m['angle_mae_deg'] if target == 'direction' else m['r2']


def collect(base: Path, model_dir_key=None):
    """{(task,target): [3 seed values]} from <base>/<task>_<seed>_pca16_<key>/<target>/summary.json."""
    R = pkg()['R']
    out = {}
    for task in TF.TASKS:
        key = TF.feature_key(task, 'ordered')
        for target in R.TARGETS[task]:
            vals, layers = [], []
            for seed in TF.SEEDS:
                p = base / f'{task}_{seed}_pca16_{key}' / target / 'summary.json'
                if not p.exists():
                    vals = None
                    break
                s = json.loads(p.read_text())
                vals.append(metric_of(s, target) if s['status'] == 'complete' else np.nan)
                layers.append(s.get('setting', {}).get('layer'))
            if vals is not None:
                out[(task, target)] = (vals, layers)
    return out


RELEASE_NAME = {'vjepa21_vitl': 'VJEPA-L', 'qwen3vl_8b_vis': 'Qwen3-VL-8B-Instruct-visual'}


def old_release(model):
    model = RELEASE_NAME.get(model, model)
    out = {}
    with VE_TAB.open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            if r['模型'] == model and r['读出器'].startswith('线性'):
                out[(r['任务'], r['标签'])] = [float(r[f'划分{s}_值']) for s in TF.SEEDS]
    return out


def agg(d):
    r2 = [np.mean(v[0] if isinstance(v, tuple) else v) for (t, g), v in d.items() if g not in ('future_contact', 'direction')]
    con = [np.mean(v[0] if isinstance(v, tuple) else v) for (t, g), v in d.items() if g == 'future_contact']
    dirn = [np.mean(v[0] if isinstance(v, tuple) else v) for (t, g), v in d.items() if g == 'direction']
    return dict(n_r2=len(r2), mean40=float(np.mean(r2)) if r2 else None, median40=float(np.median(r2)) if r2 else None,
                contact_auroc=con[0] if con else None, direction_err=dirn[0] if dirn else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', default=','.join(TF.MODELS))
    a = ap.parse_args()
    outdir = RES / 'anchor'
    outdir.mkdir(parents=True, exist_ok=True)
    rows_sum, lines = [], []
    for model in a.models.split(','):
        new = collect(RES / 'readouts' / model / 'readouts')
        if len(new) < 42:
            lines.append(f'{model}: only {len(new)}/42 labels complete, skipped')
            continue
        if TF.OLD_RESULTS.get(model) is not None:
            oldraw = collect(TF.OLD_RESULTS[model] / 'readouts')
            old = {k: v[0] for k, v in oldraw.items()}
        else:
            old = old_release(model)
        an, ao = agg(new), agg(old) if len(old) >= 42 else None
        diffs = []
        with (outdir / f'per_label_{model}.csv').open('w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['task', 'target', 'seed91801', 'seed91802', 'seed91803', 'mean3', 'old_mean3', 'diff', 'layers'])
            for (task, target), (vals, layers) in new.items():
                m = float(np.mean(vals))
                om = float(np.mean(old[(task, target)])) if (task, target) in old else None
                if om is not None and target not in ('direction',):
                    diffs.append(abs(m - om))
                w.writerow([task, target] + [f'{v:.6f}' for v in vals] + [f'{m:.6f}', '' if om is None else f'{om:.6f}',
                                                                         '' if om is None else f'{m - om:+.6f}', ';'.join(map(str, layers))])
        rec = dict(model=model, mean40=an['mean40'], median40=an['median40'], contact=an['contact_auroc'],
                   direction_err=an['direction_err'], old_mean40=ao['mean40'] if ao else None, anchor=ANCHOR.get(model),
                   diff_vs_anchor=an['mean40'] - ANCHOR[model] if model in ANCHOR else None,
                   max_abs_label_diff=max(diffs) if diffs else None, n_labels_diff_gt_0p01=int(sum(d > .01 for d in diffs)))
        rows_sum.append(rec)
        lines.append(json.dumps(rec))
    if rows_sum:
        with (outdir / 'anchor_summary.csv').open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows_sum[0]))
            w.writeheader()
            w.writerows(rows_sum)
    (outdir / 'summary.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
