#!/usr/bin/env python3
"""SSv2 collision summary with exactly the columns of VE/tables/05_ssv2_main.csv.

Old rows (vjepa2_vitg_384, vjepa21_vitG) are read from ssv2_collision_probe/results (not rerun);
new rows from VE/code/exp_ssv2/results/<ckpt>/R{0,1,3}.json. Rows whose three heads are not all
finished are reported as missing on stderr and left out. Read-only on inputs; CPU only.
Usage: python -I summarize.py [--out results/ssv2_main_all.csv]
"""
import os
import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD_RES = Path(os.environ.get('OUTPUT_ROOT', './outputs')) / 'results/ssv2'
OLD_ROWS = ('vjepa2_vitg_384', 'vjepa21_vitG')
ORDER = ['vjepa2_vitl_256', 'vjepa2_vith_256', 'vjepa2_vitg_256', 'vjepa2_vitg_384',
         'vjepa21_vitb', 'vjepa21_vitl', 'vjepa21_vitg', 'vjepa21_vitG',
         'videomaev2_b', 'videomaev2_g', 'videoprism_b', 'videoprism_l',
         'qwen3vl_2b_vis', 'qwen3vl_4b_vis', 'qwen3vl_8b_vis']
HEADS = ('R0', 'R1', 'R3')
HEAD_CN = {'R0': 'linear logistic regression (time mean)', 'R1': 'statistics MLP (mean/max/std)', 'R3': 'attention pooling (learned queries)'}
COLUMNS = ['model', 'head_cn', 'head_code', 'layer_0based', 'block', 'param', 'threshold', 'n_seeds', 'n_dev',
           'n_test'] + [f'test_{k}{s}' for k in ('balanced_accuracy', 'auroc', 'f1', 'matched_auroc')
                        for s in ('', '_ci_lo', '_ci_hi')] + \
          ['dev_balanced_accuracy', 'dev_auroc', 'dev_f1', 'dev_matched_auroc', 'dev_mean_seed_auroc_selection']


def param(h, s):
    if h == 'R0':
        return f"正则 C={s['C']:g}"
    return '—' if h == 'R1' else f"查询数={s['num_queries']}"


def block_name(d, layer):
    layers = d.get('feature_meta', {}).get('layers') or d.get('feature_meta', {}).get('protocol', {}).get('layers')
    return layers[layer] if layers and layer < len(layers) else f'blocks.{layer}'


def row(model, h, d):
    te, dv, s = d['test']['ensemble'], d['dev']['ensemble'], d['selection']
    ci = te['bootstrap_ci']
    r = dict(model=model, head_cn=HEAD_CN[h], head_code=h, layer_0based=s['layer'], block=block_name(d, s['layer']),
             param=param(h, s), threshold=d['thresholds']['ensemble'], n_seeds=len(d['test']['seeds']),
             n_dev=dv['n_videos'], n_test=te['n_videos'])
    for k in ('balanced_accuracy', 'auroc', 'f1', 'matched_auroc'):
        r[f'test_{k}'], r[f'test_{k}_ci_lo'], r[f'test_{k}_ci_hi'] = te[k], ci[k]['lo'], ci[k]['hi']
    for k in ('balanced_accuracy', 'auroc', 'f1', 'matched_auroc'):
        r[f'dev_{k}'] = dv[k]
    r['dev_mean_seed_auroc_selection'] = '' if h == 'R0' else s['selection_mean_seed_auroc']
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results-root', type=Path, default=HERE / 'results')
    ap.add_argument('--rows', nargs='*', default=None)
    ap.add_argument('--no-old', action='store_true')
    ap.add_argument('--out', type=Path, default=HERE / 'results/ssv2_main_all.csv')
    a = ap.parse_args()
    rows_wanted = a.rows or ORDER
    out, missing = [], []
    for m in rows_wanted:
        base = OLD_RES if (m in OLD_ROWS and not a.no_old) else a.results_root
        paths = [base / m / f'{h}.json' for h in HEADS]
        if not all(p.exists() for p in paths):
            missing.append(m)
            continue
        for h, p in zip(HEADS, paths):
            out.append(row(m, h, json.loads(p.read_text())))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_suffix('.tmp')
    with tmp.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, COLUMNS)
        w.writeheader()
        w.writerows(out)
    tmp.replace(a.out)
    print(f'wrote {a.out}: {len(out)} rows ({len(out) // 3} models); missing: {missing}', file=sys.stderr)
    for r in out:
        print(f"{r['model']:18s} {r['head_code']} {r['block']:>12s} AUROC={r['test_auroc']:.4f} "
              f"bacc={r['test_balanced_accuracy']:.4f}", file=sys.stderr)


if __name__ == '__main__':
    main()
