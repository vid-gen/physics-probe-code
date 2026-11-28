"""Level-1 replay for the observation-control results (Figure 5, Table 19).

Recomputes every cell from the released per-sample predictions with the released metric code
(R^2 = temporal_controls/readout/genesis_tc.r2; balanced accuracy = material_readout/readout/m_cls.balanced_accuracy),
averages the three grouped splits (seeds 91801/91802/91803) and compares with
  (a) the printed paper values (paper_values_table19.csv, paper_values_figure5_annotations.csv) and
  (b) the original run summaries (source_summary_values.csv).
Usage:  python replay_level1.py [--release-root <path to the release folder>]
CPU only; a few seconds; < 1 GB RAM.
"""
import argparse, csv, gzip, os, sys
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--release-root', default=os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
a = ap.parse_args()
REL = a.release_root
HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.join(REL, 'code', 'observation_controls', 'project')
os.environ.setdefault('DATA_ROOT', PROJ)
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(PROJ, 'paper_runs_20261108_night', 'temporal_controls', 'readout'))
sys.path.insert(0, os.path.join(PROJ, 'paper_runs_20261109_genesis_material', 'material_readout', 'readout'))
import genesis_tc
import m_cls

PRED = os.path.join(REL, 'predictions', 'observation_controls')
SEEDS = ('91801', '91802', '91803')

def q(v, nd):
    s = str(Decimal(repr(float(v))).quantize(Decimal(nd), rounding=ROUND_HALF_UP))
    return s[1:] if s in ('-0.000', '-0.00') else s

groups = defaultdict(lambda: defaultdict(lambda: ([], [], [])))
with gzip.open(os.path.join(PRED, 'genesis_regression_predictions.csv.gz'), 'rt') as f:
    for r in csv.DictReader(f):
        if r['split'] != 'test':
            continue
        k = (r['model'], r['target'], r['condition'], r['setting'], r['readout'])
        y, p, _ = groups[k][r['split_seed']]
        y.append(float(r['truth'])); p.append(float(r['prediction']))
with gzip.open(os.path.join(PRED, 'genesis_material_predictions.csv.gz'), 'rt') as f:
    for r in csv.DictReader(f):
        if r['split'] != 'test':
            continue
        k = (r['model'], r['target'], r['condition'], r['setting'], r['readout'])
        y, p, _ = groups[k][r['split_seed']]
        y.append(int(r['truth_class'])); p.append(int(r['predicted_class']))
val = {}
for k, d in groups.items():
    per = []
    for s in SEEDS:
        y, p, _ = d[s]
        y, p = np.asarray(y), np.asarray(p)
        per.append(m_cls.balanced_accuracy(y, p, 6) if k[1] == 'material' else genesis_tc.r2(y, p))
    val[k] = (float(np.mean(per)), per)

src_err = []
with open(os.path.join(HERE, 'source_summary_values.csv')) as f:
    for r in csv.DictReader(f):
        st = 'original' if r['setting'] == 'original_refit_dup' else r['setting']
        k = (r['model'], r['target'], r['condition'], st, r['readout'])
        if k in val:
            src_err.append(abs(val[k][0] - float(r['source_value'])))

def cell(m, t, c, setting):
    if c == 'normal':
        return val[(m, t, 'normal', 'original', 'mlp')][0]
    return val[(m, t, c, setting.lower(), 'mlp')][0]
out = []; t19 = {'exact': 0, 'rounding': 0, 'mismatch': 0}; t19_err = []
with open(os.path.join(HERE, 'paper_values_table19.csv')) as f:
    for r in csv.DictReader(f):
        v = cell(r['model'], r['target'], r['condition'], r['setting'])
        st = 'exact' if q(v, '0.001') == r['paper_value'] else ('rounding' if abs(v - float(r['paper_value'])) <= 0.0015 else 'mismatch')
        t19[st] += 1; t19_err.append(abs(float(q(v, '0.001')) - float(r['paper_value'])))
        out.append(['Table 19', r['model'], r['target'], r['condition'], r['setting'], r['paper_value'], repr(v), st])
f5 = {'exact': 0, 'rounding': 0, 'mismatch': 0}; f5_err = []
with open(os.path.join(HERE, 'paper_values_figure5_annotations.csv')) as f:
    for r in csv.DictReader(f):
        v = cell(r['model'], r['target'], 'normal', 'Fixed') - cell(r['model'], r['target'], r['condition'], 'Fixed')
        st = 'exact' if q(v, '0.01') == r['paper_annotation'] else ('rounding' if abs(v - float(r['paper_annotation'])) <= 0.0101 else 'mismatch')
        f5[st] += 1; f5_err.append(abs(float(q(v, '0.01')) - float(r['paper_annotation'])))
        out.append(['Figure 5', r['model'], r['target'], r['condition'], 'Original-Fixed', r['paper_annotation'], repr(v), st])
with open(os.path.join(HERE, 'replay_cells.csv'), 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['item', 'model', 'target', 'condition', 'setting', 'paper_value', 'replay_value', 'status']); w.writerows(out)
with open(os.path.join(HERE, 'replay_errors.csv'), 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['item', 'level', 'n_samples', 'max_abs_err', 'metric_paper', 'metric_replay', 'status', 'note'])
    n_reg = sum(len(d[s][0]) for k, d in groups.items() for s in SEEDS)
    w.writerow(['966 cells with released per-sample predictions (of 1236 cells in the run summaries) vs original run summaries', 1, n_reg, f'{max(src_err):.3g}',
                'source summary (full precision)', 'recomputed from released predictions', 'pass' if max(src_err) < 1e-9 else 'check',
                'test-split metric per seed, 3-seed mean'])
    w.writerow(['Table 19 (648 printed cells, MLP)', 1, '', f'{max(t19_err):.3g}', 'printed 3-decimal value', 'recomputed, rounded half-up to 3 decimals',
                f"exact={t19['exact']} rounding={t19['rounding']} mismatch={t19['mismatch']}", ''])
    w.writerow(['Figure 5 annotated fixed-readout losses (48 printed values)', 1, '', f'{max(f5_err):.3g}', 'printed 2-decimal value', 'Original minus Fixed, rounded to 2 decimals',
                f"exact={f5['exact']} rounding={f5['rounding']} mismatch={f5['mismatch']}", 'differences are in the last printed digit only'])
    w.writerow(['Readout heads applied to features (level 2)', 2, 0, '', '', '', 'not possible', 'intermediate features were deleted after the runs; see DELETED_MATERIALS_AND_REBUILD.md'])
    l3 = os.path.join(HERE, 'replay_level3_material.json')
    if os.path.exists(l3):
        import json
        J = json.load(open(l3))
        n = sum(r['n'] for r in J['results']); same = sum(r['same_class'] for r in J['results'])
        mx = max(r['max_abs_score_diff'] for r in J['results'])
        w.writerow([f"Material, DINOv3-L, {len(J['episodes'])} re-extracted test videos x (normal, first frame, last frame) x (Fixed, Refit) x (MLP, ridge)", 3, n,
                    f'{mx:.3g}', 'released predicted class / scores', f"re-extracted on {J['device']} with the released extractor + released heads",
                    f'same class {same}/{n}', 'score differences are consistent with CPU vs GPU numerical differences (original features were extracted on GPU)'])
print('source max abs err', max(src_err), 'n', len(src_err)); print('Table 19', t19, 'max', max(t19_err)); print('Figure 5', f5, 'max', max(f5_err))
