"""Level-1 replay of Table 21 (pooled-representation deletion/exchange with fixed future readouts).

Recomputes every Table 21 cell from the released per-seed result files, using the released aggregation code
(code/interventions_editors/pooled/edits/graded_edits_tables.py: collect + mean_rows) and the three-seed mean of the
PCA16 full-space random control (same aggregation as random_controls_tables.py).  Compares with the printed values
(paper_values_table21.csv) and with the released seed-mean table.
usage: python replay_pooled_level1.py      (run from anywhere; paths are relative to the release root)
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

RR = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(RR / 'code/interventions_editors/pooled/edits'))
sys.path.insert(0, str(RR / 'code/interventions_editors/pooled/readout'))
import graded_edits_tables as GT

PRED = RR / 'predictions/interventions_editors/pooled'
GT.OUT = PRED
long = GT.collect('main')
mr = GT.mean_rows(long)
idx = {(r['model'], r['task'], r['future'], r['edit'], r['kind'], float(r['alpha'])): r for r in mr}

full = defaultdict(list)
for p in sorted((PRED / 'main').glob('*/*/random_controls_summary.json')):
    s = json.loads(p.read_text())
    for tag, e in s['edits'].items():
        for d in e['deletion']:
            if 'random_full' in d and d['random_full']['future_frac_oracle_median'] is not None:
                full[(s['model'], s['task'], s['future'], tag, float(d['alpha']))].append(d['random_full']['future_frac_oracle_median'])


def value(model, scene, tag, fut, col):
    g = lambda kind, a, f: idx[(model, scene, fut, tag, kind, a)][f]
    if col.endswith('_before') or col.endswith('_after'):
        var = {'edited': 'edited_r2', 'nontarget': 'nontarget_r2', 'future': 'future_r2'}[col.split('_')[0]]
        return g('baseline', 0.0, var) if col.endswith('_before') else g('leace', 1.0, var)
    if col.startswith('deletion_alpha'):
        return g('leace', float(col[len('deletion_alpha'):]), 'future_frac_oracle')
    if col == 'control_pca16_full_random':
        v = full[(model, scene, fut, tag, 1.0)]
        return float(np.mean(v)) if v else None
    kind = {'control_support_random': 'random_support', 'control_global_label_permutation': 'label_permute_global',
            'control_within_group_shuffle': 'label_shuffle', 'exchange_over_oracle': 'exchange'}[col]
    return g(kind, 1.0, 'future_frac_oracle')


def fmt(v, nd):
    s = f'{v:.{nd}f}'
    return s[1:] if s.startswith('-') and float(s) == 0 else s


ref = {(r['model'], r['task'], r['future'], r['edit'], r['kind'], float(r['alpha'])): r
       for r in csv.DictReader(open(PRED / 'seed_mean_table.csv'))}
rows, counts, maxerr, maxref = [], defaultdict(int), 0.0, 0.0
for r in csv.DictReader(open(HERE / 'paper_values_table21.csv')):
    nd = len(r['paper_value'].split('.')[1])
    v = value(r['model'], r['scene'], r['edit_tag'], r['future'], r['column'])
    pv = float(r['paper_value'])
    if v is None:
        st = 'untraced'
    elif fmt(v, nd) == fmt(pv, nd):
        st = 'exact'
    elif abs(v - pv) <= 10 ** -nd + 1e-12:
        st = 'rounding'
    else:
        st = 'mismatch'
    counts[st] += 1
    if v is not None:
        maxerr = max(maxerr, abs(round(v, nd) - pv))
    rows.append(dict(r, reproduced_value=repr(v), reproduced_rounded=fmt(v, nd) if v is not None else '', match=st))
with open(HERE / 'replay_table21_level1.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for k, r in idx.items():
    o = ref.get(k)
    if o is None:
        continue
    for fld in ('edited_r2', 'nontarget_r2', 'future_r2', 'future_frac_oracle'):
        if r.get(fld) is not None and o.get(fld) not in ('', None):
            maxref = max(maxref, abs(r[fld] - float(o[fld])))
maxex, nex = 0.0, 0
for p in sorted((PRED / 'main').glob('*/*/exchange_predictions_recomputed.npz')):
    s = json.loads((p.parent / 'summary.json').read_text())
    with np.load(p) as d:
        y = d['truth']
        for tag in 'PSIF':
            donor = d[f'{tag}_donor']
            e1 = next(x for x in s['edits'][tag]['exchange'] if x['dose'] == 1.0)
            maxex = max(maxex, abs(float(np.mean(abs(d[f'{tag}_swap1'] - y[donor]))) - e1['donor_mae']),
                        abs(float(np.mean(abs(d[f'{tag}_oracle_swap1'] - y[donor]))) - e1['oracle_donor_mae']),
                        abs(float(np.mean(abs(d['baseline'] - y[donor]))) - e1['original_donor_mae']))
            nex += 1
print(json.dumps(dict(cells=len(rows), **counts, max_abs_err_rounded_vs_paper=maxerr,
                      max_abs_err_vs_released_seed_mean_table=maxref, exchange_prediction_checks=nex,
                      max_abs_err_exchange_predictions_vs_summary=maxex)))
