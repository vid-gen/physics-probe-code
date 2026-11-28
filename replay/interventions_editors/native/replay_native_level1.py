"""Level-1 replay of the native V-JEPA 2.1-L predictor interventions (paper Table 22, Figure 6(c), native prose numbers).

Recomputes every number from the released per-sample predictions
  <release>/predictions/interventions_editors/native/runs/<scene>_<seed>/<edited_var>/preds.npz
with the released metric code (code/interventions_editors/native/core.py: r2, swap_metrics) and the aggregation
rule of code/interventions_editors/native/summarize.py (ratios within each split seed, then mean over 3 seeds).
Compares with the paper values (paper_values_table22.csv, paper_values_figure6c.csv, paper_values_text.csv) and with the
original seed-mean table shipped in predictions/interventions_editors/native/summary_tables/native_seedmean.csv.
usage: python replay_native_level1.py   (run from anywhere; CPU, numpy only, < 1 min)
"""
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REL = HERE.parents[2]
sys.path.insert(0, str(REL / 'code' / 'interventions_editors' / 'native'))
import core as C

RUNS = REL / 'predictions' / 'interventions_editors' / 'native' / 'runs'
SEEDS = [91801, 91802, 91803]
ORACLE = {'future_displacement': 'future_displacement', 'future_angle': 'future_angle', 'future_angle_abs': 'future_angle_abs'}


def load(scene, seed, var):
    with np.load(RUNS / f'{scene}_{seed}' / var / 'preds.npz', allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def cond(d, name):
    return list(d['cond_names']).index(name)


def seed_metrics(scene, seed, var, fut):
    d, o = load(scene, seed, var), load(scene, seed, ORACLE[fut])
    y = d[f'truth__{fut}']
    base = d[f'fut__{fut}'][cond(d, 'baseline')]
    out = {}
    r2b = C.r2(y, base)
    out['future_before'] = r2b
    curve = {}
    for a in ('0.25', '0.5', '0.75', '1'):
        pe = d[f'fut__{fut}'][cond(d, f'erase_{a}')]
        curve[f'erase_{a}'] = C.r2(y, pe)
    out['future_after'] = curve['erase_1']
    ob = o[f'fut__{fut}'][cond(o, 'baseline')]
    assert np.allclose(ob, base) and np.allclose(o[f'truth__{fut}'], y)
    oracle_r2 = C.r2(y, o[f'fut__{fut}'][cond(o, 'erase_1')])
    out['deletion_over_oracle'] = (r2b - curve['erase_1']) / (r2b - oracle_r2)
    donor = d['donor']
    for a in ('0', '0.25', '0.5', '0.75', '1'):
        if a == '0':
            ps = base
        else:
            ps = d[f'fut__{fut}'][cond(d, f'swap_{a}')]
        m = C.swap_metrics(y, base, ps, donor)
        dy = y[donor] - y
        slope = float(np.sum((ps - base) * dy) / max(np.sum(dy * dy), 1e-18))
        curve[f'swap_{a}_mae_reduction'] = m['original_donor_mae'] - m['donor_mae']
        if a == '1':
            out['exchange_slope'] = slope
            out['exchange_direction_accuracy'] = m['direction_accuracy']
    od = o['donor']
    os1 = o[f'fut__{fut}'][cond(o, 'swap_1')]
    dyo = y[od] - y
    oslope = float(np.sum((os1 - base) * dyo) / max(np.sum(dyo * dyo), 1e-18))
    out['exchange_slope_over_oracle'] = out['exchange_slope'] / oslope
    curve['erase_0'] = r2b
    return out, curve, len(y)


def ctx_r2(scene, seed, var, readout, cname):
    d = load(scene, seed, var)
    return C.r2(d[f'truth__{readout}'], d[f'ctx__{readout}'][cond(d, cname)])


FUT = {'friction': 'future_displacement', 'friction_decorrelated': 'future_displacement', 'rotation': 'future_angle'}


def main():
    errs, rows = [], []
    paper = list(csv.DictReader(open(HERE / 'paper_values_table22.csv')))
    cache = {}
    for p in paper:
        sc, var, col, rv = p['scene'], p['edit_var'], p['column'], p['readout_var']
        vals = []
        for s in SEEDS:
            if col in ('own_before', 'nontarget_before'):
                vals.append(ctx_r2(sc, s, var, rv, 'baseline'))
            elif col in ('own_after', 'nontarget_after'):
                vals.append(ctx_r2(sc, s, var, rv, 'erase_1'))
            else:
                key = (sc, s, var)
                if key not in cache:
                    cache[key] = seed_metrics(sc, s, var, FUT[sc])
                vals.append(cache[key][0][col])
        v = float(np.mean(vals))
        pv = float(p['paper_value'])
        rows.append(dict(item='Table 22', scene=sc, edit_var=var, column=col, readout_var=rv, paper=pv, replay=v,
                         abs_err=abs(round(v, 3) - pv), raw_err=abs(v - pv)))
    for var in ('friction_mu', 'end_position_y'):
        curves = [seed_metrics('friction', s, var, 'future_displacement')[1] for s in SEEDS]
        for a in ('0', '0.25', '0.5', '0.75', '1'):
            rows.append(dict(item='Figure 6(c) top', scene='friction', edit_var=var, column=f'future_r2_alpha_{a}',
                             readout_var='future_displacement', paper='', replay=float(np.mean([c[f'erase_{a}'] for c in curves]))))
            rows.append(dict(item='Figure 6(c) bottom', scene='friction', edit_var=var, column=f'donor_mae_reduction_alpha_{a}',
                             readout_var='future_displacement', paper='',
                             replay=float(np.mean([c[f'swap_{a}_mae_reduction'] for c in curves]))))
    for sc, fut, pb, pa in (('friction', 'future_displacement', 0.915, 0.237),
                            ('friction_decorrelated', 'future_displacement', 0.361, 0.142),
                            ('rotation', 'future_angle', 0.900, -0.078)):
        for col, cname, pv in (('oracle_ctx_before', 'baseline', pb), ('oracle_ctx_after', 'erase_1', pa)):
            v = float(np.mean([ctx_r2(sc, s, fut, fut, cname) for s in SEEDS]))
            rows.append(dict(item='Appendix F text', scene=sc, edit_var=fut, column=col, readout_var=fut, paper=pv,
                             replay=v, abs_err=abs(round(v, 3) - pv), raw_err=abs(v - pv)))
    out = HERE / 'replay_native_level1_values.csv'
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['item', 'scene', 'edit_var', 'column', 'readout_var', 'paper', 'replay', 'abs_err', 'raw_err'])
        w.writeheader()
        w.writerows(rows)
    t = [r for r in rows if r['paper'] != '']
    bad = [r for r in t if r['abs_err'] > 1e-9]
    print('compared', len(t), 'paper numbers; mismatches after 3-decimal rounding:', len(bad),
          '; max raw |replay - paper| =', max(r['raw_err'] for r in t))
    for r in bad:
        print('  MISMATCH', r)
    sm = HERE.parents[2] / 'predictions' / 'interventions_editors' / 'native' / 'summary_tables' / 'native_seedmean.csv'
    if sm.exists():
        orig = {(r['scene'], r['var'], r['target'], r['op']): r for r in csv.DictReader(open(sm)) if r['weights'] == 'main'}
        mx = 0.
        for r in rows:
            if r['item'] != 'Table 22':
                continue
            key = {'future_after': ('future', 'erase', 'r2_mean'), 'deletion_over_oracle': ('future', 'erase', 'frac_of_oracle_mean'),
                   'exchange_slope': ('future', 'swap', 'redirect_slope_mean'),
                   'exchange_slope_over_oracle': ('future', 'swap', 'slope_frac_of_oracle_mean'),
                   'exchange_direction_accuracy': ('future', 'swap', 'direction_accuracy_mean'),
                   'own_after': ('ctx', 'erase', 'r2_mean'), 'nontarget_after': ('ctx', 'erase', 'r2_mean'),
                   'own_before': ('ctx', 'erase', 'baseline_r2_mean'), 'nontarget_before': ('ctx', 'erase', 'baseline_r2_mean')}.get(r['column'])
            if key is None:
                continue
            tgt = FUT[r['scene']] if key[0] == 'future' else 'ctx:' + r['readout_var']
            o = orig.get((r['scene'], r['edit_var'], tgt, key[1]))
            if o and o.get(key[2]):
                mx = max(mx, abs(float(o[key[2]]) - r['replay']))
        print('max |replay - original seed-mean table| =', mx)
    print('wrote', out)


if __name__ == '__main__':
    main()
