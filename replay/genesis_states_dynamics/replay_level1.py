"""Level-1 replay for Genesis physical states / dynamical parameters (Tables 4, 8, 13, 14).

Recomputes every paper number of these tables from the released per-sample predictions and manifest,
using the released readout math (data_generation/high_contrast_motion/probe_math.py), and the
released bootstrap procedure of rerun_pipeline/analysis/p15_ci.py (re-implemented here without features).
Run from anywhere:  python replay_level1.py   (paths are resolved relative to this file; CPU only)
Outputs: replay_cells.csv (cell-level), replay_errors.csv (summary per item).
"""
import csv, importlib.util, json, os, sys
from collections import defaultdict
import numpy as np
from prediction_files import prediction_file
from scipy.stats import rankdata

HERE = os.path.dirname(os.path.abspath(__file__))
REL = os.path.abspath(os.path.join(HERE, '..', '..'))
A = 'genesis_states_dynamics'
spec = importlib.util.spec_from_file_location('probe_math', f'{REL}/code/{A}/data_generation/high_contrast_motion/probe_math.py')
PM = importlib.util.module_from_spec(spec); spec.loader.exec_module(PM)
SEEDS = [91801, 91802, 91803]
TASKS_CI = ['mass', 'force', 'friction', 'gravity', 'rotation', 'contact', 'direction', 'kinematics', 'acceleration']
B = 1000

def main():
    paper = list(csv.DictReader(open(f'{HERE}/paper_values.csv')))
    P = defaultdict(lambda: defaultdict(lambda: ([], [])))
    for r in csv.DictReader(open(prediction_file(f'{REL}/predictions/{A}', 'states'))):
        if r['split'] == 'test':
            t, p = P[(r['model'], r['task'], r['target'])][int(r['partition_seed'])]
            t.append(float(r['truth'])); p.append(float(r['prediction']))
    val = {}
    for k, d in P.items():
        val[k] = float(np.mean([PM.r2(np.array(d[s][0]), np.array(d[s][1])) for s in SEEDS]))
    idx = list(csv.DictReader(open(f'{REL}/readouts/{A}/table3_table14_first_round/selected_heads_index.csv')))
    summ = defaultdict(list)
    for r in idx: summ[(r['model'], r['task'], r['target'])].append(float(r['test_r2']))
    cells = []
    for p in paper:
        if p['table'] in ('Table 13', 'Table 4') and p['task']:
            k = (p['model'], p['task'], p['target']); v = val[k]; s = float(np.mean(summ[k]))
            cells.append(dict(p, replay_value=v, original_summary_value=s, abs_err_vs_paper=abs(round(v, 3) - float(p['paper_value'])),
                              abs_err_vs_summary=abs(v - s), status='exact' if abs(round(v, 3) - float(p['paper_value'])) < 1e-9 else 'mismatch'))
    models = []
    for p in paper:
        if p['model'] and p['model'] not in models and p['table'] == 'Table 4': models.append(p['model'])
    summary_cells = [c for c in cells if c['table'] == 'Table 4']
    rows3 = []
    for c in summary_cells:
        if c['row'] not in rows3: rows3.append(c['row'])
    groups = {'Group rank: Physical states (6 targets)': rows3[:6], 'Group rank: Dynamical parameters (5 targets)': rows3[6:]}
    for g, rs in groups.items():
        V = np.array([[round(next(c['replay_value'] for c in summary_cells if c['row'] == r and c['model'] == m), 3) for m in models] for r in rs])
        mean = np.vstack([rankdata(-x, method='average') for x in V]).mean(0)
        final = rankdata(np.round(mean, 9), method='min')
        for m, f in zip(models, final):
            p = next(x for x in paper if x['row'] == g and x['model'] == m)
            cells.append(dict(p, replay_value=int(f), original_summary_value='', abs_err_vs_paper=abs(int(f) - int(p['paper_value'])), abs_err_vs_summary='',
                              status='exact' if int(f) == int(p['paper_value']) else 'mismatch'))
    man = list(csv.DictReader(open(f'{REL}/manifests/{A}/genesis_main_manifest.csv')))
    ntest = {(t, s): len({r['group'] for r in man if r['task'] == t and r['split_' + str(s)] == 'test'}) for t in TASKS_CI for s in SEEDS}
    D = defaultdict(lambda: defaultdict(list))
    for r in csv.DictReader(open(prediction_file(f'{REL}/predictions/{A}', 'direction'))):
        if r['split'] == 'test':
            D[r['model']][int(r['partition_seed'])].append(r)
    const_mae = []
    for m, per in D.items():
        rng = np.random.default_rng(20261105)
        for t in TASKS_CI[:TASKS_CI.index('direction')]:
            for s in SEEDS:
                n = ntest[(t, s)]
                for _ in range(B): rng.integers(n, size=n)
        seeds = []
        for s in SEEDS:
            rs = per[s]
            y = np.array([[float(r['truth_cos']), float(r['truth_sin'])] for r in rs]); p = np.array([[float(r['pred_cos']), float(r['pred_sin'])] for r in rs])
            c = np.array([[float(r['constant_cos']), float(r['constant_sin'])] for r in rs]); const_mae.append(float(PM.angular_errors(y, c).mean()))
            g = np.array([r['group'] for r in rs]); units = [np.flatnonzero(g == u) for u in np.unique(g)]
            assert len(units) == ntest[('direction', s)]
            draws = [np.concatenate([units[j] for j in rng.integers(len(units), size=len(units))]) for _ in range(B)]
            seeds.append((y, p, draws))
        point = float(np.mean([PM.angular_errors(y, p).mean() for y, p, _ in seeds]))
        bs = np.array([np.nanmean([PM.angular_errors(y[dr[b]], p[dr[b]]).mean() for y, p, dr in seeds]) for b in range(B)])
        lo, hi = np.nanquantile(bs, [.025, .975])
        for k, v in (('MAE', point), ('CI low', lo), ('CI high', hi)):
            pp = next(x for x in paper if x['table'] == 'Table 14' and x['model'] == m and x['row'] == k)
            e = abs(round(float(v), 3) - float(pp['paper_value']))
            cells.append(dict(pp, replay_value=float(v), original_summary_value='', abs_err_vs_paper=e, abs_err_vs_summary='', status='exact' if e < 1e-9 else 'mismatch'))
    for pp in [x for x in paper if x['table'] == 'Table 8']:
        rs = [r for r in man if (pp['task'] == '' or r['task'] == pp['task'])]
        v = {'Traj.': len(rs), 'Groups': len({r['group'] for r in rs}),
             'Obs. (s)': sorted({float(r['observation_seconds']) for r in rs}), 'Future (s)': sorted({float(r['future_seconds']) for r in rs})}[pp['target']]
        if isinstance(v, list): assert len(v) == 1; v = v[0]
        e = abs(float(v) - float(pp['paper_value']))
        cells.append(dict(pp, replay_value=v, original_summary_value='', abs_err_vs_paper=e, abs_err_vs_summary='', status='exact' if e < 1e-9 else 'mismatch'))
    w = csv.DictWriter(open(f'{HERE}/replay_cells.csv', 'w', newline=''), fieldnames=list(cells[0].keys())); w.writeheader(); w.writerows(cells)
    items = defaultdict(list)
    for c in cells: items[c['table'] + (' ranks' if 'rank' in c['row'] else '')].append(c)
    with open(f'{HERE}/replay_errors.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['item', 'level', 'n_samples', 'max_abs_err', 'metric_paper', 'metric_replay', 'status', 'note'])
        npred = {'Table 13': 'test rows of 10 models x 26 targets x 3 partitions', 'Table 4': 'subset of Table 13 predictions', 'Table 4 ranks': 'computed from printed values',
                 'Table 14': 'test rows of 6 models x 3 partitions (128 each)', 'Table 8': '1332 manifest rows'}
        for it, cs in items.items():
            ok = sum(c['status'] == 'exact' for c in cs)
            me = max(float(c['abs_err_vs_paper']) for c in cs)
            es = [float(c['abs_err_vs_summary']) for c in cs if c['abs_err_vs_summary'] != '']
            w.writerow([it, 1, npred.get(it, ''), f'{me:.3g}', f'{len(cs)} printed cells', f'{ok}/{len(cs)} equal after rounding to the printed precision',
                        'pass' if ok == len(cs) else 'fail', ('max |replay - original summary.json| = %.2e' % max(es)) if es else ''])
        w.writerow(['Appendix F.2 constant direction baseline', 1, 'direction test rows', '', 'about 90 deg', '%.3f deg (mean over 6 models x 3 partitions)' % np.mean(const_mae), 'pass' if abs(np.mean(const_mae) - 90) < 2 else 'check', 'constant = training+validation mean vector'])
        l3 = f'{HERE}/replay_level3_dinov3_vitl16_frame_mass.csv'
        if os.path.exists(l3):
            e3 = [float(r['abs_err']) for r in csv.DictReader(open(l3))]
            w.writerow(['Level 3: DINOv3 ViT-L/16 re-extracted features + released mass heads', 3, f'{len(e3)} head applications (8 episodes x 3 partitions)',
                        f'{max(e3):.3g}', 'released per-sample predictions', 'predictions from re-extracted features', 'pass' if max(e3) < 1e-2 else 'check', 'GPU re-extraction with the released first-round pipeline'])
        else:
            w.writerow(['Level 3: DINOv3 ViT-L/16 re-extracted features + released mass heads', 3, '8 episodes', '', '', '', 'pending GPU', 'command in README.md'])
    print(open(f'{HERE}/replay_errors.csv').read())

if __name__ == '__main__':
    main()
