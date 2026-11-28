"""Per-dose control summary: per-dose controls of native-predictor interventions (chosen apply rule, all test videos, 3 seeds, 10 random + 1 shuffle per dose).
  python summarize_dose_controls.py  ->  OUTPUT_ROOOUTPUT_ROOT/results/native_dose_controls/{dose_controls.csv, dose_controls_seedmean.csv, summary.txt}
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

import os
DOSE_CTRL_DIR = Path(os.environ.get('OUTPUT_ROOT', 'outputs')) / 'results' / 'native_dose_controls'
rows = []
for p in sorted(DOSE_CTRL_DIR.glob('*_*/*/d*/summary.json')):
    if not (p.parent / 'DONE').exists():
        continue
    d = json.loads(p.read_text())
    for t, f in d['future'].items():
        for dose, r in f['doses'].items():
            row = dict(scene=d['scene'], seed=d['seed'], var=d['var'], apply=d['apply'], n_test=d['n_test'], future=t,
                       dose=float(dose), baseline_r2=f['baseline_r2'], leace_r2=r['real_r2'], leace_drop=r['real_drop'],
                       own_ctx_r2_leace=d['ctx_own']['doses'][dose]['real_r2'])
            for k, v in r.items():
                if isinstance(v, dict):
                    row[f'{k}_n'] = v['n']
                    row[f'{k}_drop_mean'] = v['drop_mean']
                    row[f'{k}_r2_sd'] = v['r2_sd']
                    row[f'{k}_as_damaging_frac'] = v['as_damaging_fraction']
            rows.append(row)
idx = {(r['scene'], r['seed'], r['var'], r['future'], r['dose']): r for r in rows}
for p in sorted(DOSE_CTRL_DIR.glob('*_*/*/globalshuffle/summary.json')):
    if not (p.parent / 'DONE').exists():
        continue
    d = json.loads(p.read_text())
    for t, f in d['future'].items():
        for dose, r in f['doses'].items():
            row = idx.get((d['scene'], d['seed'], d['var'], t, float(dose)))
            v = r.get('label_shuffle_global_erase')
            if row is None or v is None:
                continue
            assert abs(row['baseline_r2'] - f['baseline_r2']) < 1e-9
            row['label_shuffle_global_erase_n'] = v['n']
            row['label_shuffle_global_erase_drop_mean'] = v['drop_mean']
            row['label_shuffle_global_erase_as_damaging_frac'] = v['as_damaging_fraction']
if not rows:
    sys.exit('no finished per-dose controls runs')
keys = list(dict.fromkeys(k for r in rows for k in r))
with open(DOSE_CTRL_DIR / 'dose_controls.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=keys)
    w.writeheader()
    w.writerows(rows)
agg = defaultdict(list)
for r in rows:
    agg[(r['scene'], r['var'], r['future'], r['dose'])].append(r)
lines, out = [], []
for k, rs in sorted(agg.items()):
    m = lambda c: float(np.mean([x[c] for x in rs if x.get(c) is not None])) if any(x.get(c) is not None for x in rs) else float('nan')
    sh = 'label_shuffle_global_erase'
    o = dict(scene=k[0], var=k[1], future=k[2], dose=k[3], n_seeds=len(rs), n_test_per_seed=rs[0]['n_test'],
             leace_drop=m('leace_drop'), random_drop_mean=m('random_full_erase_drop_mean'), random_r2_sd=m('random_full_erase_r2_sd'),
             shuffle_kind=sh, shuffle_drop=m(f'{sh}_drop_mean'), shuffle_within_group_drop_appendix=m('label_shuffle_erase_drop_mean'),
             own_ctx_r2_leace=m('own_ctx_r2_leace'))
    out.append(o)
    lines.append(f"{o['scene']:8s} {o['var']:16s} {o['future']:20s} dose {o['dose']:<4g} seeds {o['n_seeds']} n={o['n_test_per_seed']:>2}: "
                 f"LEACE drop {o['leace_drop']:+.3f} | random drop {o['random_drop_mean']:+.3f} (sd of R2 over 10 draws {o['random_r2_sd']:.3f}) | "
                 f"global-perm shuffle drop {o['shuffle_drop']:+.3f} | [appendix] within-group shuffle drop {o['shuffle_within_group_drop_appendix']:+.3f} | "
                 f"own ctx R2 after LEACE {o['own_ctx_r2_leace']:+.3f}")
with open(DOSE_CTRL_DIR / 'dose_controls_seedmean.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)
(DOSE_CTRL_DIR / 'summary.txt').write_text(
    'per-dose controls: per-dose controls for native-predictor interventions (V-JEPA 2.1-L native predictor, token-level LEACE, apply rule = results/native-interventions/apply_choice.json).\n'
    'ALL test videos of each seed (friction 32, rotation 48), 3 seeds (91801-3); per dose 10 norm-matched random_full directions '
    '(token-wise norm = same-dose LEACE delta; the same 10 directions at every dose) + 1 shuffled-label LEACE per dose with a '
    'GLOBAL permutation of the dev labels for every variable (main control; mu / speed / c added as the globalshuffle addendum, '
    'omega in the original runs); the within-group shuffle of the original mu / speed / c runs is reported as appendix. Drops = baseline R2 - edited R2 of the frozen future head; '
    'seed means. Heads: results/native-interventions/heads/; erasers: eraser.npz in every run dir and results/native-interventions/heads/leace/.\n\n'
    + '\n'.join(lines) + '\n')
print('\n'.join(lines))
