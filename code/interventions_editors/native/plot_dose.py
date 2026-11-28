"""native-interventions dose-response figure from RES/native_dose.csv (+ control medians from native_controls.csv).

Rows: erase / swap. Columns: friction future displacement | rotation |future angle| (primary for c) |
rotation signed future angle (secondary).  y = R2 of the frozen future readout on predicted tokens, seed mean +- sd.
Series = edited variable role (fixed colour order); grey band = random_full control median (dose 1, param/state).
  python plot_dose.py obj|all
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import os
RES = Path(os.environ.get('OUTPUT_ROOT', 'outputs')) / 'results' / 'native_vjepa21_interventions'
W = sys.argv[1] if len(sys.argv) > 1 else 'main'
PANELS = [('friction', 'future_displacement', 'Friction: future displacement'),
          ('rotation', 'future_angle_abs', 'Rotation: |future angle| (primary)'),
          ('rotation', 'future_angle', 'Rotation: signed future angle (secondary)')]
SERIES = {
    'friction': [('friction_mu', 'parameter μ', '#2a78d6', 'o'), ('speed_terminal', 'current speed', '#eb6834', 's'),
                 ('end_position_y', 'irrelevant: end y', '#1baf7a', '^'), ('future_displacement', 'oracle', '#eda100', 'D')],
    'rotation': [('damping_c', 'parameter c', '#2a78d6', 'o'), ('omega_terminal', 'current ω (signed)', '#eb6834', 's'),
                 ('omega_terminal_abs', 'current |ω|', '#e87ba4', 'v'), ('end_sin2yaw', 'irrelevant: end sin2ψ', '#1baf7a', '^'),
                 ('ORACLE', 'oracle', '#eda100', 'D')],
}
SERIES['friction_p14'] = SERIES['friction']
INK, MUTED, GRID = '#0b0b0b', '#52514e', '#e4e3df'

rows = list(csv.DictReader(open(RES / 'native_dose.csv')))
ctrl = list(csv.DictReader(open(RES / 'native_controls.csv')))
agg = defaultdict(list)
base = defaultdict(list)
for r in rows:
    if r['weights'] != W:
        continue
    agg[(r['scene'], r['future'], r['var'], r['op'], float(r['dose']))].append(float(r['r2']))
    base[(r['scene'], r['future'])].append((r['seed'], float(r['baseline_r2'])))

if any(k[0] == 'friction_p14' for k in agg):
    PANELS.insert(1, ('friction_p14', 'future_displacement', 'Friction decorrelated (μ, speed independent): future displacement'))
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': MUTED,
                     'ytick.color': MUTED, 'axes.spines.top': False, 'axes.spines.right': False})
fig, axes = plt.subplots(2, len(PANELS), figsize=(4 * len(PANELS), 6.6), sharex=True)
for j, (scene, fut, title) in enumerate(PANELS):
    b = np.mean([v for _, v in dict(base[(scene, fut)]).items()]) if base[(scene, fut)] else np.nan
    bvals = [v for _, v in {s: v for s, v in base[(scene, fut)]}.items()]
    for i, op in enumerate(('erase', 'swap')):
        ax = axes[i, j]
        ax.grid(axis='y', color=GRID, lw=0.8)
        cs = [float(c['erased_r2_median']) for c in ctrl if c['weights'] == W and c['scene'] == scene
              and c['future'] == fut and c['control'] == 'random_full']
        if cs:
            ax.axhspan(min(cs), max(cs), color='#d9d8d4', alpha=0.6, lw=0, zorder=0)
        for var, lab, col, mk in SERIES[scene]:
            v = fut if var == 'ORACLE' else var
            xs, ms, sds = [0.], [np.mean(bvals)], [np.std(bvals)]
            for d in (0.25, 0.5, 0.75, 1.0):
                vals = agg.get((scene, fut, v, op, d))
                if vals:
                    xs.append(d); ms.append(np.mean(vals)); sds.append(np.std(vals))
            if len(xs) < 2:
                continue
            ms, sds = np.array(ms), np.array(sds)
            ax.fill_between(xs, ms - sds, ms + sds, color=col, alpha=0.15, lw=0)
            ax.plot(xs, ms, color=col, lw=2, ls='--' if var == fut or var == 'ORACLE' else '-', marker=mk, ms=6 if var != 'ORACLE' and var != fut else 4,
                    mec='#fcfcfb', mew=1.5, label=lab, zorder=3 if var in (fut, 'ORACLE') else 2)
        ax.set_title(f'{title}\n{op}', fontsize=9, color=INK, loc='left')
        if j == 0:
            ax.set_ylabel('future readout R² (test, seed mean ± sd)')
        if i == 1:
            ax.set_xlabel('edit dose s')
        ax.set_xticks([0, .25, .5, .75, 1])
    axes[0, j].legend(frameon=False, fontsize=7.5, loc='lower left')
LAB = {'main': 'v2 main: object-weighted, chosen apply rule', 'v1': 'v1: object-weighted, same map on all tokens (appendix)',
       'all': 'all tokens equal (appendix)'}
fig.suptitle(f'native-predictor interventions: token-level LEACE on V-JEPA 2.1-L native predictor ({LAB.get(W, W)}); '
             'grey band = random-direction control range (dose 1)', fontsize=9.5, color=INK, x=0.01, ha='left')
fig.tight_layout(rect=(0, 0, 1, 0.95))
for ext in ('pdf', 'png'):
    fig.savefig(RES / f'native_dose_response_{W}.{ext}', dpi=160)
print('saved', RES / f'native_dose_response_{W}.png')
