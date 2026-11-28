"""native-predictor interventions main dose-response with per-dose controls controls in the same panels.
y = drop of the frozen future readout R2 (baseline - edited), test set, mean over 3 seeds.
  LEACE (chosen apply rule)      : seed mean, error bar = sd over seeds
  random directions (10/dose)    : mean over draws and seeds, band = +-1 sd over the 10 draws (seed-averaged)
  shuffled-label LEACE (1/dose)  : seed mean (global permutation for signed omega)
  oracle (erase the future target itself, same rule) : from results/native-interventions/native_dose.csv (w=main), seed mean
Outputs results/native_dose_controls/native_main_with_dose_controls.{pdf,png}
"""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import os
T = Path(os.environ.get('OUTPUT_ROOT', 'outputs')) / 'results'
PANELS = [('friction', 'friction_mu', 'future_displacement', 'Friction: erase μ → future displacement'),
          ('friction', 'speed_terminal', 'future_displacement', 'Friction: erase current speed → future displacement'),
          ('rotation', 'damping_c', 'future_angle_abs', 'Rotation: erase c → |future angle| (primary)'),
          ('rotation', 'damping_c', 'future_angle', 'Rotation: erase c → signed future angle'),
          ('rotation', 'omega_terminal', 'future_angle', 'Rotation: erase ω → signed future angle (primary)'),
          ('rotation', 'omega_terminal', 'future_angle_abs', 'Rotation: erase ω → |future angle|')]
COL = dict(leace='#2a78d6', rand='#eb6834', shuf='#1baf7a', oracle='#eda100')
INK, MUTED, GRID = '#0b0b0b', '#52514e', '#e4e3df'
DOSES = [0.25, 0.5, 0.75, 1.0]

dosectrl = list(csv.DictReader(open(T / 'native_dose_controls' / 'dose_controls.csv')))
main = [r for r in csv.DictReader(open(T / 'native_vjepa21_interventions' / 'native_dose.csv')) if r['weights'] == 'main' and r['op'] == 'erase']
f = lambda v: float(v) if v not in ('', None) else np.nan

plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': MUTED,
                     'xtick.color': MUTED, 'ytick.color': MUTED})
fig, axes = plt.subplots(2, 3, figsize=(13, 7.2), sharex=True)
for ax, (scene, var, fut, title) in zip(axes.ravel(), PANELS):
    ax.grid(axis='y', color=GRID, lw=0.8)
    ax.axhline(0, color=MUTED, lw=0.8)
    L, R, Rsd, S = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list)
    for r in dosectrl:
        if r['scene'] == scene and r['var'] == var and r['future'] == fut:
            d = float(r['dose'])
            L[d].append(f(r['leace_drop']))
            R[d].append(f(r['random_full_erase_drop_mean']))
            Rsd[d].append(f(r['random_full_erase_r2_sd']))
            S[d].append(f(r.get('label_shuffle_global_erase_drop_mean')))
    O = defaultdict(list)
    for r in main:
        if r['scene'] == scene and r['var'] == fut and r['future'] == fut:
            O[float(r['dose'])].append(f(r['drop']))
    xs = [0] + DOSES
    lm = [0] + [np.mean(L[d]) for d in DOSES]
    lsd = [0] + [np.std(L[d]) for d in DOSES]
    rm = np.array([0] + [np.mean(R[d]) for d in DOSES])
    rsd = np.array([0] + [np.mean(Rsd[d]) for d in DOSES])
    sm = [0] + [np.mean(S[d]) for d in DOSES]
    if O:
        om = [0] + [np.mean(O[d]) if O[d] else np.nan for d in DOSES]
        ax.plot(xs, om, color=COL['oracle'], lw=2, ls='--', marker='D', ms=4, label='oracle (erase target itself)', zorder=2)
    ax.fill_between(xs, rm - rsd, rm + rsd, color=COL['rand'], alpha=0.25, lw=0)
    ax.plot(xs, rm, color=COL['rand'], lw=2, marker='s', ms=6, mec='#fcfcfb', label='random direction, 10 draws (mean ± sd)', zorder=3)
    ax.plot(xs, sm, color=COL['shuf'], lw=2, marker='^', ms=6, mec='#fcfcfb',
            label='shuffled-label LEACE (global permutation)', zorder=3)
    ax.errorbar(xs, lm, yerr=lsd, color=COL['leace'], lw=2, marker='o', ms=6, mec='#fcfcfb', capsize=3,
                label='LEACE (chosen rule), sd over seeds', zorder=4)
    ax.set_title(title, fontsize=9, color=INK, loc='left')
    ax.set_xticks([0] + DOSES)
axes[0, 0].legend(frameon=False, fontsize=7.5, loc='upper left')
for ax in axes[:, 0]:
    ax.set_ylabel('drop of future readout R² (baseline − edited)')
for ax in axes[1]:
    ax.set_xlabel('deletion strength s')
fig.suptitle('native-predictor interventions (V-JEPA 2.1-L native predictor, token-level LEACE, object/background class-specific erasers): '
             'all test videos (friction 32, rotation 48) × 3 seeds', fontsize=9.5, color=INK, x=0.01, ha='left')
fig.tight_layout(rect=(0, 0, 1, 0.96))
for ext in ('pdf', 'png'):
    fig.savefig(T / 'native_dose_controls' / f'native_main_with_dose_controls.{ext}', dpi=160)
print('saved')
