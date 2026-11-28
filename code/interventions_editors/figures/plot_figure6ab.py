"""Reconstructed plotting script for Figure 6(a)(b) (NOT the original script, which was not found).

Reads figure6ab_data.csv / figure6ab_medians.csv (made by make_figure6ab_data.py from the released per-seed results)
and draws (a) pre-edit variable R^2 vs deletion / oracle for the 48 eligible combinations and (b) deletion and exchange
effects per edited variable (dots = models, ticks = medians, gray deletion segment = [global label-permutation median,
PCA16 full-random median], exchange clipped to [-0.13, 1.13] with triangles, gray exchange points = near-zero oracle).
Panel (c) is drawn by plot_figure6c.py.
usage: python plot_figure6ab.py  -> figure6ab_reconstructed.{png,pdf}
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
rows = list(csv.DictReader(open(HERE / 'figure6ab_data.csv')))
med = list(csv.DictReader(open(HERE / 'figure6ab_medians.csv')))
ORANGE, PURPLE, GRAY = '#c8693a', '#7b5aa6', '#9aa3ad'
COL = {'causal': ORANGE, 'control': PURPLE}
LABEL = {('mass', 'P'): 'Mass · m', ('mass', 'S'): 'Speed · v', ('mass', 'I'): 'Position · y',
         ('friction', 'P'): 'Friction · μ', ('friction', 'S'): 'Speed · v', ('friction', 'I'): 'Position · y',
         ('rotation', 'P'): 'Damping · c', ('rotation', 'S'): 'Ang. vel. · ω', ('rotation', 'I'): 'Orientation · sin2ψ'}
fig = plt.figure(figsize=(10, 3.0), dpi=150)
ax = fig.add_axes([0.06, 0.22, 0.28, 0.66])
for r in rows:
    if r['eligible'] == '1':
        ax.scatter(float(r['pre_edit_variable_r2']), float(r['deletion_over_oracle']), s=22, color=COL[r['role']],
                   edgecolor='white', lw=0.5, zorder=3)
ax.axhline(0, color='#bbbbbb', ls='--', lw=0.7)
ax.axhline(1, color='#bbbbbb', ls='--', lw=0.7)
ax.set_xlim(0, 1.05)
ax.set_ylim(-0.1, 1.12)
ax.set_xlabel('Pre-edit variable $R^2$')
ax.set_ylabel('Deletion / oracle')
ax.set_title('(a) Decodability vs. deletion', fontsize=9, loc='left')
order = [(m['scene'], m['edit_tag']) for m in med]
ypos = {k: len(order) - i - 1 + (2 - ['mass', 'friction', 'rotation'].index(k[0])) * 0.6 for i, k in enumerate(order)}
for j, (which, title) in enumerate([('deletion_over_oracle', 'Deletion'), ('exchange_plotted', 'Exchange')]):
    bx = fig.add_axes([0.47 + j * 0.25, 0.22, 0.22, 0.66])
    for m in med:
        k = (m['scene'], m['edit_tag'])
        y = ypos[k]
        if which == 'deletion_over_oracle':
            lo = float(m['median_control_global_label_permutation'])
            hi = float(m['median_control_pca16_full_random'])
            bx.plot([min(lo, hi), max(lo, hi)], [y, y], color=GRAY, lw=5, solid_capstyle='butt', alpha=0.7, zorder=1)
            mv = float(m['median_deletion_over_oracle'])
        else:
            mv = min(max(float(m['median_exchange_over_oracle']), -0.13), 1.13)
        bx.plot([mv, mv], [y - 0.3, y + 0.3], color='#333333', lw=1.5, zorder=4)
        for r in rows:
            if (r['scene'], r['edit_tag']) != k or r['eligible'] != '1':
                continue
            v = float(r[which])
            c = COL[r['role']]
            mk = 'o'
            if which == 'exchange_plotted':
                if r['exchange_near_zero_oracle'] == '1':
                    c = GRAY
                if r['exchange_clipped'] == '1':
                    mk = '>' if float(r['exchange_over_oracle']) > 0 else '<'
            bx.scatter(v, y, s=14, color=c, marker=mk, zorder=3, edgecolor='none')
    bx.axvline(0, color='#bbbbbb', ls='--', lw=0.7)
    bx.axvline(1, color='#bbbbbb', ls='--', lw=0.7)
    bx.set_xlim(-0.16, 1.16)
    bx.set_yticks([ypos[k] for k in order])
    bx.set_yticklabels([LABEL[k] for k in order] if j == 0 else [], fontsize=7)
    for t, k in zip(bx.get_yticklabels(), order):
        t.set_color(COL['control'] if k[1] == 'I' else '#222222')
    bx.set_title(title, fontsize=9)
    bx.set_xlabel('Effect / oracle (α = 1)' if j == 0 else '')
fig.text(0.47, 0.93, '(b) Effects by edited variable', fontsize=9)
fig.text(0.06, 0.005, 'Reconstructed from released results (not the original plotting script); panel (c): plot_figure6c.py', fontsize=6, color='#777777')
for ext in ('png', 'pdf'):
    fig.savefig(HERE / f'figure6ab_reconstructed.{ext}')
print('saved')
