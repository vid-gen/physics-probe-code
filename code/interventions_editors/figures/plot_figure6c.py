"""Reconstructed plotting script for Figure 6(c) (native V-JEPA 2.1-L predictor, original friction trajectories).

NOTE: this is a reconstructed plotting script. The original script that drew the paper figure was not found; this
script rebuilds the plotted values from the released per-sample predictions and draws an approximate replica.
Top: future-displacement R^2 of the frozen future readout on predicted tokens vs deletion strength alpha.
Bottom: donor-target MAE reduction (m) after exchange vs strength alpha (positive = movement toward the donor).
Orange = friction-coefficient edit (mu), purple = terminal y-position edit (control). Mean over three split seeds.
usage: python plot_figure6c.py [--data-only]
  writes figure6c_data.csv (always) and figure6c_reconstructed.png/pdf next to this script.
"""
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REL = HERE.parents[2]
sys.path.insert(0, str(REL / 'replay' / 'interventions_editors' / 'native'))
import replay_native_level1 as RP

ALPHAS = ['0', '0.25', '0.5', '0.75', '1']
EDITS = [('friction_mu', 'Friction coefficient (mu)', '#c8642b'), ('end_position_y', 'Terminal y-position (control)', '#7b52ab')]


def build():
    rows = []
    for var, _, _ in EDITS:
        curves = [RP.seed_metrics('friction', s, var, 'future_displacement')[1] for s in RP.SEEDS]
        for a in ALPHAS:
            for panel, key in (('top_deletion_future_r2', f'erase_{a}'), ('bottom_exchange_donor_mae_reduction_m', f'swap_{a}_mae_reduction')):
                v = [c[key] for c in curves]
                rows.append(dict(panel=panel, scene='friction (original)', edited_variable=var, alpha=float(a),
                                 mean_over_seeds=float(np.mean(v)), sd_over_seeds=float(np.std(v)),
                                 seed_91801=v[0], seed_91802=v[1], seed_91803=v[2]))
    with open(HERE / 'figure6c_data.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


def plot(rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, 1, figsize=(2.6, 3.4), sharex=True)
    for ax, panel, ylab, title in ((axs[0], 'top_deletion_future_r2', 'Future $R^2$', 'Deletion'),
                                   (axs[1], 'bottom_exchange_donor_mae_reduction_m', 'Donor MAE\nreduction (m)', 'Exchange')):
        for var, lab, col in EDITS:
            r = [x for x in rows if x['panel'] == panel and x['edited_variable'] == var]
            ax.plot([x['alpha'] for x in r], [x['mean_over_seeds'] for x in r], '-o', color=col, ms=3, lw=1.6, label=lab)
        ax.set_ylabel(ylab, fontsize=8)
        ax.text(0.02, 0.95, title, transform=ax.transAxes, fontsize=7, va='top')
        ax.tick_params(labelsize=7)
        ax.grid(alpha=.3)
    axs[0].set_ylim(0.75, 1.0)
    axs[1].set_xlabel(r'Edit strength $\alpha$', fontsize=8)
    axs[0].set_title('(c) Native V-JEPA 2.1-L', fontsize=8)
    axs[1].legend(fontsize=5, loc='center left')
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(HERE / f'figure6c_reconstructed.{ext}', dpi=200)


if __name__ == '__main__':
    rows = build()
    if '--data-only' not in sys.argv:
        plot(rows)
    print('wrote', HERE / 'figure6c_data.csv')
