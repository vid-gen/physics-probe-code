"""Reconstructed plotting script for Figure 5 (physical readouts under observation changes).

The original plotting script was not found; this script re-draws the figure from the released per-sample
predictions. Step 1 recomputes the plotted values (3-split mean test R^2 / six-class balanced accuracy of the MLP
readouts) and writes figure5_data.csv; step 2 draws the heat strips (upper strip: fixed-readout loss = Original
minus Fixed; lower strip: Refit score; colour scales clipped to [0, 1]; values above 1 annotated).
Layout and colours approximate the paper figure; the numbers are exact.
Usage: python plot_figure5.py [--release-root <release folder>] [--out figure5_reconstructed.png]
"""
import argparse, csv, gzip, os
from collections import defaultdict
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--release-root', default=os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..')))
ap.add_argument('--out', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figure5_reconstructed.png'))
a = ap.parse_args()
PRED = os.path.join(a.release_root, 'predictions', 'observation_controls')
HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = ('91801', '91802', '91803')
MODELS = [('dinov3_vitl16', 'DINOv3-L'), ('vjepa21_vitl', 'V-JEPA 2.1-L'), ('qwen3vl_8b_vis', 'Qwen3-VL-8B'), ('vggt_1b', 'VGGT-1B'),
          ('ltx25_22b', 'LTX-2.5'), ('cosmos25_2b', 'Cosmos-2.5-2B')]
COLS = [('Static evidence', 'First\nMass', 'static', 'mass_log10'), ('Static evidence', 'Last\nMass', 'terminal', 'mass_log10'),
        ('Static evidence', 'First\nSpeed', 'static', 'speed_mean'), ('Static evidence', 'Last\nSpeed', 'terminal', 'speed_mean'),
        ('Static evidence', 'First\nFriction', 'static', 'friction'), ('Static evidence', 'Last\nFriction', 'terminal', 'friction'),
        ('Material', 'First\nMaterial', 'static', 'material'), ('Material', 'Cylinder\nMaterial', 'cylinder', 'material'),
        ('Temporal order', 'Shuffle\nSpeed', 'shuffle', 'speed_mean'), ('Temporal order', 'Reverse\nSpeed', 'reverse', 'speed_mean'),
        ('Temporal order', 'Reverse\nSigned vx', 'reverse', 'vx'),
        ('Viewpoint & shape', 'Yaw\nMass', 'yaw35', 'mass_log10'), ('Viewpoint & shape', 'Yaw\nSpeed', 'yaw35', 'speed_mean'),
        ('Viewpoint & shape', 'New box\nMass', 'box', 'mass_log10'), ('Viewpoint & shape', 'Cylinder\nMass', 'cylinder', 'mass_log10')]

def r2(y, p):
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))

def bacc(y, p):
    return float(np.mean([np.mean(p[y == c] == c) for c in np.unique(y)]))

def scores():
    g = defaultdict(lambda: defaultdict(lambda: ([], [])))
    for fn, tcol, pcol in (('genesis_regression_predictions.csv.gz', 'truth', 'prediction'),
                           ('genesis_material_predictions.csv.gz', 'truth_class', 'predicted_class')):
        with gzip.open(os.path.join(PRED, fn), 'rt') as f:
            for r in csv.DictReader(f):
                if r['readout'] != 'mlp' or r['split'] != 'test':
                    continue
                y, p = g[(r['model'], r['target'], r['condition'], r['setting'])][r['split_seed']]
                y.append(float(r[tcol])); p.append(float(r[pcol]))
    out = {}
    for k, d in g.items():
        f = bacc if k[1] == 'material' else r2
        out[k] = float(np.mean([f(np.asarray(d[s][0]), np.asarray(d[s][1])) for s in SEEDS]))
    return out

S = scores()
rows = []
for m, mn in MODELS:
    for grp, lab, cond, t in COLS:
        o = S[(m, t, 'normal', 'original')]; fx = S[(m, t, cond, 'fixed')]; rf = S[(m, t, cond, 'refit')]
        rows.append(dict(model=m, model_label=mn, group=grp, column=lab.replace('\n', ' '), condition=cond, target=t,
                         original=o, fixed=fx, fixed_loss=o - fx, refit=rf, annotated_loss=f'{o - fx:.2f}' if o - fx > 1 else ''))
with open(os.path.join(HERE, 'figure5_data.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
cm_loss = LinearSegmentedColormap.from_list('loss', ['#e3d9ef', '#63557a'])
cm_ref = LinearSegmentedColormap.from_list('refit', ['#d4dde6', '#1f4e7a'])
nC, nM = len(COLS), len(MODELS)
gap = {0: 0, 6: 0.6, 8: 1.2, 11: 1.8}
xs = []; off = 0
for j in range(nC):
    off += gap.get(j, 0) - (gap.get(j - 1, 0) if j in gap and j > 0 else 0) if False else 0
for j in range(nC):
    extra = 0.6 * sum(1 for b in (6, 8, 11) if j >= b)
    xs.append(j * 1.08 + extra)
fig, ax = plt.subplots(figsize=(15.5, 4.3))
for i, (m, mn) in enumerate(MODELS):
    y0 = (nM - 1 - i) * 1.0
    for j, (grp, lab, cond, t) in enumerate(COLS):
        r = rows[i * nC + j]
        ax.add_patch(plt.Rectangle((xs[j], y0 + 0.36), 1.0, 0.28, color=cm_loss(np.clip(r['fixed_loss'], 0, 1))))
        ax.add_patch(plt.Rectangle((xs[j], y0 + 0.08), 1.0, 0.28, color=cm_ref(np.clip(r['refit'], 0, 1))))
        if r['annotated_loss']:
            ax.text(xs[j] + 0.5, y0 + 0.50, r['annotated_loss'], ha='center', va='center', fontsize=8, color='white')
    ax.text(-0.15, y0 + 0.36, mn, ha='right', va='center', fontsize=10)
for j, (grp, lab, cond, t) in enumerate(COLS):
    ax.text(xs[j] + 0.5, nM + 0.05, lab, ha='center', va='bottom', fontsize=8)
for grp in dict.fromkeys(c[0] for c in COLS):
    js = [j for j, c in enumerate(COLS) if c[0] == grp]
    ax.text((xs[js[0]] + xs[js[-1]] + 1) / 2, nM + 0.65, grp, ha='center', va='bottom', fontsize=11, fontweight='bold')
ax.set_xlim(-2.2, xs[-1] + 1.1); ax.set_ylim(-0.1, nM + 1.1); ax.axis('off')
sm1 = plt.cm.ScalarMappable(cmap=cm_loss, norm=plt.Normalize(0, 1)); sm2 = plt.cm.ScalarMappable(cmap=cm_ref, norm=plt.Normalize(0, 1))
c1 = fig.colorbar(sm1, ax=ax, orientation='horizontal', fraction=0.04, pad=0.02, location='bottom', anchor=(0.2, 1.0), shrink=0.3); c1.set_label('Fixed loss')
c2 = fig.colorbar(sm2, ax=ax, orientation='horizontal', fraction=0.04, pad=0.02, location='bottom', anchor=(0.8, 1.0), shrink=0.3); c2.set_label('Refit score')
fig.savefig(a.out, dpi=130, bbox_inches='tight')
print('wrote', a.out, 'and figure5_data.csv')
