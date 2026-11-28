"""Reconstructed plotting script for Figures 2, 3, 4 and 11.

The original plotting scripts of the final paper figures were not recovered. This script
redraws the figures from the released figure data (figure*_data.csv in this folder), which
were recomputed from the released prediction / result files and checked point by point
against the vector PDFs of the paper. Styling only approximates the paper.

Usage:  python plot_figures.py [--out <dir>]
"""
import argparse, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(); ap.add_argument('--out', default=os.path.join(HERE, 'reconstructed'))
OUT = ap.parse_args().out; os.makedirs(OUT, exist_ok=True)
COL = {'DINOv3 ViT-L/16': '#4e79a7', 'V-JEPA 2.1 ViT-L': '#d87952', 'Qwen3-VL-8B (visual)': '#3a9689', 'LTX-2.5': '#b58b2a',
       'VGGT-1B': '#8b6eaf', 'Cosmos-Predict2.5-2B': '#be6a93', 'Cosmos-Predict2.5-2B (post-trained)': '#be6a93'}
MK = {'DINOv3 ViT-L/16': 'o', 'V-JEPA 2.1 ViT-L': 's', 'Qwen3-VL-8B (visual)': '^', 'LTX-2.5': 'D', 'VGGT-1B': 'P',
      'Cosmos-Predict2.5-2B': 'X', 'Cosmos-Predict2.5-2B (post-trained)': 'X'}
SHORT = {'DINOv3 ViT-L/16': 'DINOv3-L', 'V-JEPA 2.1 ViT-L': 'V-JEPA 2.1-L', 'Qwen3-VL-8B (visual)': 'Qwen3-VL-8B', 'LTX-2.5': 'LTX-2.5',
         'VGGT-1B': 'VGGT-1B', 'Cosmos-Predict2.5-2B (post-trained)': 'Cosmos-2.5-2B', 'Cosmos-Predict2.5-2B': 'Cosmos-Predict2.5-2B'}
plt.rcParams.update({'font.family': 'serif', 'font.size': 9})

d = pd.read_csv(os.path.join(HERE, 'figure2_data.csv'))
TITLE = {'mass': '(a) Mass', 'material': '(b) Material', 'speed_mean': '(c) Mean speed', 'friction': '(d) Friction'}
XL = {'mass': 'Ridge · MAE ↓', 'material': 'LDA · Balanced accuracy ↑', 'speed_mean': 'Ridge · $R^2$ ↑', 'friction': 'Ridge · $R^2$ ↑'}
YL = {'mass': 'MLP · MAE ↓', 'material': 'MLP · Balanced accuracy ↑', 'speed_mean': 'MLP · $R^2$ ↑', 'friction': 'MLP · $R^2$ ↑'}
fig, axs = plt.subplots(1, 4, figsize=(13, 3.4))
for ax, (p, g) in zip(axs, d.groupby('panel', sort=False)):
    x, y = g.linear_score.values, g.mlp_score.values
    r, rho = pearsonr(x, y)[0], spearmanr(x, y)[0]
    k, b = np.polyfit(x, y, 1); xx = np.linspace(x.min(), x.max(), 10)
    ax.plot(xx, k * xx + b, '--', color='0.7', lw=1)
    for _, row in g.iterrows():
        ax.scatter(row.linear_score, row.mlp_score, c=COL[row.model], marker=MK[row.model], s=40, zorder=3, label=SHORT[row.model])
        ax.annotate('%g→%g' % (row.linear_rank, row.mlp_rank), (row.linear_score, row.mlp_score), fontsize=7, color='0.3', xytext=(4, 4), textcoords='offset points')
    ax.set_title('%s\n$r={%.3f}$, $\\rho={%.2f}$' % (TITLE[p], r, rho)); ax.set_xlabel(XL[p]); ax.set_ylabel(YL[p]); ax.grid(alpha=0.3)
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc='lower center', ncol=6, frameon=False)
fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(os.path.join(OUT, 'figure2_reconstructed.png'), dpi=150); plt.close(fig)

d = pd.read_csv(os.path.join(HERE, 'figure3_data.csv'))
fig = plt.figure(figsize=(13, 3.6)); gs = fig.add_gridspec(4, 4)
axm = fig.add_subplot(gs[:, 0]); axt = fig.add_subplot(gs[:, 1]); axs1 = fig.add_subplot(gs[:3, 2]); axs2 = fig.add_subplot(gs[3, 2]); axf = fig.add_subplot(gs[:, 3])
for m, g in d.groupby('model', sort=False):
    for p, ax in [('mass', axm), ('material', axt), ('speed', axs1), ('speed', axs2), ('friction', axf)]:
        q = g[g.panel == p]; ax.plot(q.rel_depth_pct, q.value, color=COL[m], lw=1.5, label=m if ax is axm else None)
axm.set_title('(a) Mass'); axm.set_ylabel('log$_2$-mass MAE ↓'); axt.set_title('(b) Material'); axt.set_ylabel('Balanced accuracy ↑')
axs1.set_title('(c) Mean speed'); axs1.set_ylim(0.985, 1.0005); axs1.set_ylabel('$R^2$ ↑'); axs2.set_ylim(0.8, 1.01); axs1.set_xticklabels([])
axf.set_title('(d) Friction'); axf.set_ylim(0.7, 1.01); axf.set_ylabel('$R^2$ ↑')
for ax in (axm, axt, axs2, axf): ax.set_xlabel('Relative depth (%)')
for ax in (axm, axt, axs1, axs2, axf): ax.set_xlim(0, 100); ax.grid(alpha=0.3)
fig.legend(*axm.get_legend_handles_labels(), loc='lower center', ncol=6, frameon=False)
fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(os.path.join(OUT, 'figure3_reconstructed.png'), dpi=150); plt.close(fig)

d = pd.read_csv(os.path.join(HERE, 'figure11_data.csv'))
FC = {'DINOv3': ('#4e79a7', 'o', '-'), 'V-JEPA 2.1': ('#d87952', 's', '--')}
TT = {'mass': ('(a) Mass', 'log$_2$-mass MAE ↓'), 'material': ('(b) Material', 'Balanced accuracy ↑'), 'speed_mean': ('(c) Mean speed', '$R^2$ ↑'), 'friction': ('(d) Friction', '$R^2$ ↑')}
def panel(ax, task, ro):
    for fam, g in d[(d.task == task) & (d.readout == ro)].groupby('family', sort=False):
        c, mk, ls = FC[fam]; x = np.arange(len(g))
        ax.plot(x, g.value, ls, marker=mk, color=c, label=fam, ms=4)
        for xi, (_, r) in zip(x, g.iterrows()): ax.annotate(r['size'], (xi, r.value), fontsize=7, color=c, xytext=(0, 6), textcoords='offset points', ha='center')
    ax.set_xticks([]); ax.grid(alpha=0.3, axis='y')
fig, axs = plt.subplots(1, 4, figsize=(13, 2.6))
for ax, t in zip(axs, ['mass', 'material', 'speed_mean', 'friction']):
    panel(ax, t, 'linear'); ax.set_title(TT[t][0]); ax.set_ylabel(TT[t][1])
fig.legend(*axs[0].get_legend_handles_labels(), loc='lower center', ncol=2, frameon=False)
fig.tight_layout(rect=(0, 0.1, 1, 1)); fig.savefig(os.path.join(OUT, 'figure4_reconstructed.png'), dpi=150); plt.close(fig)
fig, axs = plt.subplots(2, 4, figsize=(11, 6))
for i, t in enumerate(['mass', 'material', 'speed_mean', 'friction']):
    a1, a2 = axs[i // 2, 2 * (i % 2)], axs[i // 2, 2 * (i % 2) + 1]
    panel(a1, t, 'linear'); panel(a2, t, 'mlp'); a1.set_ylabel(TT[t][1]); a1.set_title('Linear', fontsize=9); a2.set_title('MLP', fontsize=9)
    lo = min(a1.get_ylim()[0], a2.get_ylim()[0]); hi = max(a1.get_ylim()[1], a2.get_ylim()[1]); a1.set_ylim(lo, hi); a2.set_ylim(lo, hi); a2.set_yticklabels([])
    fig.text(0.29 + 0.5 * (i % 2), 0.97 - 0.47 * (i // 2), TT[t][0], ha='center', fontsize=11)
fig.legend(*axs[0, 0].get_legend_handles_labels(), loc='lower center', ncol=2, frameon=False)
fig.tight_layout(rect=(0, 0.05, 1, 0.95), h_pad=3.0); fig.savefig(os.path.join(OUT, "figure11_reconstructed.png"), dpi=150); plt.close(fig)
print('written to', OUT)
