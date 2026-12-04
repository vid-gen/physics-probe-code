"""Plot the readout, layer-depth and model-size comparisons from their CSV files."""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_layer_curves import LAYER_STYLE, draw_layer_curves
from plot_readout_agreement import STYLE as AGREEMENT_STYLE, draw_readout_agreement


HERE = os.path.dirname(os.path.abspath(__file__))
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out", default=os.path.join(HERE, "reconstructed"))
OUT = parser.parse_args().out
os.makedirs(OUT, exist_ok=True)

for number, draw, style, pdf_name, title in (
    (2, draw_readout_agreement, AGREEMENT_STYLE, "figure_probing_techniques_1_img",
     "Score and rank agreement between linear and MLP readouts"),
    (3, draw_layer_curves, LAYER_STYLE, "figure_model_layers_combined",
     "Layer-wise physical readouts across six model families"),
):
    data = pd.read_csv(os.path.join(HERE, f"figure{number}_data.csv"))
    with plt.rc_context(style):
        fig = draw(data)
        fig.savefig(os.path.join(OUT, pdf_name + ".pdf"), metadata={"Title": title})
        fig.savefig(os.path.join(OUT, f"figure{number}_reconstructed.png"), dpi=215)
        plt.close(fig)

plt.rcParams.update({"font.family": "serif", "font.size": 9})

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
