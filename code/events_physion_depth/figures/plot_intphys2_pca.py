"""Reconstructed plotting script for Figures 7-10 (IntPhys2 PCA visualizations).

The original plotting script of the paper figures was not preserved. This script redraws the figures from the
released plotting data (figureNN_intphys2_pca_<law>_data.csv): PC1/PC2 of time-averaged, quadruplet-centred
features at the layer most often selected by the LSE readout, PCA fitted on all 1,012 IntPhys2 Main clips.
Purple circles = possible clips, red triangles = impossible clips; x/y labels give the explained variance.
Styling (colours, marker size, tick placement) is approximate.

Usage: python plot_intphys2_pca.py [--out-dir DIR]
"""
import argparse
import csv
from collections import OrderedDict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
FIGS = [("07", "permanence"), ("08", "immutability"), ("09", "continuity"), ("10", "solidity")]


def draw(csv_path, out_path):
    rows = list(csv.DictReader(open(csv_path, newline="")))
    models = OrderedDict()
    for r in rows:
        models.setdefault(r["model"], []).append(r)
    fig, axes = plt.subplots(3, 2, figsize=(3.3, 3.65))
    for ax, (model, rs) in zip(axes.ravel(), models.items()):
        for lab, color, marker in (("0", "#7b68d9", "o"), ("1", "#f0645a", "^")):
            xs = [float(r["pc1"]) for r in rs if r["label"] == lab]
            ys = [float(r["pc2"]) for r in rs if r["label"] == lab]
            ax.scatter(xs, ys, s=5, c=color, marker=marker, linewidths=0, alpha=0.9)
        title = rs[0]["model_label"].replace(" (post-trained)", "\n(post-trained)")
        ax.set_title(title, fontsize=6, pad=2)
        ax.set_xlabel(f"x:{100 * float(rs[0]['pc1_explained_variance']):.1f}%  y:{100 * float(rs[0]['pc2_explained_variance']):.1f}%",
                      fontsize=5.5, labelpad=1)
        ax.tick_params(labelsize=5, length=1.5, pad=1)
        ax.grid(True, color="#e5e5e5", linewidth=0.4)
        ax.set_axisbelow(True)
    fig.tight_layout(pad=0.3, h_pad=0.4, w_pad=0.6)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, default=HERE / "reconstructed")
    a = p.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for num, law in FIGS:
        out = a.out_dir / f"figure{num}_intphys2_pca_{law}_reconstructed.png"
        draw(HERE / f"figure{num}_intphys2_pca_{law}_data.csv", out)
        print("wrote", out)


if __name__ == "__main__":
    main()
