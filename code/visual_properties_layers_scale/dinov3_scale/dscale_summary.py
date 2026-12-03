"""DINOv3 size series on ABO mass: scale table, per-layer table, figures.
-> T4/results/dinov3_scale_abo_mass/{scale_table.csv, per_layer_table.csv, fig_scale_performance.{png,pdf}, fig_per_layer.{png,pdf}, tables_raw.txt}
DINOv3-L numbers are the layerwise round's (paper_runs_20261106_layerwise/results/abo_mass/dinov3_vitl16), reproduced here
as an anchor (ridge all 24 layers + MLP in-domain at L21)."""
import os
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("DATA_ROOT", ""))
T4 = Path(os.environ.get("OUTPUT_ROOT", "")) / "temporal_and_shape_controls"
RN = T4 / "R/res/abo_mass"
LW = Path(os.environ.get("OUTPUT_ROOT", "")) / "paper_runs_20261106_layerwise/results/abo_mass"
OUT = T4 / "results/dinov3_scale_abo_mass"
MODELS = [("dinov3_vits16", "ViT-S/16", 21.6, 12), ("dinov3_vitb16", "ViT-B/16", 85.7, 12),
          ("dinov3_vitl16", "ViT-L/16", 303.1, 24), ("dinov3_vith16plus", "ViT-H+/16", 840.6, 32),
          ("dinov3_vit7b16", "ViT-7B/16", 6716.0, 40)]


def src(m):
    return LW / m if m == "dinov3_vitl16" else RN / m


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    scale, per_layer = [], []
    for m, name, pm, nl in MODELS:
        d = src(m)
        best = json.loads((d / "mlp_best_layer.json").read_text())
        k = best["best_key"]
        full = json.loads((d / f"mlp_full/{k}/metrics.json").read_text())
        cand = pd.read_csv(d / f"ridge/mass136/{m}/candidates.csv").set_index("key")
        rsel = json.loads((d / f"ridge/mass136/{m}/selected.json").read_text())["selected_key"]
        const = json.loads((d / f"mlp/{k}/metrics.json").read_text())["in_domain_test"]["const_mae_log2"]
        scale.append(dict(model=name, registry=m, params_M=pm, n_layers=nl,
                          mlp_layer=k, mlp_depth_pct=round(100 * int(k[1:]) / nl, 1), mlp_val_mae_log2=best["val_mae_log2"],
                          mlp_random_test_mae_log2=best["in_domain_test_mae_log2"], mlp_loco_mae_log2=full["loco"]["mae_log2"],
                          mlp_loco_folds=full["loco"]["n_folds"], mlp_random_test_full_run=full["in_domain_test"]["mae_log2"],
                          ridge_layer=rsel, ridge_depth_pct=round(100 * int(rsel[1:]) / nl, 1),
                          ridge_val_mae_log2=float(cand.loc[rsel, "val_mae_log2"]),
                          ridge_random_test_mae_log2=float(cand.loc[rsel, "report_in_domain_test_mae_log2"]),
                          ridge_loco_mae_log2=float(cand.loc[rsel, "report_loco_mae_log2"]),
                          constant_baseline_random_test=const, source=str(d)))
        for kk in sorted(cand.index):
            mm = d / f"mlp/{kk}/metrics.json"
            mj = json.loads(mm.read_text()) if mm.exists() else None
            per_layer.append(dict(model=name, layer=kk, depth_pct=round(100 * int(kk[1:]) / nl, 1),
                                  mlp_val=mj["val_mae_log2_in_domain"] if mj else None,
                                  mlp_random_test=mj["in_domain_test"]["mae_log2"] if mj else None,
                                  ridge_val=float(cand.loc[kk, "val_mae_log2"]),
                                  ridge_random_test=float(cand.loc[kk, "report_in_domain_test_mae_log2"]),
                                  ridge_loco=float(cand.loc[kk, "report_loco_mae_log2"])))
    pd.DataFrame(scale).to_csv(OUT / "scale_table.csv", index=False)
    pd.DataFrame(per_layer).to_csv(OUT / "per_layer_table.csv", index=False)
    anchors = {m: json.loads((RN / m / "anchor.json").read_text()) for m, *_ in MODELS if (RN / m / "anchor.json").exists()}
    (OUT / "anchor_check.json").write_text(json.dumps(anchors, indent=1, ensure_ascii=False))
    figs(scale, per_layer)
    import shutil
    for s_ in scale:
        d, m, k = Path(s_["source"]), s_["registry"], s_["mlp_layer"]
        hd = OUT / "readout_heads" / m
        for sub in (f"heads/ridge/{m}", f"heads/mass_mlp/{k}"):
            if (d / sub).exists() and not (hd / sub).exists():
                shutil.copytree(d / sub, hd / sub)
    lines = ["model params(M) | MLP best_layer val random_test held_out_category | ridge best_layer val random_test held_out_category"]
    for s in scale:
        lines.append(f"{s['model']} {s['params_M']} | {s['mlp_layer']}({s['mlp_depth_pct']}%) {s['mlp_val_mae_log2']:.3f} "
                     f"{s['mlp_random_test_mae_log2']:.3f} {s['mlp_loco_mae_log2']:.3f} | {s['ridge_layer']}({s['ridge_depth_pct']}%) "
                     f"{s['ridge_val_mae_log2']:.3f} {s['ridge_random_test_mae_log2']:.3f} {s['ridge_loco_mae_log2']:.3f}")
    for m, a in anchors.items():
        lines.append(f"anchor {m}: ok={a['ok']} " + "; ".join(
            f"{c['what']} diff={c.get('max_abs_diff', c.get('abs_diff')):.2e}" for c in a["checks"]))
    (OUT / "tables_raw.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def figs(scale, per_layer):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#52514e", "axes.linewidth": 0.6, "xtick.color": "#52514e",
                         "ytick.color": "#52514e", "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    C1, C2 = "#2a78d6", "#eb6834"
    p = np.array([s["params_M"] for s in scale])
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True)
    for ax, split, ttl in ((axes[0], "random_test", "Random split (main)"), (axes[1], "loco", "Leave-one-category-out")):
        for kind, col, mk, lab in (("mlp", C1, "o", "MLP"), ("ridge", C2, "s", "Ridge")):
            y = np.array([s[f"{kind}_{split}_mae_log2"] for s in scale])
            ax.plot(p, y, color=col, lw=2, marker=mk, ms=6, markeredgecolor="#fcfcfb", markeredgewidth=1, label=lab)
            ax.annotate(lab, (p[-1], y[-1]), xytext=(6, 0), textcoords="offset points", va="center", color="#0b0b0b", fontsize=7)
        for s in scale:
            ax.annotate(s["model"].replace("/16", ""), (s["params_M"], s[f"mlp_{split}_mae_log2"]), xytext=(0, 8),
                        textcoords="offset points", ha="center", fontsize=6, color="#52514e")
        ax.set_xscale("log")
        ax.set_xticks([20, 100, 300, 1000, 7000])
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.minorticks_off()
        ax.set_xlabel("Parameters (M, log scale)")
        ax.set_title(ttl, fontsize=8, color="#0b0b0b")
        ax.grid(axis="y", color="#e4e3df", lw=0.5)
    axes[0].set_ylabel("ABO mass test MAE (log2 units, lower is better)")
    axes[0].legend(frameon=False, loc="upper right", fontsize=7)
    fig.suptitle("DINOv3 size series on ABO mass (layer and hyperparameters chosen on validation)", fontsize=8.5)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig_scale_performance.{ext}", dpi=220)
    plt.close(fig)
    pl = pd.DataFrame(per_layer)
    cols = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
    mks = ["o", "s", "^", "D", "v"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True)
    for ax, key, ttl in ((axes[0], "mlp_val", "MLP, validation MAE"), (axes[1], "ridge_val", "Ridge, validation MAE")):
        for (m, name, *_), c, mk in zip(MODELS, cols, mks):
            q = pl[pl["model"] == name].sort_values("depth_pct")
            ax.plot(q["depth_pct"], q[key], color=c, lw=1.6, marker=mk, ms=3.5, label=name.replace("/16", ""))
        ax.set_xlabel("Relative depth (%)")
        ax.set_title(ttl, fontsize=8, color="#0b0b0b")
        ax.grid(axis="y", color="#e4e3df", lw=0.5)
    axes[0].set_ylabel("ABO mass MAE (log2 units)")
    axes[1].legend(frameon=False, fontsize=7, loc="upper right")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig_per_layer.{ext}", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    main()
