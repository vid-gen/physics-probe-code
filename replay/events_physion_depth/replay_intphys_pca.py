"""Level-1/2 replay for Figures 7-10 and the PCA numbers in the appendix text.

Level 2: refits the PCA (z-score per channel over the 1,012 clips after quadruplet centring, PCA with 50 components,
random_state 0) on the released figure-layer pooled features and compares PC1/PC2 explained variance and coordinates
(up to sign) with the released PCA coordinates.
Level 1: from the released coordinates recomputes the explained-variance labels printed in each panel and the
best single-axis AUROC per model and law quoted in the text (<= 0.672 for Cosmos/property consistency; < 0.57 for
DINOv3, Qwen3-VL and VGGT)."""
import csv
import sys
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

R = Path(__file__).resolve().parents[2]
D = R / "predictions/events_physion_depth/intphys2_pca_features"
MODELS = ["dinov3_vitl16_frame", "vjepa21_vitl", "qwen3vl_8b_vis", "vggt_1b_frame", "ltx25_22b", "cosmos25_2b"]
PAPER_LABELS = {"dinov3_vitl16_frame": (11.4, 7.2), "vjepa21_vitl": (10.1, 8.4), "qwen3vl_8b_vis": (14.9, 8.8),
                "vggt_1b_frame": (14.1, 9.9), "ltx25_22b": (7.4, 5.1), "cosmos25_2b": (10.0, 6.3)}
LAWS = ["permanence", "immutability", "continuity", "solidity"]


def refit(x, quad):
    x = x.astype(np.float64).copy()
    for q in np.unique(quad):
        i = quad == q
        x[i] -= x[i].mean(0)
    sd = x.std(0)
    keep = sd > 0
    z = (x[:, keep] - x[:, keep].mean(0)) / sd[keep]
    p = PCA(n_components=50, random_state=0)
    return p.fit_transform(z), p.explained_variance_ratio_


def main():
    labels = list(csv.DictReader(open(D / "labels.csv")))
    y = np.array([int(r["label"]) for r in labels])
    law = np.array([r["law"] for r in labels])
    quad = np.array([r["quad_id"] for r in labels])
    out, best = [], {}
    for m in MODELS:
        d = np.load(D / m / "pca_tsne.npz")
        xy, var = d["pca_mean_qc"][:, :2].astype(np.float64), d["pca_var_ratio_mean_qc"]
        f = np.load(D / m / "figure_layer_pooled.npz")
        pc, var2 = refit(f["mean"], quad)
        coord_err = max(min(np.abs(pc[:, k] - xy[:, k]).max(), np.abs(pc[:, k] + xy[:, k]).max()) for k in range(2))
        var_err = float(np.abs(var2[:2] - var[:2]).max())
        for k, paper in enumerate(PAPER_LABELS[m]):
            value = round(100 * float(var[k]), 1)
            out.append(dict(item="Figures 7-10", cell=f"{m} PC{k + 1} explained variance (%)", n_samples=1012, metric_paper=paper,
                            metric_replay=value, refit_abs_err=round(var_err, 9), coord_refit_max_abs_err=round(float(coord_err), 6),
                            status="exact" if value == paper else "mismatch"))
        for lw in LAWS:
            i = law == lw
            a = max(max(roc_auc_score(y[i], xy[i, k]), 1 - roc_auc_score(y[i], xy[i, k])) for k in range(2))
            best[(m, lw)] = a
    span = [round(sum(r["metric_replay"] for r in out if r["cell"].startswith(m)), 1) for m in MODELS]
    out.append(dict(item="Appendix text", cell="two PCs retain 12.5-24.0% (sum of displayed labels)", n_samples=1012,
                    metric_paper="12.5-24.0", metric_replay=f"{min(span)}-{max(span)}", refit_abs_err="", coord_refit_max_abs_err="",
                    status="exact" if (min(span), max(span)) == (12.5, 24.0) else "mismatch"))
    top = max(best, key=best.get)
    out.append(dict(item="Appendix text", cell=f"best single-PC AUROC at most (argmax {top})", n_samples="", metric_paper=0.672,
                    metric_replay=round(best[top], 4), refit_abs_err="", coord_refit_max_abs_err="",
                    status="exact" if f"{best[top]:.3f}" == "0.672" and top == ("cosmos25_2b", "immutability") else "mismatch"))
    low = max(v for (m, _), v in best.items() if m in ("dinov3_vitl16_frame", "qwen3vl_8b_vis", "vggt_1b_frame"))
    out.append(dict(item="Appendix text", cell="best single-PC AUROC below 0.57 for DINOv3/Qwen3-VL/VGGT (max)", n_samples="",
                    metric_paper="<0.57", metric_replay=round(low, 4), refit_abs_err="", coord_refit_max_abs_err="",
                    status="exact" if low < 0.57 else "mismatch"))
    with open(Path(__file__).with_name("replay_intphys_pca_cells.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    for r in out:
        print(r)


if __name__ == "__main__":
    sys.exit(main())
