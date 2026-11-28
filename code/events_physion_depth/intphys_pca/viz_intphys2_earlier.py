#!/usr/bin/env python3
"""Earlier (pre-paper) figure script: PCA / t-SNE of possible vs impossible IntPhys2 Main (1012 clips) features, faceted by law.

Per model the feature slice is the one the v3 main readout (R2-LSE) selected most often across the 15 outer folds
(layer, sigma); pool = global (spatial mean; = mean of the 16 grid cells). Clip representations:
  mean   : time mean of the per-time-step global feature
  delta  : time mean of |f_t - f_{t-1}| (per channel) -- temporal-change signature (violations are events in time)
Each representation is shown raw ("raw") and quadruplet-centred ("qc": subtract the mean of the 4 clips of the
same IntPhys2 quadruplet, i.e. same scene, 2 possible + 2 impossible) which removes scene identity, the dominant
source of variance. Standardisation (per channel z-score over the 1012 clips) before PCA / t-SNE.
PCA: per law panel uses the PCA fitted on all 1012 clips (shared axes); t-SNE: perplexity 30, PCA-50 init space,
seed 0, fitted on all 1012 clips; panels show the clips of each law.
Separation numbers per panel (csv): AUROC of the best of PC1/PC2 (max(a, 1-a)), its null distribution (100 label
permutations within quadruplets; panel text shows the null 95th percentile), and 10-NN label agreement in the
2-D embedding (chance 0.5). Purely descriptive; not a readout.
Outputs OUTPUT_ROOT/earlier_figures/{fig_<method>_<rep>_<norm>.pdf,png}, separation.csv, layers_used.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

T = Path(os.environ.get("OUTPUT_ROOT", "./outputs"))
FEAT = T / "features/intphys2"
VROOT_C = T / "intphys_vroot/diffusion_encoder/results/intphys_v3"
VROOT_REL = VROOT_C
OUT = T / "earlier_figures"
MANIFEST = Path(__file__).resolve().parents[3] / "manifests/events_physion_depth/intphys/intphys_manifest_v1.csv"
MODELS = [("dinov3_vitl16_frame", "DINOv3 ViT-L/16"), ("vjepa21_vitl", "V-JEPA 2.1 ViT-L"),
          ("qwen3vl_8b_vis", "Qwen3-VL-8B vision"), ("vggt_1b_frame", "VGGT-1B"),
          ("ltx25_22b", "LTX-2.5"), ("cosmos25_2b", "Cosmos-Predict2.5-2B post")]
LAWS = [("permanence", "Object permanence"), ("immutability", "Immutability"),
        ("continuity", "Spatio-temporal continuity"), ("solidity", "Solidity")]
C_POS, C_IMP = "#2a78d6", "#eb6834"


def selected_slice(row, head="R2-LSE"):
    for base in (VROOT_C, VROOT_REL):
        p = base / row / "selected.json"
        if p.exists():
            recs = json.load(open(p))["records"]
            recs = [r for r in recs if r["dataset"] == "intphys2" and r["control"] == "main"
                    and r["head"] == head and r.get("fixed_sigma") is None]
            if recs:
                c = Counter((r["layer"], r["sigma"], r.get("layer_name"), r.get("sigma_name")) for r in recs)
                (layer, sigma, lname, sname), n = c.most_common(1)[0]
                return dict(layer=layer, sigma=sigma, layer_name=lname, sigma_name=sname, n_folds=n,
                            of=len(recs), source=str(p))
    return None


def load(row, clips, layer, sigma):
    d = FEAT / row / "main"
    xs_mean, xs_delta = [], []
    for c in clips:
        with np.load(d / f"{c}.npz", allow_pickle=False) as z:
            g = z["feat_global"][layer, sigma].astype(np.float64)
        xs_mean.append(g.mean(0))
        xs_delta.append(np.abs(np.diff(g, axis=0)).mean(0))
    return np.stack(xs_mean), np.stack(xs_delta)


def zscore(x):
    sd = x.std(0)
    keep = sd > 1e-12
    return (x[:, keep] - x[:, keep].mean(0)) / sd[keep]


def auroc(y, s):
    from sklearn.metrics import roc_auc_score
    a = roc_auc_score(y, s)
    return max(a, 1 - a)


def knn_agree(e, y, k=10):
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=k + 1).fit(e)
    idx = nn.kneighbors(e, return_distance=False)[:, 1:]
    return float((y[idx] == y[:, None]).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=[m for m, _ in MODELS])
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    plt.rcParams.update({"font.size": 7, "axes.edgecolor": "#52514e", "axes.linewidth": 0.6,
                         "xtick.color": "#52514e", "ytick.color": "#52514e", "pdf.fonttype": 42})
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [r for r in csv.DictReader(open(MANIFEST, newline="")) if r["dataset"] == "intphys2" and r["subset"] == "Main"]
    clips = [r["clip_id"] for r in rows]
    y = np.array([int(r["label"]) for r in rows])
    law = np.array([r["law"] for r in rows])
    quad = np.array([r["quad_id"] for r in rows])
    models = [(m, n) for m, n in MODELS if m in a.models]
    emb = {}
    used, sep = [], []
    for m, name in models:
        sl = selected_slice(m)
        if sl is None or not (FEAT / m / "main").exists():
            print("skip (no selection or features)", m)
            continue
        used.append(dict(model=m, **sl))
        xm, xd = load(m, clips, sl["layer"], sl["sigma"])
        for rep, x in (("mean", xm), ("delta", xd)):
            for norm in ("raw", "qc"):
                z = x.copy()
                if norm == "qc":
                    for q in np.unique(quad):
                        i = quad == q
                        z[i] -= z[i].mean(0)
                z = zscore(z)
                p = PCA(n_components=min(50, z.shape[1]), random_state=0).fit(z)
                pc = p.transform(z)
                emb[(m, rep, norm, "pca")] = pc[:, :2]
                ts = TSNE(n_components=2, perplexity=30, init="pca", random_state=0, max_iter=1000).fit_transform(pc)
                emb[(m, rep, norm, "tsne")] = ts
                for method in ("pca", "tsne"):
                    e = emb[(m, rep, norm, method)]
                    for lw, _ in LAWS + [("all", "")]:
                        i = np.ones(len(y), bool) if lw == "all" else law == lw
                        null = []
                        prng = np.random.default_rng(1)
                        for _ in range(100):
                            yp = y.copy()
                            for q in np.unique(quad):
                                j = np.flatnonzero(quad == q)
                                yp[j] = prng.permutation(yp[j])
                            null.append(max(auroc(yp[i], e[i, 0]), auroc(yp[i], e[i, 1])))
                        sep.append(dict(model=m, rep=rep, norm=norm, method=method, law=lw, n=int(i.sum()),
                                        best_axis_auroc=round(max(auroc(y[i], e[i, 0]), auroc(y[i], e[i, 1])), 4),
                                        knn10_agreement=round(knn_agree(e[i], y[i]), 4),
                                        null_best_axis_auroc_mean=round(float(np.mean(null)), 4),
                                        null_best_axis_auroc_p95=round(float(np.quantile(null, 0.95)), 4),
                                        pca_var_pc12=round(float(p.explained_variance_ratio_[:2].sum()), 4)
                                        if method == "pca" else None))
        print("done", m, sl, flush=True)
    with open(OUT / "layers_used.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(used[0]))
        w.writeheader()
        w.writerows(used)
    with open(OUT / "separation.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sep[0]))
        w.writeheader()
        w.writerows(sep)
    names = dict(MODELS)
    done = [m for m, _ in models if (m, "mean", "raw", "pca") in emb]
    sepd = {(s["model"], s["rep"], s["norm"], s["method"], s["law"]): s for s in sep}
    for method in ("pca", "tsne"):
        for rep in ("mean", "delta"):
            for norm in ("raw", "qc"):
                fig, axes = plt.subplots(len(done), 4, figsize=(7.0, 1.55 * len(done) + 0.5), squeeze=False)
                for r_, m in enumerate(done):
                    e = emb[(m, rep, norm, method)]
                    for c_, (lw, lname) in enumerate(LAWS):
                        ax = axes[r_, c_]
                        i = law == lw
                        for lab, col, mk, txt in ((0, C_POS, "o", "possible"), (1, C_IMP, "^", "impossible")):
                            j = i & (y == lab)
                            ax.scatter(e[j, 0], e[j, 1], s=7, c=col, marker=mk, linewidths=0.25,
                                       edgecolors="#fcfcfb", alpha=0.85, label=txt, rasterized=True)
                        s = sepd[(m, rep, norm, method, lw)]
                        ax.set_xlabel(f"AUC {s['best_axis_auroc']:.2f} (null95 {s['null_best_axis_auroc_p95']:.2f})  kNN {s['knn10_agreement']:.2f}",
                                      fontsize=5.5, color="#52514e", labelpad=2)
                        ax.set_xticks([]); ax.set_yticks([])
                        if r_ == 0:
                            ax.set_title(lname, fontsize=7, color="#0b0b0b")
                        if c_ == 0:
                            ax.set_ylabel(names[m], fontsize=6.5, color="#0b0b0b")
                h, l = axes[0, 0].get_legend_handles_labels()
                fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=7, markerscale=1.6)
                ttl = {"pca": "PCA (PC1 vs PC2)", "tsne": "t-SNE"}[method]
                rt = {"mean": "time-mean feature", "delta": "mean |frame-to-frame change|"}[rep]
                nt = {"raw": "", "qc": ", quadruplet-centred"}[norm]
                fig.suptitle(f"IntPhys2 Main: {ttl} of {rt}{nt}", fontsize=8, color="#0b0b0b")
                fig.tight_layout(rect=(0, 0.04, 1, 0.97))
                for ext in ("pdf", "png"):
                    fig.savefig(OUT / f"fig_{method}_{rep}_{norm}.{ext}", dpi=220)
                plt.close(fig)
    print("figures written to", OUT)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    main()
