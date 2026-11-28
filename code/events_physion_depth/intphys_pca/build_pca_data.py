#!/usr/bin/env python3
"""Build the permanent IntPhys2 PCA / t-SNE data package  from the pooled features written by pool_intphys.py.

Recipe = viz_intphys2_earlier.py (the previous PCA / t-SNE figures), unchanged:
  clip representation  mean (time mean) / delta (time mean of |f_t - f_{t-1}|) of the figure slice (layer, sigma)
  norm   raw  or  qc (quadruplet-centred: subtract the mean of the 4 clips of the same IntPhys2 quadruplet)
  per channel z-score over the 1012 clips (channels with sd <= 1e-12 dropped), PCA(50, random_state 0) on all 1012 clips,
  t-SNE(2, perplexity 30, init 'pca', random_state 0, max_iter 1000) on the 50 PCA scores.
Writes into OUTPUT_ROOT/intphys2_pca_features/:
  labels.csv                                  per clip labels (shared by all models, row order = all arrays)
  <row>/pca_tsne.npz                          pca_<rep>_<norm> (1012,50), pca_var_ratio_<rep>_<norm> (50,), tsne_<rep>_<norm> (1012,2)
  <row>/coords_<rep>_<norm>.csv                  clip_id + labels + PC1..PC50 + tSNE1, tSNE2
  <row>/pca_explained_variance.csv                       variance ratio of PC1..PC50 for the 4 variants
  separation_check.csv                        best-axis AUROC of PC1/PC2 per law (no null) vs the previous figures' numbers
  layers.csv                                  model, figure layer / sigma, all stored layers
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

import os
OUTPUT_ROOT = Path(os.environ.get("OUTPUT_ROOT", "./outputs"))
REL = Path(__file__).resolve().parents[3]
OUT = OUTPUT_ROOT / "intphys2_pca_features"
MANIFEST = REL / "manifests/events_physion_depth/intphys/intphys_manifest_v1.csv"
OLD_SEP = Path(os.environ.get("INTPHYS_EARLIER_SEPARATION_CSV", str(OUTPUT_ROOT / "earlier_figures/separation.csv")))
ROWS = ["dinov3_vitl16_frame", "vjepa21_vitl", "qwen3vl_8b_vis", "vggt_1b_frame", "ltx25_22b", "cosmos25_2b"]
LAWS = ["permanence", "immutability", "continuity", "solidity"]


def zscore(x):
    sd = x.std(0)
    keep = sd > 1e-12
    return (x[:, keep] - x[:, keep].mean(0)) / sd[keep]


def auroc(y, s):
    from sklearn.metrics import roc_auc_score
    a = roc_auc_score(y, s)
    return max(a, 1 - a)


def main():
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    rows = [r for r in csv.DictReader(open(MANIFEST, newline="")) if r["dataset"] == "intphys2" and r["subset"] == "Main"]
    clips = np.array([r["clip_id"] for r in rows])
    y = np.array([int(r["label"]) for r in rows])
    law = np.array([r["law"] for r in rows])
    quad = np.array([r["quad_id"] for r in rows])
    lab_cols = ["clip_id", "label", "possible_impossible", "law", "scene_id", "quad_id", "variant", "difficulty", "camera",
                "occluder", "env", "game_name", "n_frames_src", "fps_src"]
    lab_rows = [{**{k: r.get(k, "") for k in lab_cols}, "possible_impossible": "impossible" if r["label"] == "1" else "possible"}
                for r in rows]
    with open(OUT / "labels.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=lab_cols)
        w.writeheader()
        w.writerows(lab_rows)
    old = {(r["model"], r["rep"], r["norm"], r["method"], r["law"]): r for r in csv.DictReader(open(OLD_SEP))}
    sep, layers = [], []
    for row in ROWS:
        d = OUT / row
        info = json.loads((d / "pool_info.json").read_text())
        fl = np.load(d / "figure_layer_pooled.npz")
        assert np.array_equal(fl["clip_id"], clips)
        layers.append(dict(model=row, figure_layer=str(fl["layer_name"]), figure_sigma=str(fl["sigma_name"]),
                           figure_dim=int(fl["mean"].shape[1]), stored_layers=" ".join(info["layers"]),
                           stored_sigmas=" ".join(info["sigmas"]), time_steps=info["time_steps"]))
        out, var_rows = {}, []
        for rep in ("mean", "delta"):
            for norm in ("raw", "qc"):
                z = fl[rep].astype(np.float64).copy()
                if norm == "qc":
                    for q in np.unique(quad):
                        i = quad == q
                        z[i] -= z[i].mean(0)
                z = zscore(z)
                p = PCA(n_components=min(50, z.shape[1]), random_state=0).fit(z)
                pc = p.transform(z)
                ts = TSNE(n_components=2, perplexity=30, init="pca", random_state=0, max_iter=1000).fit_transform(pc)
                key = f"{rep}_{norm}"
                out[f"pca_{key}"] = pc.astype(np.float32)
                out[f"pca_var_ratio_{key}"] = p.explained_variance_ratio_.astype(np.float64)
                out[f"tsne_{key}"] = ts.astype(np.float32)
                with open(d / f"coords_{key}.csv", "w", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(["clip_id", "label", "possible_impossible", "law", "scene_id", "quad_id"]
                               + [f"PC{i + 1}" for i in range(pc.shape[1])] + ["tSNE1", "tSNE2"])
                    for i, lr in enumerate(lab_rows):
                        w.writerow([lr["clip_id"], lr["label"], lr["possible_impossible"], lr["law"], lr["scene_id"],
                                    lr["quad_id"]] + [f"{v:.6g}" for v in pc[i]] + [f"{v:.6g}" for v in ts[i]])
                var_rows.append([key] + [f"{v:.6g}" for v in p.explained_variance_ratio_])
                for method, e in (("pca", pc[:, :2]), ("tsne", ts)):
                    for lw in LAWS + ["all"]:
                        i = np.ones(len(y), bool) if lw == "all" else law == lw
                        a = max(auroc(y[i], e[i, 0]), auroc(y[i], e[i, 1]))
                        o = old.get((row, rep, norm, method, lw))
                        sep.append(dict(model=row, rep=rep, norm=norm, method=method, law=lw, n=int(i.sum()),
                                        best_axis_auroc=round(a, 4),
                                        previous_best_axis_auroc=o["best_axis_auroc"] if o else "",
                                        pca_var_pc12=round(float(p.explained_variance_ratio_[:2].sum()), 4) if method == "pca" else "",
                                        previous_pca_var_pc12=(o["pca_var_pc12"] if o and method == "pca" else "")))
                print(row, key, "var12", round(float(p.explained_variance_ratio_[:2].sum()), 4), flush=True)
        np.savez(d / "pca_tsne.npz", clip_id=clips, **out)
        with open(d / "pca_explained_variance.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["variant"] + [f"PC{i + 1}" for i in range(50)])
            w.writerows(var_rows)
    with open(OUT / "separation_check.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sep[0]))
        w.writeheader()
        w.writerows(sep)
    with open(OUT / "layers.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(layers[0]))
        w.writeheader()
        w.writerows(layers)
    dv = [abs(float(s["pca_var_pc12"]) - float(s["previous_pca_var_pc12"])) for s in sep
          if s["method"] == "pca" and s["previous_pca_var_pc12"] not in ("", None)]
    da = [abs(s["best_axis_auroc"] - float(s["previous_best_axis_auroc"])) for s in sep
          if s["method"] == "pca" and s["previous_best_axis_auroc"] not in ("", None)]
    msg = dict(n_pca_panels_compared=len(da), max_abs_diff_pca_var_pc12=max(dv) if dv else None,
               max_abs_diff_pca_best_axis_auroc=max(da) if da else None)
    (OUT / "separation_check_summary.json").write_text(json.dumps(msg, indent=1))
    (OUT / "BUILD_OK").write_text(json.dumps(msg))
    print("BUILD_OK", msg)


if __name__ == "__main__":
    main()
