"""Fixed-cosine-threshold analysis of the main setting.

Settings: sparsh-dino-base, patch_mean, split seed 0, methods P0 and P1supcon, levels seq (main)
and frame. Decision rule everywhere: predict "same material" iff cosine similarity >= t.

(a) OOF curves: on the out-of-fold test pairs (5 folds concatenated, outputs/R2/sims) accuracy,
    TPR, FPR and balanced accuracy = (TPR + 1 - FPR) / 2 on a grid t in [-1, 1] (step 0.001).
    Marked thresholds (both chosen ON the OOF test pairs -> optimistic, descriptive only):
      EER threshold    = the observed score threshold minimising |FNR - FPR|;
      Youden threshold = the observed score threshold maximising TPR - FPR (identical to the
                         balanced-accuracy-optimal threshold).
    Accuracy is on the evaluated 1:5 pos:neg pair set (majority baseline 5/6 = 0.833).
(b) Domain-external threshold: for fold k the validation materials of that fold
    (outputs/R1/splits/mat5fold_seed0.parquet, role == "val"; disjoint from the fold's test
    materials) are paired with touch_probe.pairs.build_pairs (seq: seq_items, frame: frame_items;
    rng = default_rng([0, k, 2]) for both levels, = the R2-D validation-pair rng). Validation
    similarities: P0 = cos of raw features, P1supcon = cos(W x) with the saved W
    (outputs/R2/projections/P1supcon_sparsh-dino-base_patch_mean_seed0_fold<k>.pt), both via
    touch_probe.projection.pair_sims (P0 = identity W). t_k = observed validation score
    maximising balanced accuracy (ties -> the highest threshold). t_k is applied to fold k's test
    pairs (the stored sims). Reported per fold, pooled over the 5 folds (each fold with its own
    t_k), and mean/sd over folds. Pooled CIs: material cluster bootstrap (1000 replicates,
    seed 0, same count matrix definition as touch_probe.metrics.PairUniverse, pair weight
    c[mat_a] * c[mat_b]; TPR / FPR / balanced accuracy are per-class rates, unaffected by the
    prevalence normalisation used in scripts/22).
(c) figures/main_distribution.png (seq) and figures/main_distribution_frame.png: P0 | P1supcon,
    OOF same- / different-material cosine density histograms + KDE, vertical line at the median of
    the 5 domain-external thresholds t_k; AUROC [95% CI] from outputs/R2/metrics.csv, balanced
    accuracy / TPR / FPR [95% CI] from outputs/R2/threshold_analysis.csv (read back after writing).

Outputs: outputs/R2/threshold_analysis.csv, outputs/R2/threshold_curves.csv,
         outputs/R2/threshold_meta.json, figures/threshold_curve_<method>_<level>.png,
         figures/main_distribution.png, figures/main_distribution_frame.png.
Run after scripts/22_evaluate_sims.py.
Usage: PYTHONPATH=src python scripts/25_threshold_analysis.py
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import importlib.util
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from touch_probe import metrics as M
from touch_probe.pairs import build_pairs, frame_items, seq_items
from touch_probe.projection import VAL_PAIR_RNG_CODE, pair_sims, split_roles

R1 = ROOT / "outputs" / "R1"
R2 = ROOT / "outputs" / "R2"
SIMS = R2 / "sims"
FIG = R2 / "figures"
ENC, POOL, SEED = "sparsh-dino-base", "patch_mean", 0
METHODS = ["P0", "P1supcon"]
LEVELS = ["seq", "frame"]
FOLDS = range(5)
GRID = np.round(np.linspace(-1.0, 1.0, 2001), 6)


def _plot_module():
    spec = importlib.util.spec_from_file_location("plot_sims", ROOT / "scripts" / "23_plot_sims.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sweep(scores: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Observed thresholds (unique scores, descending) with TPR / FPR of 'score >= t'."""
    ss = M.SortedScores.build(scores, labels)
    y = ss.y.astype(float)
    tp = np.cumsum(np.bincount(ss.gid, weights=y, minlength=ss.n_groups))
    fp = np.cumsum(np.bincount(ss.gid, weights=1.0 - y, minlength=ss.n_groups))
    return ss.group_score, tp / tp[-1], fp / fp[-1]


def best_balacc_threshold(scores: np.ndarray, labels: np.ndarray) -> float:
    thr, tpr, fpr = sweep(scores, labels)
    return float(thr[int(np.argmax(tpr - fpr))])


def eer_threshold(scores: np.ndarray, labels: np.ndarray) -> float:
    thr, tpr, fpr = sweep(scores, labels)
    return float(thr[int(np.argmin(np.abs((1.0 - tpr) - fpr)))])


def rates(scores: np.ndarray, labels: np.ndarray, t: float) -> dict[str, float]:
    pred = scores >= t
    lab = labels.astype(bool)
    tpr = float(pred[lab].mean())
    fpr = float(pred[~lab].mean())
    return {"tpr": tpr, "fpr": fpr, "bal_acc": 0.5 * (tpr + 1.0 - fpr),
            "acc": float((pred == lab).mean())}


def grid_curve(scores: np.ndarray, labels: np.ndarray) -> pd.DataFrame:
    lab = labels.astype(bool)
    pos, neg = np.sort(scores[lab]), np.sort(scores[~lab])
    tpr = 1.0 - np.searchsorted(pos, GRID, side="left") / len(pos)
    fpr = 1.0 - np.searchsorted(neg, GRID, side="left") / len(neg)
    acc = (tpr * len(pos) + (1.0 - fpr) * len(neg)) / (len(pos) + len(neg))
    return pd.DataFrame({"t": GRID, "tpr": tpr, "fpr": fpr, "acc": acc,
                         "bal_acc": 0.5 * (tpr + 1.0 - fpr)})


def bootstrap_rates(df: pd.DataFrame, pred: np.ndarray, return_reps: bool = False):
    """Cluster-bootstrap percentile CIs of pooled TPR / FPR / balanced accuracy / accuracy."""
    uni = M.PairUniverse(df.a_id.to_numpy(), df.b_id.to_numpy(), df.label.to_numpy())
    k = len(uni.ckeys)
    lab = uni.labels
    tp_k = np.bincount(uni.cluster, weights=(pred & lab).astype(float), minlength=k)
    fp_k = np.bincount(uni.cluster, weights=(pred & ~lab).astype(float), minlength=k)
    n_k = np.bincount(uni.cluster, minlength=k).astype(float)
    pos_k = uni.c_a == uni.c_b
    c = uni.counts.astype(float)
    wc = c[:, uni.c_a] * c[:, uni.c_b]
    p_tot = (wc * np.where(pos_k, n_k, 0.0)).sum(1)
    n_tot = (wc * np.where(pos_k, 0.0, n_k)).sum(1)
    tpr = (wc * tp_k).sum(1) / p_tot
    fpr = (wc * fp_k).sum(1) / n_tot
    ratio = lab.sum() / (~lab).sum()
    tn = n_tot - (wc * fp_k).sum(1)
    acc = (tpr * ratio * n_tot + tn) / (ratio * n_tot + n_tot)
    out, reps = {}, {}
    for name, v in (("tpr", tpr), ("fpr", fpr), ("bal_acc", 0.5 * (tpr + 1.0 - fpr)),
                    ("acc", acc)):
        lo, hi = np.nanpercentile(v, [2.5, 97.5])
        out[name] = (float(lo), float(hi))
        reps[name] = v
    return (out, reps) if return_reps else out


def load_oof(method: str, level: str) -> pd.DataFrame:
    parts = [pd.read_parquet(SIMS / f"{method}_{ENC}_{POOL}_{level}_seed{SEED}_fold{k}.parquet")
             for k in FOLDS]
    return pd.concat(parts, ignore_index=True)


def weight_for(method: str, fold: int, dim: int) -> tuple[torch.Tensor, dict]:
    if method == "P0":
        return torch.eye(dim, dtype=torch.float64), {}
    pt = torch.load(R2 / "projections" / f"{method}_{ENC}_{POOL}_seed{SEED}_fold{fold}.pt",
                    map_location="cpu", weights_only=False)
    return pt["weight"], pt


def main() -> None:
    t0 = time.time()
    FIG.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_parquet(R1 / "manifest.parquet")
    index = pd.read_parquet(R1 / "features" / "index.parquet")
    split = pd.read_parquet(R1 / "splits" / f"mat5fold_seed{SEED}.parquet")
    feats = np.load(R1 / "features" / f"{ENC}_inmain_{POOL}.npy")
    met = pd.read_csv(R2 / "metrics.csv")

    val_pairs, checks = {}, {"val_auroc_vs_saved": [], "test_sims_recomputed_maxabs": {},
                             "val_test_material_overlap": 0}
    for k in FOLDS:
        roles = split_roles(split, k)
        val_m = roles["val"]
        checks["val_test_material_overlap"] += len(set(val_m) & set(roles["test"]))
        for level in LEVELS:
            items = (seq_items if level == "seq" else frame_items)(manifest, sorted(val_m))
            vp = build_pairs(items, k, np.random.default_rng([SEED, k, VAL_PAIR_RNG_CODE]))
            mats = set(vp.a_id.str.split("/").str[0]) | set(vp.b_id.str.split("/").str[0])
            assert mats <= set(val_m) and not mats & set(roles["test"])
            val_pairs[(k, level)] = vp

    rows, curves, fold_thr = [], [], {}
    oof_cache = {}
    for method in METHODS:
        for level in LEVELS:
            df = load_oof(method, level)
            oof_cache[(method, level)] = df
            s_all = df.sim.to_numpy().astype(np.float64)
            y_all = df.label.to_numpy()
            base = {"method": method, "enc": ENC, "pool": POOL, "level": level, "seed": SEED}
            pred = np.zeros(len(df), dtype=bool)
            ts, per_fold = [], []
            for k in FOLDS:
                w, pt = weight_for(method, k, feats.shape[1])
                vp = val_pairs[(k, level)]
                vs = pair_sims(w, feats, index, vp, level).sim.to_numpy().astype(np.float64)
                vy = vp.label.to_numpy()
                v_auc = float(roc_auc_score(vy, vs))
                if method != "P0" and level == "seq":
                    checks["val_auroc_vs_saved"].append(
                        {"fold": k, "recomputed": v_auc, "saved": float(pt["best_val_auroc"]),
                         "absdiff": abs(v_auc - float(pt["best_val_auroc"]))})
                t_k = best_balacc_threshold(vs, vy)
                v_r = rates(vs, vy, t_k)
                m = df.fold.to_numpy() == k
                sk, yk = s_all[m], y_all[m]
                if level == "seq" or k == 0:
                    tp_ = df[m].drop(columns="sim").reset_index(drop=True)
                    rec = pair_sims(w, feats, index, tp_, level).sim.to_numpy()
                    checks["test_sims_recomputed_maxabs"][f"{method}_{level}_fold{k}"] = float(
                        np.max(np.abs(rec.astype(np.float64) - sk)))
                t_r = rates(sk, yk, t_k)
                pred[m] = sk >= t_k
                _, tpr_o, fpr_o = sweep(sk, yk)
                ts.append(t_k)
                per_fold.append(t_r)
                rows.append({**base, "row_type": "fold", "fold": k, "threshold": t_k,
                             "selected_on": f"val materials fold {k} (domain-external)",
                             "n_val_pairs": len(vp), "n_val_pos": int(vy.sum()),
                             "val_auroc": v_auc, "val_bal_acc": v_r["bal_acc"],
                             "n_test_pairs": int(m.sum()), "n_test_pos": int(yk.sum()),
                             "test_auroc": float(roc_auc_score(yk, sk)),
                             **{f"test_{x}": t_r[x] for x in ("tpr", "fpr", "bal_acc", "acc")},
                             "test_oracle_bal_acc": float(0.5 * (1 + np.max(tpr_o - fpr_o)))})
            fold_thr[(method, level)] = ts
            lab = y_all.astype(bool)
            pooled = {"tpr": float(pred[lab].mean()), "fpr": float(pred[~lab].mean()),
                      "acc": float((pred == lab).mean())}
            pooled["bal_acc"] = 0.5 * (pooled["tpr"] + 1.0 - pooled["fpr"])
            ci = bootstrap_rates(df, pred)
            common = {"n_test_pairs": len(df), "n_test_pos": int(lab.sum()),
                      "test_auroc": float(roc_auc_score(y_all, s_all))}
            rows.append({**base, "row_type": "pooled_val_thresholds", "fold": "all",
                         "threshold": float(np.median(ts)),
                         "selected_on": "per-fold val thresholds t_k (threshold col = median)",
                         **common, **{f"test_{x}": pooled[x] for x in pooled},
                         **{f"test_{x}_ci_low": ci[x][0] for x in ci},
                         **{f"test_{x}_ci_high": ci[x][1] for x in ci},
                         "threshold_min": float(np.min(ts)), "threshold_max": float(np.max(ts))})
            pf = pd.DataFrame(per_fold)
            rows.append({**base, "row_type": "mean_over_folds", "fold": "mean",
                         "threshold": float(np.mean(ts)), "threshold_sd": float(np.std(ts, ddof=1)),
                         "selected_on": "per-fold val thresholds (mean +- sd over 5 folds)",
                         **{f"test_{x}": float(pf[x].mean()) for x in pf},
                         **{f"test_{x}_sd": float(pf[x].std(ddof=1)) for x in pf}})
            t_med = float(np.median(ts))
            for rt, t, note in (
                    ("median_val_threshold_on_oof", t_med,
                     "median of the 5 val thresholds applied to all OOF pairs"),
                    ("oof_eer_threshold", eer_threshold(s_all, y_all),
                     "chosen on OOF test pairs (optimistic)"),
                    ("oof_youden_threshold", best_balacc_threshold(s_all, y_all),
                     "chosen on OOF test pairs (optimistic; = max balanced accuracy)")):
                r = rates(s_all, y_all, t)
                pred_t = s_all >= t
                ci_t = bootstrap_rates(df, pred_t)
                rows.append({**base, "row_type": rt, "fold": "all", "threshold": t,
                             "selected_on": note, **common,
                             **{f"test_{x}": r[x] for x in r},
                             **{f"test_{x}_ci_low": ci_t[x][0] for x in ci_t},
                             **{f"test_{x}_ci_high": ci_t[x][1] for x in ci_t}})
            cur = grid_curve(s_all, y_all)
            curves.append(cur.assign(**base))
            print(f"{method} {level}: t_k={np.round(ts, 4).tolist()} pooled bal_acc "
                  f"{pooled['bal_acc']:.4f} [{ci['bal_acc'][0]:.4f}, {ci['bal_acc'][1]:.4f}] "
                  f"TPR {pooled['tpr']:.4f} FPR {pooled['fpr']:.4f}", flush=True)

    cols_first = ["method", "enc", "pool", "level", "seed", "row_type", "fold", "threshold",
                  "selected_on"]
    ta = pd.DataFrame(rows)
    ta = ta[cols_first + [c for c in ta.columns if c not in cols_first]]
    ta.to_csv(R2 / "threshold_analysis.csv", index=False)
    pd.concat(curves, ignore_index=True).to_csv(R2 / "threshold_curves.csv", index=False)

    ta = pd.read_csv(R2 / "threshold_analysis.csv")
    pm = _plot_module()
    written = []
    for method in METHODS:
        for level in LEVELS:
            written.append(plot_threshold_curve(pm, method, level, ta,
                                                pd.read_csv(R2 / "threshold_curves.csv")))
    for level, name in (("seq", "main_distribution.png"), ("frame", "main_distribution_frame.png")):
        written.append(plot_main(pm, level, name, oof_cache, met, ta))
    meta = {"seconds": time.time() - t0, "checks": checks,
            "fold_thresholds": {f"{m}_{lv}": v for (m, lv), v in fold_thr.items()},
            "figures": [p.name for p in written],
            "val_pair_rng": "default_rng([0, fold, 2]) for seq and frame",
            "decision_rule": "same material iff cosine >= t"}
    (R2 / "threshold_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(checks, indent=1)[:2000])
    print(f"done in {time.time() - t0:.1f} s")


def _sel(ta: pd.DataFrame, method: str, level: str, row_type: str) -> pd.Series:
    r = ta[(ta.method == method) & (ta.level == level) & (ta.row_type == row_type)]
    assert len(r) == 1, (method, level, row_type)
    return r.iloc[0]


def plot_threshold_curve(pm, method: str, level: str, ta: pd.DataFrame,
                         cur: pd.DataFrame) -> Path:
    plt = pm.plt
    c = cur[(cur.method == method) & (cur.level == level)]
    eer = _sel(ta, method, level, "oof_eer_threshold")
    you = _sel(ta, method, level, "oof_youden_threshold")
    pooled = _sel(ta, method, level, "pooled_val_thresholds")
    folds = ta[(ta.method == method) & (ta.level == level) & (ta.row_type == "fold")]
    fig, ax = plt.subplots(figsize=(8.0, 6.2))
    for col, lbl, color in (("tpr", "TPR (same-material pairs accepted)", pm.BLUE),
                            ("fpr", "FPR (different-material pairs accepted)", pm.ORANGE),
                            ("acc", "accuracy (1:5 pair set)", pm.AQUA),
                            ("bal_acc", "balanced accuracy", pm.VIOLET)):
        ax.plot(c.t, c[col], color=color, lw=2, label=lbl)
    ax.axvline(eer.threshold, color=pm.INK, ls="--", lw=1.2,
               label=f"EER threshold (OOF) t={eer.threshold:.3f}: TPR {eer.test_tpr:.3f}, "
                     f"FPR {eer.test_fpr:.3f}")
    ax.axvline(you.threshold, color=pm.INK, ls=":", lw=1.5,
               label=f"Youden threshold (OOF) t={you.threshold:.3f}: bal. acc "
                     f"{you.test_bal_acc:.3f}")
    ax.axvline(pooled.threshold, color=pm.MUTED, ls="-", lw=1.5,
               label=f"val-selected (median of 5 folds) t={pooled.threshold:.3f}: "
                     f"test bal. acc {pooled.test_bal_acc:.3f}")
    for t in folds.threshold:
        ax.plot([t, t], [-0.03, 0.0], color=pm.MUTED, lw=1.5)
    ax.set_xlim(-1, 1)
    ax.set_ylim(-0.04, 1.02)
    ax.set_xlabel("fixed cosine threshold t (predict same material iff cos >= t)")
    ax.set_ylabel("rate")
    ax.set_title(f"{pm.METHOD_LABEL[method]} | dino-base patch-mean | {level} level | OOF "
                 "unseen materials", color=pm.INK, fontsize=10)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), fontsize=7.5, ncol=2)
    ax.text(0.01, 0.02, "ticks at bottom: the 5 per-fold val thresholds", transform=ax.transAxes,
            fontsize=7.5, color=pm.MUTED)
    fig.tight_layout()
    out = FIG / f"threshold_curve_{method}_{level}.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_main(pm, level: str, name: str, cache: dict, met: pd.DataFrame,
              ta: pd.DataFrame) -> Path:
    plt = pm.plt
    bins = pm.common_bins([cache[(m, level)].sim.to_numpy() for m in METHODS])
    grid = np.linspace(bins[0], bins[-1], 400)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.9), sharex=True)
    unit = "sequence level (mean of 5 frames)" if level == "seq" else "frame level"
    for ax, method in zip(axes, METHODS, strict=True):
        d = cache[(method, level)]
        s = d.sim.to_numpy()
        lab = d.label.to_numpy() == 1
        pos, neg = s[lab], s[~lab]
        ax.hist(neg, bins=bins, density=True, color=pm.ORANGE, alpha=0.35,
                label=f"different material (n={len(neg):,})")
        ax.hist(pos, bins=bins, density=True, color=pm.BLUE, alpha=0.35,
                label=f"same material (n={len(pos):,})")
        pm.kde_line(ax, neg, grid, pm.ORANGE)
        pm.kde_line(ax, pos, grid, pm.BLUE)
        r = _sel(ta, method, level, "pooled_val_thresholds")
        ax.axvline(r.threshold, color=pm.INK, lw=1.6, ls="--",
                   label=f"threshold t = {r.threshold:.3f}\n(median of 5 val-selected)")
        m = pm.lookup(met, method, ENC, POOL, level)
        txt = (f"AUROC {pm.fmt_ci(m)}\n"
               f"at val-selected thresholds (test):\n"
               f"  balanced acc {r.test_bal_acc:.3f} [{r.test_bal_acc_ci_low:.3f}, "
               f"{r.test_bal_acc_ci_high:.3f}]\n"
               f"  TPR {r.test_tpr:.3f}   FPR {r.test_fpr:.3f}")
        ax.text(0.02, 0.97, txt, transform=ax.transAxes, va="top", ha="left", fontsize=8.5,
                color=pm.INK, bbox={"facecolor": "white", "edgecolor": pm.GRID, "alpha": 0.9})
        ax.set_title(f"{pm.METHOD_LABEL[method]} | dino-base patch-mean | {unit}",
                     color=pm.INK, fontsize=10)
        ax.set_xlabel("cosine similarity")
        ax.set_ylabel("density")
        ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.76), fontsize=7.5)
    fig.suptitle("Same- vs different-material cosine similarity on unseen materials "
                 "(material-disjoint 5-fold OOF, split seed 0)", color=pm.INK)
    fig.tight_layout()
    out = FIG / name
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


if __name__ == "__main__":
    main()
