"""Mass (mass136) readout: the v1 GPU fp64 closed-form ridge + in-domain / LOCO protocol, applied to any candidate key.

Step-by-step identical to v1 ``experiments/abo_backbone_comparison.run_abo_backbone_probe`` (its components are
imported read-only):
  * samples: valid manifest rows sorted by row_id (2049); in-domain = manifest split column train/val/test (1627/206/216);
  * LOCO: each product_type with count >= 15 is held out in turn (49 folds); the rest go to train if
    split_bucket(group_key) < 90, otherwise to val;
  * readout: ``fit_ridge_probe_torch`` (= the function used by ``fit_ridge_probe`` when MASS_PROBE_DEVICE=cuda):
    StandardScaler(train) + exact ridge, alpha grid 1e-6..1e6, selected on val MAE_log2 (ties -> larger alpha);
  * prediction rows / summary: v1 ``_fold_rows`` and ``summarize_group`` (constant baseline = each fold's own training mean).
The only implementation difference: features are loaded into memory once by row_id and then sliced by position (v1
reads the zarr once per subset; values are identical).
The "in-domain val MAE_log2" used for key selection is the val metric of this single in-domain fit (v1 scripts/62
refits once more and obtains the same number).
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from mass_probe.data.abo_manifest import load_manifest, split_bucket
from mass_probe.experiments.abo_backbone_comparison import BACKBONE_PREDICTION_COLUMNS
from mass_probe.experiments.abo_exact_mass import _fold_rows, summarize_group
from mass_probe.paths import PROJECT_ROOT
from mass_probe.probes.ridge import RidgeProbeConfig
from mass_probe.probes.ridge_torch import fit_ridge_probe_torch

from .config import (ALPHA_NEAR_TIE_DIAG, ALPHA_TIE_PREFER, ALPHA_TIE_REL_TOL, LOCO_MIN_CLASS, LOCO_TRAIN_BUCKET_MAX,
                     MASS_ALPHAS, MASS_GROUP, MASS_LABEL, MASS_MANIFEST, REPO)

RIDGE_CFG = RidgeProbeConfig(alphas=tuple(MASS_ALPHAS), rel_tol=ALPHA_TIE_REL_TOL)
READOUT_CONFIG = {
    "ridge": "StandardScaler(train) + exact ridge (GPU torch fp64 closed-form SVD solution, = v1 fit_ridge_probe_torch)",
    "alphas": list(MASS_ALPHAS),
    "alpha_selection": "minimum val MAE_log2",
    "alpha_tie_rule": (f"val MAE_log2 <= best + {ALPHA_TIE_REL_TOL:g}*max(|best|,1) counts as a tie -> take the largest alpha"
                       " (deterministic; same value as v1 select_hyperparameter(prefer='larger'))"),
    "alpha_tie_prefer": ALPHA_TIE_PREFER, "alpha_tie_rel_tol": ALPHA_TIE_REL_TOL,
}
if ALPHA_TIE_PREFER != "larger":
    raise RuntimeError("ALPHA_TIE_PREFER only supports larger")


def alpha_tie_diag(val_curve: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Alpha-curve diagnostics of one fold: selected alpha, relative val MAE gap between best and second best, number of tied alphas (reported only; does not change the selection)."""
    mae = np.asarray([e["val_mae_log2"] for e in val_curve], np.float64)
    alphas = np.asarray([e["alpha"] for e in val_curve], np.float64)
    fin = np.isfinite(mae)
    best = float(np.min(mae[fin]))
    srt = np.sort(mae[fin])
    gap = float((srt[1] - srt[0]) / max(abs(best), 1.0)) if srt.size > 1 else float("inf")
    thr = best + ALPHA_TIE_REL_TOL * max(abs(best), 1.0)
    sel = [e["alpha"] for e in val_curve if e.get("selected")]
    return {"alpha": float(sel[0]) if sel else float("nan"), "rel_gap_runner_up": gap,
            "n_tied": int(np.sum(fin & (mae <= thr))), "near_tie": bool(gap < ALPHA_NEAR_TIE_DIAG),
            "best_alphas_by_mae": [float(a) for a in alphas[fin][np.argsort(mae[fin], kind="stable")][:2]]}


@dataclass
class MassContext:
    valid: pd.DataFrame
    splits: Dict[str, np.ndarray]
    folds: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]]
    data_root: Path


def build_mass_context(repo: Path = REPO) -> MassContext:
    manifest = load_manifest(repo / MASS_MANIFEST)
    valid = manifest[manifest["valid"]].sort_values("row_id", kind="stable").reset_index(drop=True)
    splits = {s: np.flatnonzero((valid["split"] == s).to_numpy()) for s in ("train", "val", "test")}
    counts = valid["product_type"].value_counts()
    held_values = tuple(sorted(counts[counts >= LOCO_MIN_CLASS].index))
    buckets = valid[MASS_GROUP].map(split_bucket).to_numpy()
    pt = valid["product_type"].to_numpy()
    folds = []
    for held in held_values:
        in_dom = pt != held
        folds.append((str(held), np.flatnonzero(in_dom & (buckets < LOCO_TRAIN_BUCKET_MAX)),
                      np.flatnonzero(in_dom & (buckets >= LOCO_TRAIN_BUCKET_MAX)), np.flatnonzero(~in_dom)))
    return MassContext(valid=valid, splits=splits, folds=folds,
                       data_root=PROJECT_ROOT / "data/ABO_derived/mass136_dataset")


def _fit(X, y, tr, va, device, backend: str = "gpu"):
    """backend="gpu" (main v2 readout) = v1 fit_ridge_probe_torch; backend="sklearn" = the v1 CPU sklearn lsqr path
    (only used for the "readout backend / alpha tie" column of the v1 -> v2 attribution, not in the tables)."""
    if backend == "gpu":
        return fit_ridge_probe_torch(X[tr], y[tr], X[va], y[va], cfg=RIDGE_CFG, device=device)
    if backend == "sklearn":
        import os

        from mass_probe.probes.ridge import fit_ridge_probe

        prev = os.environ.get("MASS_PROBE_DEVICE")
        os.environ["MASS_PROBE_DEVICE"] = "cpu"
        try:
            return fit_ridge_probe(X[tr], y[tr], X[va], y[va], cfg=RIDGE_CFG)
        finally:
            if prev is None:
                os.environ.pop("MASS_PROBE_DEVICE", None)
            else:
                os.environ["MASS_PROBE_DEVICE"] = prev
    raise ValueError(backend)


def run_mass_key(X: np.ndarray, ctx: MassContext, model: str, key: str, device: str = "cuda",
                 with_loco: bool = True, backend: str = "gpu") -> Dict[str, Any]:
    """Full readout of one candidate key. ``X`` = float32 [n_valid, D], row order = ctx.valid.

    Returns a dict: val_mae_log2 / in_domain_alpha (for key selection), table (prediction rows, incl. the _const_pred_log2 column), pooled."""
    t0 = time.time()
    if X.shape[0] != len(ctx.valid):
        raise ValueError(f"X rows {X.shape[0]} != valid {len(ctx.valid)}")
    if not np.all(np.isfinite(X)):
        raise ValueError(f"{model}/{key}: features contain nan/inf")
    v = ctx.valid
    y = v[MASS_LABEL].to_numpy(dtype=np.float64)
    tr, va, te = ctx.splits["train"], ctx.splits["val"], ctx.splits["test"]
    fitted = _fit(X, y, tr, va, device, backend)
    pred = np.asarray(fitted.predict(X[te]), dtype=np.float64)
    frames = [_fold_rows(v.iloc[te], pred, float(np.mean(y[tr])), "in_domain_test", "random_split",
                         float(fitted.hyperparameter), ctx.data_root)]
    out: Dict[str, Any] = {
        "model": model, "key": key,
        "val_mae_log2": float(fitted.val_metrics["mae_log2"]),
        "in_domain_alpha": float(fitted.hyperparameter),
        "n_train": int(tr.size), "n_val": int(va.size), "n_test": int(te.size),
        "fold_alphas": {"in_domain_test": float(fitted.hyperparameter)},
        "alpha_diag": {"in_domain_test": alpha_tie_diag(fitted.val_curve)},
        "backend": backend, "readout_config": READOUT_CONFIG,
    }
    if with_loco:
        for held, ftr, fva, fte in ctx.folds:
            fold = _fit(X, y, ftr, fva, device, backend)
            p = np.asarray(fold.predict(X[fte]), dtype=np.float64)
            cond = f"loco_heldout_{held}"
            frames.append(_fold_rows(v.iloc[fte], p, float(np.mean(y[ftr])), "loco", cond,
                                     float(fold.hyperparameter), ctx.data_root))
            out["fold_alphas"][cond] = float(fold.hyperparameter)
            out["alpha_diag"][cond] = alpha_tie_diag(fold.val_curve)
    table = pd.concat(frames, ignore_index=True)
    table["model"] = model
    table = table[list(BACKBONE_PREDICTION_COLUMNS) + ["_const_pred_log2"]]
    pooled = {}
    for protocol in ("in_domain_test", "loco"):
        m = (table["protocol"] == protocol).to_numpy()
        if not m.any():
            continue
        rec = summarize_group(table.loc[m, "gt_log2"].to_numpy(np.float64), table.loc[m, "pred_log2"].to_numpy(np.float64),
                              table.loc[m, "_const_pred_log2"].to_numpy(np.float64))
        rec["n_categories"] = int(table.loc[m, "product_type"].nunique())
        rec["n_folds"] = int(table.loc[m, "condition"].nunique())
        pooled[protocol] = rec
    out["pooled"] = pooled
    out["n_near_tie_folds"] = int(sum(d["near_tie"] for d in out["alpha_diag"].values()))
    out["table"] = table
    out["seconds"] = round(time.time() - t0, 2)
    return out


def write_mass_key(res: Dict[str, Any], out_dir: Path) -> None:
    """Write predictions_per_image.parquet (v1 columns + const_pred_log2), metrics_pooled.csv, run_summary.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    t = res["table"].rename(columns={"_const_pred_log2": "const_pred_log2"})
    t.to_parquet(out_dir / "predictions_per_image.parquet", index=False)
    rows = []
    for protocol, rec in res["pooled"].items():
        r = {"protocol": protocol, **rec, "key": res["key"], "model": res["model"]}
        rows.append(r)
    pd.DataFrame(rows).to_csv(out_dir / "metrics_pooled.csv", index=False)
    summ = {k: v for k, v in res.items() if k not in ("table",)}
    (out_dir / "run_summary.json").write_text(json.dumps(summ, indent=1, default=float), encoding="utf-8")
