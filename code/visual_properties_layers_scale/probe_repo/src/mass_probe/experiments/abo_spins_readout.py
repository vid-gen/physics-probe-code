"""ABO spins (turntable video) exact-mass ridge read-out: in-domain split + LOCO, (position, sigma) chosen on val.

Plan: ``diffusion_encoder/plans/abo_spins_plan_v1.0.txt`` sections 1, 3, 9.

Same protocol as :func:`mass_probe.experiments.abo_backbone_comparison.run_abo_backbone_probe`
(StandardScaler(train) + ridge, alpha chosen on validation MAE_log2, test evaluated once;
LOCO: each held-out ``product_type`` is the test fold, the remaining rows are split
train/val by ``split_bucket(group_key) < 90``), re-implemented here only because

* the spins manifest has no ``valid`` / ``group_key`` / ``image_id`` / path columns and its
  feature stores may be keyed by a different ``row_id`` (batch store) -- the rows are
  joined on ``spin_id`` instead;
* the plan's LOCO threshold is ``>= 10`` items per category (mass136 used 15);
* the feature matrix is loaded once per key and reused by all ~42 folds (speed).

The ridge itself is the library :func:`mass_probe.probes.ridge.fit_ridge_probe` (GPU fp64
closed form when ``MASS_PROBE_DEVICE=cuda``), and per-image rows / metrics come from the
unchanged ``abo_exact_mass._fold_rows`` / ``summarize_group``, so every output table has
the column layout of ``results/abo_backbone_comparison/<model>/<key>_<rep>/``.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from mass_probe.data.abo_manifest import split_bucket
from mass_probe.experiments.abo_backbone_comparison import BACKBONE_PREDICTION_COLUMNS
from mass_probe.experiments.abo_exact_mass import PER_CATEGORY_COLUMNS, _fold_rows, summarize_group
from mass_probe.probes.ridge import DEFAULT_RIDGE_ALPHAS, RidgeProbeConfig, fit_ridge_probe

__all__ = [
    "SPINS_POOLINGS",
    "SPINS_REPRESENTATIONS",
    "SpinsReadoutConfig",
    "build_readout_frame",
    "heldout_categories",
    "loco_folds",
    "rank_val_selection",
    "rep_label",
    "run_spins_key",
]

SPINS_REPRESENTATIONS: tuple[str, ...] = ("clipA", "clipB", "ctrl1", "ctrl2A", "ctrl2B")
SPINS_POOLINGS: tuple[str, ...] = ("target_mask", "f0_target_mask")


@dataclass(frozen=True)
class SpinsReadoutConfig:
    label_column: str = "target_log2_mass"
    group_column: str = "group_key"
    alphas: tuple[float, ...] = DEFAULT_RIDGE_ALPHAS
    heldout_train_bucket_max: int = 90
    min_heldout_class_size: int = 10


def rep_label(representation: str, pooling: str) -> str:
    """Directory / summary label of one (store representation, pooled vector) pair."""
    return representation if pooling == "target_mask" else f"{representation}_{pooling.replace('_target_mask', '')}"


def build_readout_frame(manifest: pd.DataFrame, store_index: pd.DataFrame, subset: str = "all") -> pd.DataFrame:
    """Join the spins manifest with a store index on ``spin_id``.

    Returns the manifest rows present in the store (sorted by manifest ``row_id``) with the
    columns ``_fold_rows`` needs (``image_id`` = spin_id, ``group_key`` = item_id,
    ``num_instances`` = 1, relative ``rgb_path`` / ``mask_path``, ``target_mass_kg``) plus
    ``store_row_id`` (the row id to load from the store).  ``subset='in520'`` keeps only the
    mass136-overlap rows (their split is the mass136 split already, see manifest
    ``split_source``).
    """
    if subset not in ("all", "in520"):
        raise ValueError(f"unknown subset {subset!r}")
    idx = store_index[["spin_id", "row_id"]].rename(columns={"row_id": "store_row_id"})
    if idx["spin_id"].duplicated().any():
        raise RuntimeError("store index has duplicate spin_id")
    df = manifest.merge(idx, on="spin_id", how="inner", validate="one_to_one")
    if subset == "in520":
        df = df[df["in520"].astype(bool)]
    df = df.sort_values("row_id", kind="stable").reset_index(drop=True)
    df["image_id"] = df["spin_id"].astype(str)
    df["group_key"] = df["item_id"].astype(str)
    df["num_instances"] = 1
    df["rgb_path"] = "frames/" + df["spin_id"].astype(str)
    df["mask_path"] = "masks/" + df["spin_id"].astype(str) + ".npz"
    df["target_mass_kg"] = df["target_kg"].astype(np.float64)
    df["_pos"] = np.arange(len(df), dtype=np.int64)
    return df


def heldout_categories(frame: pd.DataFrame, min_size: int) -> tuple[str, ...]:
    """Categories held out in LOCO: ``product_type`` with ``>= min_size`` rows (others only train/val)."""
    counts = frame["product_type"].value_counts()
    return tuple(sorted(str(c) for c in counts[counts >= min_size].index))


def loco_folds(
    frame: pd.DataFrame, cfg: SpinsReadoutConfig
) -> Iterator[tuple[str, pd.DataFrame, pd.DataFrame, pd.DataFrame]]:
    """Yield ``(held, train, val, test)`` per held-out category (same rule as abo_backbone_comparison)."""
    buckets_all = frame[cfg.group_column].map(split_bucket)
    for held in heldout_categories(frame, cfg.min_heldout_class_size):
        is_held = (frame["product_type"].astype(str) == held).to_numpy()
        rest = ~is_held
        b = buckets_all.to_numpy()
        train = frame[rest & (b < cfg.heldout_train_bucket_max)]
        val = frame[rest & (b >= cfg.heldout_train_bucket_max)]
        yield held, train, val, frame[is_held]


def rank_val_selection(rows: pd.DataFrame) -> pd.DataFrame:
    """Rank keys by in-domain validation MAE_log2 (ties -> smaller sigma, then position order), as scripts/62.

    Rows with NaN validation MAE (empty val split) go last.  Adds ``val_rank`` (1 = selected).
    """
    out = rows.copy()
    out["_nan"] = out["in_domain_val_mae_log2"].isna()
    out = out.sort_values(["_nan", "in_domain_val_mae_log2", "t", "pos_order"], kind="stable").drop(columns="_nan")
    out = out.reset_index(drop=True)
    out.insert(0, "val_rank", np.arange(1, len(out) + 1))
    return out


def _fit(X: np.ndarray, tr: pd.DataFrame, va: pd.DataFrame, cfg: SpinsReadoutConfig):
    return fit_ridge_probe(
        X[tr["_pos"].to_numpy()], tr[cfg.label_column].to_numpy(np.float64),
        X[va["_pos"].to_numpy()], va[cfg.label_column].to_numpy(np.float64),
        cfg=RidgeProbeConfig(alphas=tuple(cfg.alphas)),
    )


def run_spins_key(
    X: np.ndarray,
    frame: pd.DataFrame,
    model: str,
    layer: str,
    representation: str,
    data_root: str,
    cfg: SpinsReadoutConfig | None = None,
    log=print,
) -> dict[str, Any]:
    """In-domain + LOCO for one feature matrix ``X`` (rows aligned with ``frame['_pos']``).

    Returns ``{"table", "pooled", "per_category", "fold_alphas", "in_domain_val_mae_log2",
    "in_domain_alpha", "n_train", "n_val", "skipped"}``.  Folds whose train or val part is
    empty are skipped (listed in ``skipped``) instead of raising (tiny smoke subsets only).
    """
    from pathlib import Path

    cfg = cfg or SpinsReadoutConfig()
    if X.shape[0] != len(frame):
        raise ValueError(f"X rows {X.shape[0]} != frame rows {len(frame)}")
    if not np.isfinite(X).all():
        raise RuntimeError(f"{model}/{layer}/{representation}: non-finite features")
    root = Path(data_root)
    frames: list[pd.DataFrame] = []
    fold_alphas: dict[str, float] = {}
    skipped: list[str] = []
    splits = {s: frame[frame["split"] == s] for s in ("train", "val", "test")}
    val_mae, val_alpha = float("nan"), float("nan")
    if min(len(v) for v in splits.values()) == 0:
        skipped.append("in_domain_test")
        log(f"  [skip] in_domain: n_train/val/test={[len(v) for v in splits.values()]}")
    else:
        fitted = _fit(X, splits["train"], splits["val"], cfg)
        pred = fitted.predict(X[splits["test"]["_pos"].to_numpy()]).astype(np.float64)
        const = float(np.mean(splits["train"][cfg.label_column].to_numpy(np.float64)))
        frames.append(_fold_rows(splits["test"], pred, const, "in_domain_test", "random_split",
                                 float(fitted.hyperparameter), root))
        fold_alphas["in_domain_test"] = float(fitted.hyperparameter)
        val_mae, val_alpha = float(fitted.val_metrics["mae_log2"]), float(fitted.hyperparameter)
    for held, train, val, test in loco_folds(frame, cfg):
        condition = f"loco_heldout_{held}"
        if len(train) == 0 or len(val) == 0:
            skipped.append(condition)
            log(f"  [skip] {condition}: n_train={len(train)} n_val={len(val)}")
            continue
        fold = _fit(X, train, val, cfg)
        pred = fold.predict(X[test["_pos"].to_numpy()]).astype(np.float64)
        const = float(np.mean(train[cfg.label_column].to_numpy(np.float64)))
        frames.append(_fold_rows(test, pred, const, "loco", condition, float(fold.hyperparameter), root))
        fold_alphas[condition] = float(fold.hyperparameter)

    if frames:
        table = pd.concat(frames, ignore_index=True)
        const_pred = table.pop("_const_pred_log2").to_numpy(np.float64)
    else:
        table = pd.DataFrame(columns=[c for c in BACKBONE_PREDICTION_COLUMNS if c != "model"])
        const_pred = np.zeros(0)
    table["model"] = model
    table = table[list(BACKBONE_PREDICTION_COLUMNS)]

    pooled: list[dict[str, Any]] = []
    per_cat: list[dict[str, Any]] = []
    for protocol in ("in_domain_test", "loco"):
        m = (table["protocol"] == protocol).to_numpy()
        rec: dict[str, Any] = {"protocol": protocol}
        if m.any():
            rec.update(summarize_group(table.loc[m, "gt_log2"].to_numpy(np.float64),
                                       table.loc[m, "pred_log2"].to_numpy(np.float64), const_pred[m]))
        else:
            rec.update({"n": 0, "mae_log2": float("nan"), "within2x": float("nan"), "spearman": float("nan"),
                        "const_mae_log2": float("nan")})
        rec["n_categories"] = int(table.loc[m, "product_type"].nunique())
        rec["n_folds"] = int(table.loc[m, "condition"].nunique())
        rec.update({"layer": layer, "representation": representation, "model": model})
        pooled.append(rec)
        sub = table.loc[m]
        sub_const = const_pred[m]
        for product_type, idx in sub.groupby("product_type").indices.items():
            st = summarize_group(sub.iloc[idx]["gt_log2"].to_numpy(np.float64),
                                 sub.iloc[idx]["pred_log2"].to_numpy(np.float64), sub_const[idx])
            alphas = sorted(set(sub.iloc[idx]["fold_alpha"].tolist()))
            per_cat.append({"protocol": protocol, "product_type": str(product_type), "n": st["n"],
                            "mae_log2": st["mae_log2"], "median_factor": st["median_factor"],
                            "within2x": st["within2x"], "within4x": st["within4x"], "bias": st["bias"],
                            "spearman": st["spearman"], "r2": st["r2"], "const_mae_log2": st["const_mae_log2"],
                            "alpha": float(alphas[0]) if len(alphas) == 1 else float("nan")})
    per_cat_df = pd.DataFrame(per_cat, columns=list(PER_CATEGORY_COLUMNS))
    if len(per_cat_df):
        per_cat_df = per_cat_df.sort_values(["protocol", "product_type"], kind="stable")
    return {
        "table": table, "pooled": pooled, "per_category": per_cat_df, "fold_alphas": fold_alphas,
        "in_domain_val_mae_log2": val_mae, "in_domain_alpha": val_alpha,
        "n_train": len(splits["train"]), "n_val": len(splits["val"]), "n_test": len(splits["test"]),
        "skipped": skipped,
    }


def paired_rows_metrics(table: pd.DataFrame, protocol: str, items: Sequence[str] | None = None) -> dict[str, Any]:
    """MAE_log2 / within2x / spearman of ``table`` rows of ``protocol`` (optionally restricted to ``items``)."""
    sub = table[table["protocol"] == protocol]
    if items is not None:
        sub = sub[sub["item_id"].astype(str).isin(set(map(str, items)))]
    if len(sub) == 0:
        return {"n": 0, "mae_log2": float("nan"), "within2x": float("nan"), "spearman": float("nan")}
    st = summarize_group(sub["gt_log2"].to_numpy(np.float64), sub["pred_log2"].to_numpy(np.float64))
    return {"n": int(st["n"]), "mae_log2": st["mae_log2"], "within2x": st["within2x"], "spearman": st["spearman"]}
