"""ABO exact-mass (kg) read-out for a *matrix of frozen backbones*.

This module generalises :mod:`mass_probe.experiments.abo_exact_mass` from the
single fixed ViT-L/16 ``L24`` run to an arbitrary ``(model, layer, representation)``
triple, so the same manifest / split / ridge protocol can be applied to every
DINOv3 size and to SigLIP.  It **reuses** the exact-mass module's metric,
per-image and split machinery unchanged (imported, never re-implemented), so a
number produced here for ``dinov3_vitl16`` / ``L24`` / ``target_mask`` is
bit-for-bit the number ``abo_exact_mass`` produces -- that identity is what the
plan's ViT-L reproduction check ([V1]) relies on.

Plan: ``plans/abo_mass_backbone_comparison_plan.txt`` sections 1-2.

What it does NOT do (deliberately, unlike ``abo_exact_mass``):
    * no ``reproducibility_vs_2026-09-01.csv`` -- that comparison is specific to
      the L24 rerun and reads ViT-L-only prediction parquets;
    * it takes an explicit ``store_path`` / ``model`` / ``layer`` and writes into
      ``<out_dir>`` = ``results/abo_backbone_comparison/<model>/<layer>_<rep>/``.

The probe is :func:`mass_probe.probes.ridge.fit_ridge_probe` (StandardScaler on
train only, ``alpha`` chosen on validation ``MAE_log2`` only, test evaluated
once).  Only existing manifests / feature stores are read; only new files under
``out_dir`` are written.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import numpy as np

from mass_probe.data.abo_manifest import load_manifest, split_bucket
from mass_probe.experiments.abo_exact_mass import (
    PER_CATEGORY_COLUMNS,
    PREDICTION_COLUMNS,
    _features,
    _fold_rows,
    summarize_group,
)
from mass_probe.features.feature_store import FeatureStore
from mass_probe.paths import PROJECT_ROOT
from mass_probe.probes.ridge import DEFAULT_RIDGE_ALPHAS, RidgeProbeConfig, fit_ridge_probe

if TYPE_CHECKING:
    import pandas as pd

__all__ = [
    "BACKBONE_PREDICTION_COLUMNS",
    "AboBackboneProbeConfig",
    "run_abo_backbone_probe",
]

BACKBONE_PREDICTION_COLUMNS: Tuple[str, ...] = PREDICTION_COLUMNS + ("model",)


@dataclass
class AboBackboneProbeConfig:
    """One ``(model, store, layer, representation)`` run of the frozen protocol."""

    model: str
    store_path: str
    layer: str
    representation: str = "target_mask"
    manifest_path: str = "data/manifests/abo_mass136.parquet"
    data_root: str = str(PROJECT_ROOT / "data/ABO_derived/mass136_dataset")
    label_column: str = "target_log2_mass"
    group_column: str = "group_key"
    alphas: Tuple[float, ...] = DEFAULT_RIDGE_ALPHAS
    heldout_train_bucket_max: int = 90
    min_heldout_class_size: int = 15


class _RunCfgShim:
    """Adapter so the imported ``abo_exact_mass._features`` (which reads
    ``cfg.layer`` / ``cfg.representation``) works with this module's config."""

    def __init__(self, layer: str, representation: str, label_column: str) -> None:
        self.layer = layer
        self.representation = representation
        self.label_column = label_column


def run_abo_backbone_probe(
    cfg: AboBackboneProbeConfig,
    root: Optional[Path] = None,
    out_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Run in-domain + LOCO for one ``(model, layer, representation)`` and dump tables.

    Writes ``predictions_per_image.{parquet,csv}``, ``metrics_pooled.csv``,
    ``metrics_per_category.csv`` and ``run_summary.json`` under ``out_dir``.
    Returns the run summary dict.
    """
    import pandas as pd

    from mass_probe.config import repo_root

    base = Path(root) if root is not None else repo_root()
    out = Path(out_dir) if out_dir is not None else base / "results/abo_backbone_comparison" / cfg.model / (
        f"{cfg.layer}_{cfg.representation}"
    )
    if not out.is_absolute():
        out = base / out
    out.mkdir(parents=True, exist_ok=True)
    data_root = Path(cfg.data_root)
    shim = _RunCfgShim(cfg.layer, cfg.representation, cfg.label_column)

    manifest = load_manifest(base / cfg.manifest_path)
    valid = manifest[manifest["valid"]].sort_values("row_id", kind="stable").reset_index(drop=True)
    store_path = Path(cfg.store_path)
    if not store_path.is_absolute():
        store_path = base / store_path
    store = FeatureStore(store_path)
    alignment = store.check_alignment()
    if not alignment["ok"]:
        raise RuntimeError(f"feature store alignment check failed: {alignment}")
    if cfg.layer not in store.layer_names:
        raise KeyError(f"layer {cfg.layer!r} not in store {store.layer_names} ({cfg.model})")
    if cfg.representation not in store.representations:
        raise KeyError(f"representation {cfg.representation!r} not in store {store.representations} ({cfg.model})")
    probe_cfg = RidgeProbeConfig(alphas=tuple(cfg.alphas))
    print(
        f"[abo_backbone] model={cfg.model} layer={cfg.layer} rep={cfg.representation} "
        f"valid={len(valid)} cats={valid['product_type'].nunique()}",
        flush=True,
    )

    frames: List["pd.DataFrame"] = []
    fold_alphas: Dict[str, float] = {}

    splits = {name: valid[valid["split"] == name].reset_index(drop=True) for name in ("train", "val", "test")}
    fitted = fit_ridge_probe(
        _features(store, splits["train"], shim),
        splits["train"][cfg.label_column].to_numpy(dtype=np.float64),
        _features(store, splits["val"], shim),
        splits["val"][cfg.label_column].to_numpy(dtype=np.float64),
        cfg=probe_cfg,
    )
    in_dom_pred = fitted.predict(_features(store, splits["test"], shim)).astype(np.float64)
    in_dom_const = float(np.mean(splits["train"][cfg.label_column].to_numpy(dtype=np.float64)))
    frames.append(
        _fold_rows(
            splits["test"], in_dom_pred, in_dom_const, "in_domain_test", "random_split",
            float(fitted.hyperparameter), data_root,
        )
    )
    fold_alphas["in_domain_test"] = float(fitted.hyperparameter)
    print(
        f"[in_domain] n_train/val/test={len(splits['train'])}/{len(splits['val'])}/{len(splits['test'])} "
        f"alpha={fitted.hyperparameter:g} val_MAE={fitted.val_metrics['mae_log2']:.4f}",
        flush=True,
    )

    counts = valid["product_type"].value_counts()
    held_values = tuple(sorted(counts[counts >= cfg.min_heldout_class_size].index))
    print(f"[loco] {len(held_values)} held-out categories", flush=True)
    for held in held_values:
        in_dom = valid[valid["product_type"] != held]
        test = valid[valid["product_type"] == held]
        buckets = in_dom[cfg.group_column].map(split_bucket)
        train = in_dom[buckets < cfg.heldout_train_bucket_max]
        val = in_dom[buckets >= cfg.heldout_train_bucket_max]
        fold = fit_ridge_probe(
            _features(store, train, shim),
            train[cfg.label_column].to_numpy(dtype=np.float64),
            _features(store, val, shim),
            val[cfg.label_column].to_numpy(dtype=np.float64),
            cfg=probe_cfg,
        )
        pred = fold.predict(_features(store, test, shim)).astype(np.float64)
        const = float(np.mean(train[cfg.label_column].to_numpy(dtype=np.float64)))
        condition = f"loco_heldout_{held}"
        frames.append(_fold_rows(test, pred, const, "loco", condition, float(fold.hyperparameter), data_root))
        fold_alphas[condition] = float(fold.hyperparameter)

    table = pd.concat(frames, ignore_index=True)
    const_pred = table.pop("_const_pred_log2").to_numpy(dtype=np.float64)
    table["model"] = cfg.model
    table = table[list(BACKBONE_PREDICTION_COLUMNS)]
    table.to_parquet(out / "predictions_per_image.parquet", index=False)
    table.to_csv(out / "predictions_per_image.csv", index=False)

    pooled_rows: List[Dict[str, Any]] = []
    for protocol in ("in_domain_test", "loco"):
        mask = (table["protocol"] == protocol).to_numpy()
        rec: Dict[str, Any] = {"protocol": protocol}
        rec.update(
            summarize_group(
                table.loc[mask, "gt_log2"].to_numpy(dtype=np.float64),
                table.loc[mask, "pred_log2"].to_numpy(dtype=np.float64),
                const_pred[mask],
            )
        )
        rec["n_categories"] = int(table.loc[mask, "product_type"].nunique())
        rec["n_folds"] = int(table.loc[mask, "condition"].nunique())
        rec["layer"] = cfg.layer
        rec["representation"] = cfg.representation
        rec["model"] = cfg.model
        pooled_rows.append(rec)
    pooled = pd.DataFrame(pooled_rows)
    pooled.to_csv(out / "metrics_pooled.csv", index=False)

    cat_rows: List[Dict[str, Any]] = []
    for protocol in ("in_domain_test", "loco"):
        sub_mask = (table["protocol"] == protocol).to_numpy()
        sub = table.loc[sub_mask]
        sub_const = const_pred[sub_mask]
        for product_type, idx in sub.groupby("product_type").indices.items():
            stats = summarize_group(
                sub.iloc[idx]["gt_log2"].to_numpy(dtype=np.float64),
                sub.iloc[idx]["pred_log2"].to_numpy(dtype=np.float64),
                sub_const[idx],
            )
            alphas = sorted(set(sub.iloc[idx]["fold_alpha"].tolist()))
            cat_rows.append(
                {
                    "protocol": protocol,
                    "product_type": str(product_type),
                    "n": stats["n"],
                    "mae_log2": stats["mae_log2"],
                    "median_factor": stats["median_factor"],
                    "within2x": stats["within2x"],
                    "within4x": stats["within4x"],
                    "bias": stats["bias"],
                    "spearman": stats["spearman"],
                    "r2": stats["r2"],
                    "const_mae_log2": stats["const_mae_log2"],
                    "alpha": float(alphas[0]) if len(alphas) == 1 else float("nan"),
                }
            )
    per_cat = pd.DataFrame(cat_rows)[list(PER_CATEGORY_COLUMNS)].sort_values(
        ["protocol", "product_type"], kind="stable"
    )
    per_cat.to_csv(out / "metrics_per_category.csv", index=False)

    summary = {
        "model": cfg.model,
        "store_path": str(store_path),
        "layer": cfg.layer,
        "representation": cfg.representation,
        "n_rows": int(len(table)),
        "n_in_domain": int((table["protocol"] == "in_domain_test").sum()),
        "n_loco": int((table["protocol"] == "loco").sum()),
        "fold_alphas": fold_alphas,
        "pooled": pooled_rows,
        "out_dir": str(out),
    }
    (out / "run_summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    return summary
