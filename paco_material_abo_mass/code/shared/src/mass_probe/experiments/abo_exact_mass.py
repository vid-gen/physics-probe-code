"""ABO exact-mass (kg) re-run with per-image numbers on disk.

Re-runs the 2026-09-01 ABO mass136 exact-mass linear read-out under **exactly**
the ``abo_sanity`` protocol (see ``plans/abo_exact_mass_rerun_plan.txt`` sections 2-3)
and writes, for every single test image, the ground-truth kg, the estimated kg
and the multiplicative error -- instead of only aggregate R^2.

Two protocols are produced:

``in_domain_test``
    The manifest's own hash split (train / val / test); product categories
    overlap between train and test.

``loco``
    Leave-one-category-out: every product type with >= ``min_heldout_class_size``
    samples (49 of them) is held out whole as the test set, while the remaining
    49 categories are split train / val by ``split_bucket(group_key)``
    (``< 90`` train, ``>= 90`` val).  Train and test object categories are
    disjoint, so this is the generalization number.

Nothing here re-selects the layer: the plan fixes ViT-L/16 ``L24`` /
``target_mask``, which is what the 2026-09-01 validation layer selection produced.  The probe
is :func:`mass_probe.probes.ridge.fit_ridge_probe` (StandardScaler fitted on
train only, ``alpha`` chosen on validation ``MAE_log2`` only, test evaluated
once).  This module only reads the existing manifest / feature store and only
writes new files under its own output directory.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import numpy as np

from mass_probe.data.abo_manifest import load_manifest, split_bucket
from mass_probe.evaluation.metrics import r2_score_raw, spearman_rho
from mass_probe.features.feature_store import FeatureStore
from mass_probe.probes.ridge import DEFAULT_RIDGE_ALPHAS, RidgeProbeConfig, fit_ridge_probe

if TYPE_CHECKING:
    import pandas as pd

__all__ = [
    "PREDICTION_COLUMNS",
    "AboExactMassConfig",
    "per_image_metrics",
    "run_abo_exact_mass",
    "summarize_group",
]

PREDICTION_COLUMNS: Tuple[str, ...] = (
    "protocol",
    "condition",
    "fold_alpha",
    "row_id",
    "image_id",
    "item_id",
    "product_type",
    "num_instances",
    "rgb_path_abs",
    "mask_path_abs",
    "gt_mass_kg",
    "pred_mass_kg",
    "gt_log2",
    "pred_log2",
    "err_log2",
    "abs_err_log2",
    "factor",
    "ratio_pred_over_gt",
    "abs_err_kg",
    "within2x",
    "within4x",
)

PER_CATEGORY_COLUMNS: Tuple[str, ...] = (
    "protocol",
    "product_type",
    "n",
    "mae_log2",
    "median_factor",
    "within2x",
    "within4x",
    "bias",
    "spearman",
    "r2",
    "const_mae_log2",
    "alpha",
)


@dataclass
class AboExactMassConfig:
    """Frozen protocol of the re-run (identical to ``abo_sanity`` where they overlap)."""

    manifest_path: str = "data/manifests/abo_mass136.parquet"
    store_path: str = "features/abo_mass136/dinov3_vitl16"
    data_root: str = "/legacy_project_root/data/ABO_derived/mass136_dataset"
    model: str = "dinov3_vitl16"
    layer: str = "L24"
    representation: str = "target_mask"
    label_column: str = "target_log2_mass"
    group_column: str = "group_key"
    alphas: Tuple[float, ...] = DEFAULT_RIDGE_ALPHAS
    heldout_train_bucket_max: int = 90
    min_heldout_class_size: int = 15
    out_dir: str = "results/abo_exact_mass/abo"
    old_loco_predictions: str = "results/abo_mass136/predictions/40b113cad1ec_run.parquet"
    old_in_domain_predictions: str = "results/abo_mass136/predictions/73334a78436e_run.parquet"


def per_image_metrics(gt_log2: np.ndarray, pred_log2: np.ndarray) -> Dict[str, np.ndarray]:
    """Per-row error quantities: signed log2 error, |error|, factor 2^|err|, kg ratio."""
    gt_log2 = np.asarray(gt_log2, dtype=np.float64)
    pred_log2 = np.asarray(pred_log2, dtype=np.float64)
    err = pred_log2 - gt_log2
    abs_err = np.abs(err)
    gt_kg = np.exp2(gt_log2)
    pred_kg = np.exp2(pred_log2)
    return {
        "gt_mass_kg": gt_kg,
        "pred_mass_kg": pred_kg,
        "err_log2": err,
        "abs_err_log2": abs_err,
        "factor": np.exp2(abs_err),
        "ratio_pred_over_gt": pred_kg / gt_kg,
        "abs_err_kg": np.abs(pred_kg - gt_kg),
        "within2x": abs_err <= 1.0,
        "within4x": abs_err <= 2.0,
    }


def summarize_group(
    gt_log2: np.ndarray,
    pred_log2: np.ndarray,
    const_pred_log2: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Aggregate metrics of plan section 2 for one set of rows.

    ``const_pred_log2`` is the per-row constant-baseline prediction (the mean of
    that row's own training split), so that the pooled LOCO baseline mixes the 49
    fold means correctly rather than using one global mean.
    """
    gt_log2 = np.asarray(gt_log2, dtype=np.float64)
    pred_log2 = np.asarray(pred_log2, dtype=np.float64)
    per = per_image_metrics(gt_log2, pred_log2)
    abs_err = per["abs_err_log2"]
    out: Dict[str, Any] = {
        "n": int(gt_log2.size),
        "mae_log2": float(np.mean(abs_err)),
        "median_abs_err_log2": float(np.median(abs_err)),
        "median_factor": float(np.median(per["factor"])),
        "within2x": float(np.mean(per["within2x"])),
        "within4x": float(np.mean(per["within4x"])),
        "bias": float(np.mean(per["err_log2"])),
        "spearman": spearman_rho(gt_log2, pred_log2),
        "r2": r2_score_raw(gt_log2, pred_log2),
        "mae_kg": float(np.mean(per["abs_err_kg"])),
        "median_abs_err_kg": float(np.median(per["abs_err_kg"])),
    }
    if const_pred_log2 is not None:
        const = np.asarray(const_pred_log2, dtype=np.float64)
        out["const_mae_log2"] = float(np.mean(np.abs(const - gt_log2)))
    else:
        out["const_mae_log2"] = float("nan")
    return out


def _features(store: FeatureStore, frame: "pd.DataFrame", cfg: AboExactMassConfig) -> np.ndarray:
    return store.load(cfg.layer, cfg.representation, frame["row_id"].to_numpy(dtype=np.int64))


def _fold_rows(
    frame: "pd.DataFrame",
    pred_log2: np.ndarray,
    const_pred: float,
    protocol: str,
    condition: str,
    alpha: float,
    data_root: Path,
) -> "pd.DataFrame":
    import pandas as pd

    gt_log2 = frame["target_log2_mass"].to_numpy(dtype=np.float64)
    per = per_image_metrics(gt_log2, pred_log2)
    out = pd.DataFrame(
        {
            "protocol": protocol,
            "condition": condition,
            "fold_alpha": float(alpha),
            "row_id": frame["row_id"].to_numpy(dtype=np.int64),
            "image_id": frame["image_id"].astype(str).to_numpy(),
            "item_id": frame["item_id"].astype(str).to_numpy(),
            "product_type": frame["product_type"].astype(str).to_numpy(),
            "num_instances": frame["num_instances"].to_numpy(dtype=np.int64),
            "rgb_path_abs": [str(data_root / p) for p in frame["rgb_path"]],
            "mask_path_abs": [str(data_root / p) for p in frame["mask_path"]],
            "gt_mass_kg": frame["target_mass_kg"].to_numpy(dtype=np.float64),
            "pred_mass_kg": per["pred_mass_kg"],
            "gt_log2": gt_log2,
            "pred_log2": np.asarray(pred_log2, dtype=np.float64),
            "err_log2": per["err_log2"],
            "abs_err_log2": per["abs_err_log2"],
            "factor": per["factor"],
            "ratio_pred_over_gt": per["ratio_pred_over_gt"],
            "abs_err_kg": per["abs_err_kg"],
            "within2x": per["within2x"],
            "within4x": per["within4x"],
        }
    )
    out["_const_pred_log2"] = float(const_pred)
    return out


def run_abo_exact_mass(
    cfg: Optional[AboExactMassConfig] = None,
    root: Optional[Path] = None,
    out_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Run both protocols, write every table under ``out_dir`` and return a summary."""
    import pandas as pd

    from mass_probe.config import repo_root

    cfg = cfg or AboExactMassConfig()
    base = Path(root) if root is not None else repo_root()
    out = Path(out_dir) if out_dir is not None else base / cfg.out_dir
    if not out.is_absolute():
        out = base / out
    out.mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    data_root = Path(cfg.data_root)

    manifest = load_manifest(base / cfg.manifest_path)
    valid = manifest[manifest["valid"]].sort_values("row_id", kind="stable").reset_index(drop=True)
    store = FeatureStore(base / cfg.store_path)
    alignment = store.check_alignment()
    if not alignment["ok"]:
        raise RuntimeError(f"feature store alignment check failed: {alignment}")
    probe_cfg = RidgeProbeConfig(alphas=tuple(cfg.alphas))
    print(
        f"[abo_exact_mass] valid rows = {len(valid)}  categories = {valid['product_type'].nunique()}  "
        f"layer = {cfg.layer}  rep = {cfg.representation}",
        flush=True,
    )

    frames: List["pd.DataFrame"] = []
    fold_alphas: Dict[str, float] = {}

    splits = {name: valid[valid["split"] == name].reset_index(drop=True) for name in ("train", "val", "test")}
    fitted = fit_ridge_probe(
        _features(store, splits["train"], cfg),
        splits["train"][cfg.label_column].to_numpy(dtype=np.float64),
        _features(store, splits["val"], cfg),
        splits["val"][cfg.label_column].to_numpy(dtype=np.float64),
        cfg=probe_cfg,
    )
    in_dom_pred = fitted.predict(_features(store, splits["test"], cfg)).astype(np.float64)
    in_dom_const = float(np.mean(splits["train"][cfg.label_column].to_numpy(dtype=np.float64)))
    frames.append(
        _fold_rows(
            splits["test"],
            in_dom_pred,
            in_dom_const,
            "in_domain_test",
            "random_split",
            float(fitted.hyperparameter),
            data_root,
        )
    )
    fold_alphas["in_domain_test"] = float(fitted.hyperparameter)
    print(
        f"[in_domain] n_train/val/test = {len(splits['train'])}/{len(splits['val'])}/{len(splits['test'])} "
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
            _features(store, train, cfg),
            train[cfg.label_column].to_numpy(dtype=np.float64),
            _features(store, val, cfg),
            val[cfg.label_column].to_numpy(dtype=np.float64),
            cfg=probe_cfg,
        )
        pred = fold.predict(_features(store, test, cfg)).astype(np.float64)
        const = float(np.mean(train[cfg.label_column].to_numpy(dtype=np.float64)))
        condition = f"loco_heldout_{held}"
        frames.append(_fold_rows(test, pred, const, "loco", condition, float(fold.hyperparameter), data_root))
        fold_alphas[condition] = float(fold.hyperparameter)
        y_test = test[cfg.label_column].to_numpy(dtype=np.float64)
        mae = float(np.mean(np.abs(pred - y_test)))
        const_mae = float(np.mean(np.abs(const - y_test)))
        print(
            f"    [loco] {held:<32s} n_test={len(test):<4d} alpha={fold.hyperparameter:g} "
            f"MAE_log2={mae:.4f} (const {const_mae:.4f})",
            flush=True,
        )

    table = pd.concat(frames, ignore_index=True)
    const_pred = table.pop("_const_pred_log2").to_numpy(dtype=np.float64)
    table = table[list(PREDICTION_COLUMNS)]
    table.to_parquet(out / "predictions_per_image.parquet", index=False)
    table.to_csv(out / "predictions_per_image.csv", index=False)

    pooled_rows: List[Dict[str, Any]] = []
    for protocol in ("in_domain_test", "loco"):
        mask = (table["protocol"] == protocol).to_numpy()
        rec = {"protocol": protocol}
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

    repro = _reproducibility(base, cfg, table, fold_alphas)
    repro.to_csv(out / "reproducibility_vs_2026-09-01.csv", index=False)

    summary = {
        "n_rows": int(len(table)),
        "n_in_domain": int((table["protocol"] == "in_domain_test").sum()),
        "n_loco": int((table["protocol"] == "loco").sum()),
        "layer": cfg.layer,
        "representation": cfg.representation,
        "fold_alphas": fold_alphas,
        "pooled": pooled_rows,
        "out_dir": str(out),
    }
    (out / "run_summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    return summary


def _reproducibility(
    base: Path, cfg: AboExactMassConfig, table: "pd.DataFrame", fold_alphas: Dict[str, float]
) -> "pd.DataFrame":
    """Compare the new per-row ``pred_log2`` against the 2026-09-01 parquets."""
    import os

    import pandas as pd

    rows: List[Dict[str, Any]] = []
    threads = os.environ.get("OMP_NUM_THREADS", "unset")
    notes = "solver=lsqr (scikit-learn Ridge); iterative LSQR is BLAS-thread sensitive at ~1e-4"

    old_loco = pd.read_parquet(base / cfg.old_loco_predictions)
    old_in = pd.read_parquet(base / cfg.old_in_domain_predictions)
    if "layer" in old_loco.columns:
        old_loco = old_loco[old_loco["layer"] == cfg.layer]
    old_in = old_in[old_in["layer"] == cfg.layer]
    loco_layer_available = not old_loco.empty
    in_layer_available = not old_in.empty
    note_in = notes + (
        ""
        if in_layer_available
        else "; no ViT-L/16 target_mask in-domain prediction at this layer on 2026-09-01 -> n_old=0"
    )
    note_loco = notes + (
        ""
        if loco_layer_available
        else "; no ViT-L/16 target_mask LOCO prediction at this layer on 2026-09-01 "
        "(40b113cad1ec is L24-only; ea21ac675050 is a dinov3_vitb16 M5 run) -> n_old=0"
    )

    for protocol, old in (("in_domain_test", old_in), ("loco", old_loco)):
        new = table[table["protocol"] == protocol]
        merged = new.merge(
            old[["row_id", "y_pred_log2_mass", "condition"]].rename(
                columns={"y_pred_log2_mass": "old_pred_log2", "condition": "old_condition"}
            ),
            on="row_id",
            how="inner",
        )
        delta = np.abs(merged["pred_log2"].to_numpy(np.float64) - merged["old_pred_log2"].to_numpy(np.float64))
        rows.append(
            {
                "scope": f"pooled_{protocol}",
                "n_new": int(len(new)),
                "n_old": int(len(old)),
                "n_matched": int(len(merged)),
                "max_abs_delta_pred_log2": float(np.max(delta)) if delta.size else float("nan"),
                "mean_abs_delta_pred_log2": float(np.mean(delta)) if delta.size else float("nan"),
                "alpha_new": float("nan"),
                "alpha_old": float("nan"),
                "alpha_equal": "",
                "omp_num_threads": threads,
                "notes": note_in if protocol == "in_domain_test" else note_loco,
            }
        )

    details = pd.read_parquet(base / "results/abo_mass136/phase3_metrics/abo_dinov3_vitl16_details.parquet")
    old_m5 = details[details["experiment"] == "M5"].set_index("held_out_value")["alpha"].to_dict()
    old_m1 = details[(details["experiment"] == "M1") & (details["layer"] == cfg.layer)]["alpha"]
    old_alpha_in = float(old_m1.iloc[0]) if len(old_m1) else float("nan")

    new_in = table[table["protocol"] == "in_domain_test"]
    merged_in = new_in.merge(
        old_in[["row_id", "y_pred_log2_mass"]].rename(columns={"y_pred_log2_mass": "old_pred_log2"}), on="row_id"
    )
    d = np.abs(merged_in["pred_log2"].to_numpy(np.float64) - merged_in["old_pred_log2"].to_numpy(np.float64))
    rows.append(
        {
            "scope": "fold_in_domain_test",
            "n_new": int(len(new_in)),
            "n_old": int(len(old_in)),
            "n_matched": int(len(merged_in)),
            "max_abs_delta_pred_log2": float(np.max(d)) if d.size else float("nan"),
            "mean_abs_delta_pred_log2": float(np.mean(d)) if d.size else float("nan"),
            "alpha_new": fold_alphas.get("in_domain_test", float("nan")),
            "alpha_old": old_alpha_in,
            "alpha_equal": str(bool(np.isclose(fold_alphas.get("in_domain_test", np.nan), old_alpha_in))),
            "omp_num_threads": threads,
            "notes": note_in,
        }
    )

    loco = table[table["protocol"] == "loco"]
    for held, group in loco.groupby("product_type"):
        old_fold = old_loco[old_loco["condition"] == f"product_type_heldout_{held}"]
        merged = group.merge(
            old_fold[["row_id", "y_pred_log2_mass"]].rename(columns={"y_pred_log2_mass": "old_pred_log2"}),
            on="row_id",
            how="inner",
        )
        dd = np.abs(merged["pred_log2"].to_numpy(np.float64) - merged["old_pred_log2"].to_numpy(np.float64))
        a_new = fold_alphas.get(f"loco_heldout_{held}", float("nan"))
        a_old = float(old_m5.get(held, float("nan"))) if loco_layer_available else float("nan")
        rows.append(
            {
                "scope": f"fold_{held}",
                "n_new": int(len(group)),
                "n_old": int(len(old_fold)),
                "n_matched": int(len(merged)),
                "max_abs_delta_pred_log2": float(np.max(dd)) if dd.size else float("nan"),
                "mean_abs_delta_pred_log2": float(np.mean(dd)) if dd.size else float("nan"),
                "alpha_new": a_new,
                "alpha_old": a_old,
                "alpha_equal": str(bool(np.isclose(a_new, a_old))) if loco_layer_available else "",
                "omp_num_threads": threads,
                "notes": note_loco,
            }
        )
    return pd.DataFrame(rows)
