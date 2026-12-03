"""ABO exact-mass read-out with a two-hidden-layer MLP head (frozen features).

Same manifest, split, features, and metrics as
:mod:`mass_probe.experiments.abo_exact_mass` / ``abo_backbone_comparison`` -- the
*only* thing that changes is the read-out: instead of ridge, a PyTorch MLP head
(:func:`mass_probe.probes.mlp_head.fit_mlp_head`) whose ``(hidden_dim, dropout,
weight_decay)`` combo is chosen on validation ``MAE_log2`` only, three seeds per
combo, test = the selected combo's 3-seed ensemble prediction.

Plan: ``plans/abo_mass_mlp_head_plan.txt`` sections 1-2.

Reused unchanged (imported, never re-implemented) from ``abo_exact_mass`` so that
metric identities with the ridge baseline hold exactly:
``PREDICTION_COLUMNS``, ``PER_CATEGORY_COLUMNS``, ``_features``, ``_fold_rows``,
``summarize_group``.  Split maths (``split_bucket``, the 90-bucket LOCO train/val
partition) mirrors ``abo_backbone_comparison`` bit-for-bit.

Only existing manifests / feature stores are read; only new files are written,
under ``results/abo_mass_mlp_head/<model>/``.
"""

from __future__ import annotations

import json
import os
import pickle
import time
from dataclasses import dataclass, field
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
from mass_probe.probes.mlp_head import MlpHeadConfig, fit_mlp_head

if TYPE_CHECKING:
    import pandas as pd

__all__ = [
    "ALL_CONFIG_PREDICTION_COLUMNS",
    "MLP_PREDICTION_COLUMNS",
    "AboMlpHeadConfig",
    "linear_combos",
    "mlp_combos",
    "run_abo_mlp_head",
]

MLP_PREDICTION_COLUMNS: Tuple[str, ...] = PREDICTION_COLUMNS + ("head", "h", "p", "wd", "seed_mode")
ALL_CONFIG_PREDICTION_COLUMNS: Tuple[str, ...] = MLP_PREDICTION_COLUMNS + ("variant",)


@dataclass
class AboMlpHeadConfig:
    """One ``(model, store, layer)`` MLP-head run of the frozen protocol."""

    model: str
    store_path: str
    layer: str
    representation: str = "target_mask"
    manifest_path: str = "data/manifests/abo_mass136.parquet"
    data_root: str = "/legacy_project_root/data/ABO_derived/mass136_dataset"
    label_column: str = "target_log2_mass"
    group_column: str = "group_key"
    heldout_train_bucket_max: int = 90
    min_heldout_class_size: int = 15
    hidden_dims: Tuple[int, ...] = (256, 1024)
    dropouts: Tuple[float, ...] = (0.0, 0.3)
    weight_decays: Tuple[float, ...] = (1.0e-4, 1.0e-2)
    seeds: Tuple[int, ...] = (0, 1, 2)
    learning_rate: float = 1.0e-3
    min_learning_rate: float = 1.0e-5
    batch_size: int = 128
    max_epochs: int = 300
    early_stopping_patience: int = 30
    grad_clip: float = 1.0
    device: str = "cpu"
    run_linear: bool = True
    run_mse_appendix: bool = True
    smoke: bool = False
    smoke_hidden_dims: Tuple[int, ...] = (256,)
    smoke_loco_folds: int = 0


class _RunCfgShim:
    """Adapter so the imported ``abo_exact_mass._features`` works with this config."""

    def __init__(self, layer: str, representation: str, label_column: str) -> None:
        self.layer = layer
        self.representation = representation
        self.label_column = label_column


def mlp_combos(cfg: AboMlpHeadConfig) -> List[Tuple[int, float, float]]:
    """All ``(hidden_dim, dropout, weight_decay)`` combos in canonical order."""
    hidden = cfg.smoke_hidden_dims if cfg.smoke else cfg.hidden_dims
    return [(int(h), float(p), float(wd)) for h in hidden for p in cfg.dropouts for wd in cfg.weight_decays]


def linear_combos(cfg: AboMlpHeadConfig) -> List[Tuple[int, float, float]]:
    """Linear-head candidates: ``h=0``, dropout irrelevant, wd swept."""
    return [(0, 0.0, float(wd)) for wd in cfg.weight_decays]


def _head_cfg(cfg: AboMlpHeadConfig, h: int, p: float, wd: float, loss: str = "l1") -> MlpHeadConfig:
    return MlpHeadConfig(
        hidden_dim=int(h),
        dropout=float(p),
        weight_decay=float(wd),
        learning_rate=cfg.learning_rate,
        min_learning_rate=cfg.min_learning_rate,
        batch_size=cfg.batch_size,
        max_epochs=cfg.max_epochs,
        early_stopping_patience=cfg.early_stopping_patience,
        loss=loss,
        grad_clip=cfg.grad_clip,
        activation="gelu",
        device=cfg.device,
        standardize=False,
    )


@dataclass
class _Fold:
    protocol: str
    condition: str
    train_pos: np.ndarray
    val_pos: np.ndarray
    test_pos: np.ndarray


def _build_folds(valid: "pd.DataFrame", cfg: AboMlpHeadConfig) -> Tuple[List[_Fold], Tuple[str, ...]]:
    """In-domain hash split + LOCO folds, positions into ``valid`` (== X_all rows)."""
    split = valid["split"].to_numpy()
    folds: List[_Fold] = [
        _Fold(
            "in_domain_test",
            "random_split",
            np.where(split == "train")[0],
            np.where(split == "val")[0],
            np.where(split == "test")[0],
        )
    ]
    counts = valid["product_type"].value_counts()
    held_values = tuple(sorted(counts[counts >= cfg.min_heldout_class_size].index))
    if cfg.smoke and cfg.smoke_loco_folds > 0:
        held_values = held_values[: cfg.smoke_loco_folds]
    elif cfg.smoke:
        held_values = ()
    product_type = valid["product_type"].to_numpy()
    buckets = valid[cfg.group_column].map(split_bucket).to_numpy()
    for held in held_values:
        test_mask = product_type == held
        in_mask = ~test_mask
        train_mask = in_mask & (buckets < cfg.heldout_train_bucket_max)
        val_mask = in_mask & (buckets >= cfg.heldout_train_bucket_max)
        folds.append(
            _Fold(
                "loco",
                f"loco_heldout_{held}",
                np.where(train_mask)[0],
                np.where(val_mask)[0],
                np.where(test_mask)[0],
            )
        )
    return folds, held_values


@dataclass
class _ComboResult:
    head: str
    h: int
    p: float
    wd: float
    val_maes: List[float] = field(default_factory=list)
    best_epochs: List[int] = field(default_factory=list)
    seed_preds: List[np.ndarray] = field(default_factory=list)
    curves: List[List[Dict[str, Any]]] = field(default_factory=list)

    @property
    def val_mae_mean(self) -> float:
        return float(np.mean(self.val_maes))

    @property
    def val_mae_std(self) -> float:
        return float(np.std(self.val_maes, ddof=1)) if len(self.val_maes) > 1 else 0.0

    @property
    def ensemble_pred(self) -> np.ndarray:
        return np.mean(np.stack(self.seed_preds, axis=0), axis=0)


def _select_best_index(results: List["_ComboResult"]) -> int:
    """Index of the combo with the lowest seed-averaged validation MAE_log2.

    This is the *only* selection rule and it reads validation scores only -- no
    test quantity is available here, which is how plan 13.4 ("test never selects
    a hyper-parameter") is enforced structurally.  ``np.argmin`` returns the
    first minimum, so ties break toward the earlier (smaller-h, then smaller-p,
    then smaller-wd) combo in the canonical grid order.
    """
    if not results:
        raise ValueError("no combos to select from")
    val_means = np.array([r.val_mae_mean for r in results], dtype=np.float64)
    return int(np.argmin(val_means))


def _train_combo(
    head: str,
    h: int,
    p: float,
    wd: float,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    cfg: AboMlpHeadConfig,
    loss: str = "l1",
) -> _ComboResult:
    result = _ComboResult(head=head, h=h, p=p, wd=wd)
    head_cfg = _head_cfg(cfg, h, p, wd, loss=loss)
    for seed in cfg.seeds:
        fitted = fit_mlp_head(x_train, y_train, x_val, y_val, cfg=head_cfg, seed=int(seed))
        result.val_maes.append(float(fitted.extra["best_val_mae_log2"]))
        result.best_epochs.append(int(fitted.hyperparameter))
        result.seed_preds.append(fitted.predict(x_test).astype(np.float64))
        result.curves.append(fitted.val_curve)
    return result


def _variant_rows(
    test_frame: "pd.DataFrame",
    pred_log2: np.ndarray,
    const: float,
    protocol: str,
    condition: str,
    data_root: Path,
    head: str,
    h: int,
    p: float,
    wd: float,
    seed_mode: str,
    variant: Optional[str] = None,
) -> Tuple["pd.DataFrame", np.ndarray]:
    """21 exact-mass columns (via the reused ``_fold_rows``) + identity columns."""
    df = _fold_rows(test_frame, pred_log2, const, protocol, condition, float("nan"), data_root)
    const_arr = df.pop("_const_pred_log2").to_numpy(dtype=np.float64)
    df = df[list(PREDICTION_COLUMNS)].copy()
    df["head"] = head
    df["h"] = int(h)
    df["p"] = float(p)
    df["wd"] = float(wd)
    df["seed_mode"] = seed_mode
    if variant is not None:
        df["variant"] = variant
    return df, const_arr


def _process_fold(
    fold: "_Fold",
    valid: "pd.DataFrame",
    x_all: np.ndarray,
    y_all: np.ndarray,
    cfg: AboMlpHeadConfig,
    combos: List[Tuple[int, float, float]],
    lin_combos: List[Tuple[int, float, float]],
    data_root: Path,
    out: Path,
) -> Dict[str, Any]:
    """Train every head on one fold and return its full contribution bundle.

    The body is the original inline fold loop, unchanged, writing into local
    accumulators that the caller merges into the run-level lists.  Folds are
    independent (each fit reseeds torch, uses a local numpy RNG and fits its own
    train-only StandardScaler), so caching this bundle to disk and replaying it
    on resume gives byte-identical assembled tables.
    """
    import pandas as pd
    from sklearn.preprocessing import StandardScaler

    best_frames: List["pd.DataFrame"] = []
    best_const: List[np.ndarray] = []
    best_seed_frames: List["pd.DataFrame"] = []
    allcfg_frames: List["pd.DataFrame"] = []
    allcfg_const: Dict[str, List[Tuple[np.ndarray, np.ndarray]]] = {}
    hyper_rows: List[Dict[str, Any]] = []
    selection_rows: List[Dict[str, Any]] = []
    perseed_best: Dict[str, List["pd.DataFrame"]] = {"mlp_best": [], "linear_best": []}

    t_fold = time.time()
    test_frame = valid.iloc[fold.test_pos].reset_index(drop=True)
    scaler = StandardScaler().fit(x_all[fold.train_pos])
    x_tr = scaler.transform(x_all[fold.train_pos]).astype(np.float32)
    x_va = scaler.transform(x_all[fold.val_pos]).astype(np.float32)
    x_te = scaler.transform(x_all[fold.test_pos]).astype(np.float32)
    y_tr = y_all[fold.train_pos]
    y_va = y_all[fold.val_pos]
    const = float(np.mean(y_tr))

    results: List[_ComboResult] = []
    for h, p, wd in combos:
        res = _train_combo("mlp", h, p, wd, x_tr, y_tr, x_va, y_va, x_te, cfg, loss="l1")
        results.append(res)
        hyper_rows.append(
            {
                "model": cfg.model,
                "protocol": fold.protocol,
                "condition": fold.condition,
                "head": "mlp",
                "h": h,
                "p": p,
                "wd": wd,
                "val_mae_log2_mean": res.val_mae_mean,
                "val_mae_log2_std": res.val_mae_std,
                "best_epoch_mean": float(np.mean(res.best_epochs)),
                "selected": False,
            }
        )

    best_idx = _select_best_index(results)
    best = results[best_idx]
    for j, res in enumerate(results):
        if j == best_idx:
            hyper_rows[-len(combos) + j]["selected"] = True
    selection_rows.append(
        {
            "model": cfg.model,
            "protocol": fold.protocol,
            "condition": fold.condition,
            "head": "mlp",
            "h": best.h,
            "p": best.p,
            "wd": best.wd,
            "val_mae_log2": best.val_mae_mean,
        }
    )

    df_ens, c_ens = _variant_rows(
        test_frame,
        best.ensemble_pred,
        const,
        fold.protocol,
        fold.condition,
        data_root,
        "mlp",
        best.h,
        best.p,
        best.wd,
        "ensemble",
    )
    best_frames.append(df_ens)
    best_const.append(c_ens)
    for s_i, seed in enumerate(cfg.seeds):
        df_s, _ = _variant_rows(
            test_frame,
            best.seed_preds[s_i],
            const,
            fold.protocol,
            fold.condition,
            data_root,
            "mlp",
            best.h,
            best.p,
            best.wd,
            f"seed{seed}",
        )
        best_seed_frames.append(df_s)
    for s_i, seed in enumerate(cfg.seeds):
        df_ps, _ = _variant_rows(
            test_frame,
            best.seed_preds[s_i],
            const,
            fold.protocol,
            fold.condition,
            data_root,
            "mlp",
            best.h,
            best.p,
            best.wd,
            f"seed{seed}",
            variant="mlp_best",
        )
        perseed_best["mlp_best"].append(df_ps)

    for res in results:
        variant = f"mlp_h{res.h}_p{res.p}_wd{res.wd}"
        df_v, c_v = _variant_rows(
            test_frame,
            res.ensemble_pred,
            const,
            fold.protocol,
            fold.condition,
            data_root,
            "mlp",
            res.h,
            res.p,
            res.wd,
            "ensemble",
            variant=variant,
        )
        allcfg_frames.append(df_v)
        allcfg_const.setdefault(variant, []).append((df_v["gt_log2"].to_numpy(np.float64), c_v))

    if cfg.run_linear:
        lin_results: List[_ComboResult] = []
        for h, p, wd in lin_combos:
            res = _train_combo("linear", h, p, wd, x_tr, y_tr, x_va, y_va, x_te, cfg, loss="l1")
            lin_results.append(res)
            hyper_rows.append(
                {
                    "model": cfg.model,
                    "protocol": fold.protocol,
                    "condition": fold.condition,
                    "head": "linear",
                    "h": h,
                    "p": p,
                    "wd": wd,
                    "val_mae_log2_mean": res.val_mae_mean,
                    "val_mae_log2_std": res.val_mae_std,
                    "best_epoch_mean": float(np.mean(res.best_epochs)),
                    "selected": False,
                }
            )
        lin_best_idx = _select_best_index(lin_results)
        lin_best = lin_results[lin_best_idx]
        for j in range(len(lin_combos)):
            if j == lin_best_idx:
                hyper_rows[-len(lin_combos) + j]["selected"] = True
        selection_rows.append(
            {
                "model": cfg.model,
                "protocol": fold.protocol,
                "condition": fold.condition,
                "head": "linear",
                "h": lin_best.h,
                "p": lin_best.p,
                "wd": lin_best.wd,
                "val_mae_log2": lin_best.val_mae_mean,
            }
        )
        for res in lin_results:
            variant = f"linear_wd{res.wd}"
            df_v, c_v = _variant_rows(
                test_frame,
                res.ensemble_pred,
                const,
                fold.protocol,
                fold.condition,
                data_root,
                "linear",
                res.h,
                res.p,
                res.wd,
                "ensemble",
                variant=variant,
            )
            allcfg_frames.append(df_v)
            allcfg_const.setdefault(variant, []).append((df_v["gt_log2"].to_numpy(np.float64), c_v))
        df_lb, c_lb = _variant_rows(
            test_frame,
            lin_best.ensemble_pred,
            const,
            fold.protocol,
            fold.condition,
            data_root,
            "linear",
            lin_best.h,
            lin_best.p,
            lin_best.wd,
            "ensemble",
            variant="linear_best",
        )
        allcfg_frames.append(df_lb)
        allcfg_const.setdefault("linear_best", []).append((df_lb["gt_log2"].to_numpy(np.float64), c_lb))
        for s_i, seed in enumerate(cfg.seeds):
            df_ps, _ = _variant_rows(
                test_frame,
                lin_best.seed_preds[s_i],
                const,
                fold.protocol,
                fold.condition,
                data_root,
                "linear",
                lin_best.h,
                lin_best.p,
                lin_best.wd,
                f"seed{seed}",
                variant="linear_best",
            )
            perseed_best["linear_best"].append(df_ps)

    if cfg.run_mse_appendix:
        res_mse = _train_combo("mlp", best.h, best.p, best.wd, x_tr, y_tr, x_va, y_va, x_te, cfg, loss="mse")
        df_m, c_m = _variant_rows(
            test_frame,
            res_mse.ensemble_pred,
            const,
            fold.protocol,
            fold.condition,
            data_root,
            "mlp",
            best.h,
            best.p,
            best.wd,
            "ensemble",
            variant="mlp_best_mse",
        )
        allcfg_frames.append(df_m)
        allcfg_const.setdefault("mlp_best_mse", []).append((df_m["gt_log2"].to_numpy(np.float64), c_m))

    curve_rows: List[Dict[str, Any]] = []
    for res in results + (lin_results if cfg.run_linear else []):
        for s_i, seed in enumerate(cfg.seeds):
            for entry in res.curves[s_i]:
                curve_rows.append(
                    {
                        "head": res.head,
                        "h": res.h,
                        "p": res.p,
                        "wd": res.wd,
                        "seed": int(seed),
                        **entry,
                    }
                )
    pd.DataFrame(curve_rows).to_csv(out / "val_curves" / f"{fold.protocol}__{fold.condition}.csv", index=False)
    print(
        f"  [{fold.protocol}] {fold.condition:<28s} n_te={len(fold.test_pos):<4d} "
        f"best=h{best.h}/p{best.p}/wd{best.wd} val_MAE={best.val_mae_mean:.4f} "
        f"({time.time() - t_fold:.1f}s)",
        flush=True,
    )

    return {
        "best_frames": best_frames,
        "best_const": best_const,
        "best_seed_frames": best_seed_frames,
        "allcfg_frames": allcfg_frames,
        "allcfg_const": allcfg_const,
        "hyper_rows": hyper_rows,
        "selection_rows": selection_rows,
        "perseed_best": perseed_best,
    }


def run_abo_mlp_head(
    cfg: AboMlpHeadConfig,
    root: Optional[Path] = None,
    out_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Run in-domain + LOCO MLP-head read-out for one model and dump every table."""
    import pandas as pd

    from mass_probe.config import repo_root

    t_start = time.time()
    base = Path(root) if root is not None else repo_root()
    out = Path(out_dir) if out_dir is not None else base / "results/abo_mass_mlp_head" / cfg.model
    if not out.is_absolute():
        out = base / out
    out.mkdir(parents=True, exist_ok=True)
    (out / "val_curves").mkdir(parents=True, exist_ok=True)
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

    x_all = _features(store, valid, shim).astype(np.float32)
    y_all = valid[cfg.label_column].to_numpy(dtype=np.float64)
    print(
        f"[abo_mlp_head] model={cfg.model} layer={cfg.layer} rep={cfg.representation} "
        f"valid={len(valid)} cats={valid['product_type'].nunique()} D={x_all.shape[1]} device={cfg.device}",
        flush=True,
    )

    folds, held_values = _build_folds(valid, cfg)
    combos = mlp_combos(cfg)
    lin_combos = linear_combos(cfg) if cfg.run_linear else []

    best_frames: List["pd.DataFrame"] = []
    best_const: List[np.ndarray] = []
    best_seed_frames: List["pd.DataFrame"] = []
    allcfg_frames: List["pd.DataFrame"] = []
    allcfg_const: Dict[str, List[Tuple[np.ndarray, np.ndarray]]] = {}
    hyper_rows: List[Dict[str, Any]] = []
    selection_rows: List[Dict[str, Any]] = []
    perseed_best: Dict[str, List["pd.DataFrame"]] = {"mlp_best": [], "linear_best": []}

    fold_dir = out / "folds"
    fold_dir.mkdir(parents=True, exist_ok=True)
    for fold in folds:
        cache = fold_dir / f"{fold.protocol}__{fold.condition}.pkl"
        if cache.is_file():
            with open(cache, "rb") as fh:
                bundle = pickle.load(fh)
            print(f"  [resume] {fold.protocol}/{fold.condition} loaded from cache", flush=True)
        else:
            bundle = _process_fold(fold, valid, x_all, y_all, cfg, combos, lin_combos, data_root, out)
            tmp = fold_dir / f"{fold.protocol}__{fold.condition}.pkl.tmp"
            with open(tmp, "wb") as fh:
                pickle.dump(bundle, fh, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp, cache)
        best_frames.extend(bundle["best_frames"])
        best_const.extend(bundle["best_const"])
        best_seed_frames.extend(bundle["best_seed_frames"])
        allcfg_frames.extend(bundle["allcfg_frames"])
        for variant, entries in bundle["allcfg_const"].items():
            allcfg_const.setdefault(variant, []).extend(entries)
        hyper_rows.extend(bundle["hyper_rows"])
        selection_rows.extend(bundle["selection_rows"])
        perseed_best["mlp_best"].extend(bundle["perseed_best"]["mlp_best"])
        perseed_best["linear_best"].extend(bundle["perseed_best"]["linear_best"])

    pred_best = pd.concat(best_frames + best_seed_frames, ignore_index=True)
    pred_best = pred_best[list(MLP_PREDICTION_COLUMNS)]
    pred_best.to_parquet(out / "predictions_per_image.parquet", index=False)
    pred_best.to_csv(out / "predictions_per_image.csv", index=False)
    ensemble_best = pd.concat(best_frames, ignore_index=True)
    const_best = np.concatenate(best_const)

    pred_all = pd.concat(allcfg_frames, ignore_index=True)
    pred_all = pred_all[list(ALL_CONFIG_PREDICTION_COLUMNS)]
    pred_all.to_parquet(out / "predictions_all_configs.parquet", index=False)

    def _pooled_for(frame: "pd.DataFrame", const_arr: np.ndarray, variant: str) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        for protocol in ("in_domain_test", "loco"):
            mask = (frame["protocol"] == protocol).to_numpy()
            if not mask.any():
                continue
            stats = summarize_group(
                frame.loc[mask, "gt_log2"].to_numpy(np.float64),
                frame.loc[mask, "pred_log2"].to_numpy(np.float64),
                const_arr[mask],
            )
            rows.append(
                {
                    "model": cfg.model,
                    "variant": variant,
                    "protocol": protocol,
                    "n": stats["n"],
                    "n_categories": int(frame.loc[mask, "product_type"].nunique()),
                    "n_folds": int(frame.loc[mask, "condition"].nunique()),
                    "mae_log2": stats["mae_log2"],
                    "median_abs_err_log2": stats["median_abs_err_log2"],
                    "median_factor": stats["median_factor"],
                    "within2x": stats["within2x"],
                    "within4x": stats["within4x"],
                    "bias": stats["bias"],
                    "spearman": stats["spearman"],
                    "r2": stats["r2"],
                    "mae_kg": stats["mae_kg"],
                    "const_mae_log2": stats["const_mae_log2"],
                    "layer": cfg.layer,
                    "representation": cfg.representation,
                }
            )
        return rows

    pooled_rows: List[Dict[str, Any]] = list(_pooled_for(ensemble_best, const_best, "mlp_best"))
    for variant in sorted(allcfg_const.keys()):
        sub = pred_all[pred_all["variant"] == variant].reset_index(drop=True)
        const_arr = np.concatenate([c for (_gt, c) in allcfg_const[variant]])
        pooled_rows.extend(_pooled_for(sub, const_arr, variant))

    seed_stats: Dict[Tuple[str, str], Dict[str, float]] = {}
    for variant, frames in perseed_best.items():
        if not frames:
            continue
        cat = pd.concat(frames, ignore_index=True)
        for protocol in ("in_domain_test", "loco"):
            sub = cat[cat["protocol"] == protocol]
            if sub.empty:
                continue
            maes, w2 = [], []
            for seed in cfg.seeds:
                ss = sub[sub["seed_mode"] == f"seed{seed}"]
                maes.append(float(np.mean(ss["abs_err_log2"].to_numpy(np.float64))))
                w2.append(float(np.mean(ss["within2x"].to_numpy(np.float64))))
            seed_stats[(variant, protocol)] = {
                "mae_log2_seed_mean": float(np.mean(maes)),
                "mae_log2_seed_std": float(np.std(maes, ddof=1)) if len(maes) > 1 else 0.0,
                "within2x_seed_mean": float(np.mean(w2)),
                "within2x_seed_std": float(np.std(w2, ddof=1)) if len(w2) > 1 else 0.0,
            }
    for row in pooled_rows:
        key = (row["variant"], row["protocol"])
        extra = seed_stats.get(key, {})
        row["mae_log2_seed_mean"] = extra.get("mae_log2_seed_mean", float("nan"))
        row["mae_log2_seed_std"] = extra.get("mae_log2_seed_std", float("nan"))
        row["within2x_seed_mean"] = extra.get("within2x_seed_mean", float("nan"))
        row["within2x_seed_std"] = extra.get("within2x_seed_std", float("nan"))

    pooled = pd.DataFrame(pooled_rows)
    pooled.to_csv(out / "metrics_pooled.csv", index=False)

    cat_rows: List[Dict[str, Any]] = []
    for protocol in ("in_domain_test", "loco"):
        sub_mask = (ensemble_best["protocol"] == protocol).to_numpy()
        sub = ensemble_best.loc[sub_mask]
        sub_const = const_best[sub_mask]
        for product_type, idx in sub.groupby("product_type").indices.items():
            stats = summarize_group(
                sub.iloc[idx]["gt_log2"].to_numpy(np.float64),
                sub.iloc[idx]["pred_log2"].to_numpy(np.float64),
                sub_const[idx],
            )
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
                    "alpha": float("nan"),
                }
            )
    per_cat = pd.DataFrame(cat_rows)[list(PER_CATEGORY_COLUMNS)].sort_values(
        ["protocol", "product_type"], kind="stable"
    )
    per_cat.to_csv(out / "metrics_per_category.csv", index=False)

    pd.DataFrame(hyper_rows).to_csv(out / "hyperparam_per_fold.csv", index=False)
    pd.DataFrame(selection_rows).to_csv(out / "selected_per_fold.csv", index=False)

    elapsed = time.time() - t_start
    summary = {
        "model": cfg.model,
        "store_path": str(store_path),
        "layer": cfg.layer,
        "representation": cfg.representation,
        "device": cfg.device,
        "n_valid": int(len(valid)),
        "n_folds": len(folds),
        "n_loco_folds": len(held_values),
        "combos": [{"h": h, "p": p, "wd": wd} for (h, p, wd) in combos],
        "seeds": list(cfg.seeds),
        "elapsed_sec": elapsed,
        "pooled": pooled_rows,
        "selected_combo_distribution": _selection_distribution(selection_rows),
        "out_dir": str(out),
    }
    (out / "run_summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    print(f"[abo_mlp_head] done model={cfg.model} in {elapsed / 60:.1f} min -> {out}", flush=True)
    return summary


def _selection_distribution(selection_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Count how often each combo was selected, split by head and protocol."""
    dist: Dict[str, Dict[str, int]] = {}
    for row in selection_rows:
        head = row["head"]
        proto = row["protocol"]
        key = f"{head}|{proto}"
        combo = f"h{row['h']}_p{row['p']}_wd{row['wd']}"
        dist.setdefault(key, {})
        dist[key][combo] = dist[key].get(combo, 0) + 1
    return dist
