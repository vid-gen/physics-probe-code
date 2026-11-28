"""Primary ridge probe, constant baseline and shuffled-label control.

Implements execution plan 8.1 (ridge), 9.1 (constant baseline) and 9.2
(shuffled-label control), and re-exports the plan-14.4/14.5 result writers so a
probe runner needs a single import.

The central design constraint is plan 13.4: **the test set may never influence
any hyper-parameter**.  That is enforced structurally, not by discipline --
:func:`fit_ridge_probe` has no ``X_test``/``y_test`` parameter at all, so there
is no code path by which test labels could reach the ``alpha`` search.  Test
evaluation lives in the separate :func:`evaluate_probe`, which takes an
already-fitted probe and cannot change it.  ``tests/test_no_test_selection.py``
asserts both properties.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

from mass_probe.evaluation.bootstrap import DEFAULT_BOOTSTRAP_REPS, DEFAULT_BOOTSTRAP_SEED, group_bootstrap_ci
from mass_probe.evaluation.metrics import (
    calibration_slope_intercept,
    counterfactual_group_metrics,
    mae_log2,
    r2_score_raw,
    regression_metrics,
    rmse_log2,
    spearman_rho,
)
from mass_probe.evaluation.tables import (
    METRICS_COLUMNS,
    PREDICTION_COLUMNS,
    append_metrics_csv,
    save_predictions_parquet,
)
from mass_probe.probes.base import FittedProbe, as_float32, select_hyperparameter

__all__ = [
    "DEFAULT_RIDGE_ALPHAS",
    "DEFAULT_SHUFFLE_SEED",
    "METRICS_COLUMNS",
    "PREDICTION_COLUMNS",
    "RidgeProbeConfig",
    "ShuffledControlResult",
    "append_metrics_csv",
    "constant_baseline",
    "evaluate_probe",
    "fit_ridge_probe",
    "save_predictions_parquet",
    "shuffle_labels_by_group",
    "shuffled_label_control",
    "summarize_distribution",
]

ArrayLike = Union[Sequence[float], np.ndarray]

DEFAULT_RIDGE_ALPHAS: Tuple[float, ...] = (
    1.0e-6,
    1.0e-5,
    1.0e-4,
    1.0e-3,
    1.0e-2,
    1.0e-1,
    1.0,
    1.0e1,
    1.0e2,
    1.0e3,
    1.0e4,
    1.0e5,
    1.0e6,
)

DEFAULT_SHUFFLE_SEED = 20260830


@dataclass(frozen=True)
class RidgeProbeConfig:
    """Ridge probe hyper-parameters (plan 8.1).

    ``alphas`` is searched on the validation split only.  The labels are raw
    ``log2`` mass -- deliberately **not** z-scored, so that ``MAE_log2`` keeps
    its physical "typical factor of 2^MAE" reading (plan 8.1).
    """

    alphas: Tuple[float, ...] = DEFAULT_RIDGE_ALPHAS
    solver: str = "lsqr"
    fit_intercept: bool = True
    rel_tol: float = 1e-12
    with_mean: bool = True
    with_std: bool = True
    random_state: Optional[int] = None

    def __post_init__(self) -> None:
        if len(self.alphas) == 0:
            raise ValueError("alphas must not be empty")
        if any(a <= 0 for a in self.alphas):
            raise ValueError("ridge alphas must be positive")


def _build_pipeline(alpha: float, cfg: RidgeProbeConfig):
    """``StandardScaler -> Ridge`` exactly as prescribed by plan 8.1."""
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    return Pipeline(
        [
            ("scaler", StandardScaler(with_mean=cfg.with_mean, with_std=cfg.with_std)),
            (
                "probe",
                Ridge(
                    alpha=alpha,
                    solver=cfg.solver,
                    fit_intercept=cfg.fit_intercept,
                    random_state=cfg.random_state,
                ),
            ),
        ]
    )


def fit_ridge_probe(
    X_train: ArrayLike,
    y_train: ArrayLike,
    X_val: ArrayLike,
    y_val: ArrayLike,
    cfg: Optional[RidgeProbeConfig] = None,
) -> FittedProbe:
    """Fit the primary ridge probe, selecting ``alpha`` on validation (plan 8.1).

    Procedure, step by step from the plan:

    1. features are upcast to float32 (the stores are float16/bfloat16);
    2. for every candidate ``alpha`` a fresh ``StandardScaler -> Ridge``
       pipeline is fitted **on train only** -- the scaler never sees validation
       or test rows;
    3. each candidate is scored by ``MAE_log2`` on the validation split;
    4. the lowest score wins; numerically tied candidates
       (within ``cfg.rel_tol``) resolve to the **larger** alpha;
    5. the pipeline kept is the one fitted on train at the winning alpha --
       v1 deliberately does **not** refit on train+val.

    There is no ``X_test``/``y_test`` parameter by design (plan 13.4): use
    :func:`evaluate_probe` afterwards.

    Returns:
        :class:`~mass_probe.probes.base.FittedProbe` with the chosen alpha, the
        complete validation curve over all alphas, the fitted pipeline and the
        train/val metrics.
    """
    from mass_probe.probes.ridge_torch import resolve_device

    _device = resolve_device()
    if _device != "cpu":
        from mass_probe.probes.ridge_torch import fit_ridge_probe_torch

        return fit_ridge_probe_torch(X_train, y_train, X_val, y_val, cfg=cfg, device=_device)

    cfg = cfg or RidgeProbeConfig()
    X_train_f = as_float32(X_train)
    X_val_f = as_float32(X_val)
    y_train_a = np.asarray(y_train, dtype=np.float64).reshape(-1)
    y_val_a = np.asarray(y_val, dtype=np.float64).reshape(-1)

    if X_train_f.shape[0] != y_train_a.size:
        raise ValueError(f"X_train has {X_train_f.shape[0]} rows but y_train has {y_train_a.size}")
    if X_val_f.shape[0] != y_val_a.size:
        raise ValueError(f"X_val has {X_val_f.shape[0]} rows but y_val has {y_val_a.size}")
    if X_train_f.shape[1] != X_val_f.shape[1]:
        raise ValueError(f"train/val feature dimension mismatch: {X_train_f.shape[1]} vs {X_val_f.shape[1]}")

    val_curve: List[Dict[str, Any]] = []
    fitted_pipelines = []
    for alpha in cfg.alphas:
        pipe = _build_pipeline(alpha, cfg)
        pipe.fit(X_train_f, y_train_a)
        val_pred = pipe.predict(X_val_f)
        train_pred = pipe.predict(X_train_f)
        val_curve.append(
            {
                "alpha": float(alpha),
                "val_mae_log2": mae_log2(y_val_a, val_pred),
                "val_r2": r2_score_raw(y_val_a, val_pred),
                "train_mae_log2": mae_log2(y_train_a, train_pred),
                "train_r2": r2_score_raw(y_train_a, train_pred),
            }
        )
        fitted_pipelines.append(pipe)

    index, alpha = select_hyperparameter(
        params=[entry["alpha"] for entry in val_curve],
        scores=[entry["val_mae_log2"] for entry in val_curve],
        rel_tol=cfg.rel_tol,
        prefer="larger",
    )
    best_pipe = fitted_pipelines[index]
    for position, entry in enumerate(val_curve):
        entry["selected"] = position == index

    return FittedProbe(
        estimator=best_pipe,
        hyperparameter=float(alpha),
        hyperparameter_name="alpha",
        val_curve=val_curve,
        train_metrics=regression_metrics(y_train_a, best_pipe.predict(X_train_f)),
        val_metrics=regression_metrics(y_val_a, best_pipe.predict(X_val_f)),
        n_train=int(X_train_f.shape[0]),
        n_val=int(X_val_f.shape[0]),
        n_features=int(X_train_f.shape[1]),
        config=cfg,
        selection_source="validation_mae_log2",
    )


def evaluate_probe(
    fitted: FittedProbe,
    X_test: ArrayLike,
    y_test: ArrayLike,
    groups: Optional[Iterable[Any]] = None,
    bootstrap: bool = False,
    bootstrap_metrics: Sequence[str] = ("r2", "mae_log2"),
    n_reps: int = DEFAULT_BOOTSTRAP_REPS,
    ci: float = 0.95,
    seed: Optional[int] = DEFAULT_BOOTSTRAP_SEED,
    include_predictions: bool = True,
) -> Dict[str, Any]:
    """Evaluate an **already fitted** probe on held-out data.

    Kept separate from :func:`fit_ridge_probe` so that no selection code can
    reach the test labels (plan 13.4).  This function reads ``fitted`` and never
    mutates it.

    Args:
        fitted: Result of a ``fit_*_probe`` call.
        X_test, y_test: The held-out split.
        groups: Optional ``base_scene_id`` per row.  When given, the
            counterfactual-group metrics of plan 11.3 (per-group Spearman,
            slope, prediction spread) are added, along with ``n_base_groups``.
        bootstrap: When True *and* ``groups`` is given, add group bootstrap CIs
            (plan 12.1) for each name in ``bootstrap_metrics`` as
            ``{name}_ci95_low`` / ``{name}_ci95_high``.
        bootstrap_metrics: Which regression metrics to bracket. Supported:
            ``r2``, ``mae_log2``, ``rmse_log2``, ``spearman_rho``.
        n_reps, ci, seed: Bootstrap settings (plan 12.1 defaults).
        include_predictions: Attach ``y_pred`` to the result dict.

    Returns:
        All of :func:`~mass_probe.evaluation.metrics.regression_metrics`, plus
        calibration slope/intercept, optional group metrics and optional CIs.
    """
    X_test_f = as_float32(X_test)
    y_test_a = np.asarray(y_test, dtype=np.float64).reshape(-1)
    if X_test_f.shape[0] != y_test_a.size:
        raise ValueError(f"X_test has {X_test_f.shape[0]} rows but y_test has {y_test_a.size}")

    y_pred = np.asarray(fitted.predict(X_test_f), dtype=np.float64).reshape(-1)
    out: Dict[str, Any] = dict(regression_metrics(y_test_a, y_pred))
    out.update(calibration_slope_intercept(y_test_a, y_pred))
    out[fitted.hyperparameter_name] = fitted.hyperparameter
    out["selection_source"] = fitted.selection_source

    group_list: Optional[List[Any]] = None
    if groups is not None:
        group_list = list(groups)
        if len(group_list) != y_test_a.size:
            raise ValueError(f"groups has length {len(group_list)} but y_test has {y_test_a.size} rows")
        out.update(counterfactual_group_metrics(y_test_a, y_pred, group_list))

    if bootstrap:
        if group_list is None:
            raise ValueError("group bootstrap requires `groups`; row-level bootstrap is forbidden (plan 12.1)")
        metric_fns: Dict[str, Callable[[np.ndarray, np.ndarray], float]] = {
            "r2": r2_score_raw,
            "mae_log2": mae_log2,
            "rmse_log2": rmse_log2,
            "spearman_rho": spearman_rho,
        }
        for name in bootstrap_metrics:
            if name not in metric_fns:
                raise ValueError(f"unsupported bootstrap metric {name!r}; choose from {sorted(metric_fns)}")
            result = group_bootstrap_ci(
                metric_fns[name],
                y_test_a,
                y_pred,
                group_list,
                n_reps=n_reps,
                ci=ci,
                seed=seed,
            )
            out[f"{name}_ci95_low"] = result.lo
            out[f"{name}_ci95_high"] = result.hi
        out["bootstrap_n_reps"] = int(n_reps)
        out["bootstrap_seed"] = seed

    if include_predictions:
        out["y_pred"] = y_pred
    return out


def constant_baseline(y_train: ArrayLike, y_eval: ArrayLike) -> Dict[str, Any]:
    """Predict the training mean everywhere (plan 9.1).

    This is the floor every probe must clear.  On the split whose mean was used
    the ``R^2`` is exactly 0 by construction; on a different split it is 0 minus
    the squared mean-shift, i.e. **slightly negative** -- which is the correct,
    unclipped behaviour and the reason ``R^2`` is never truncated (plan 11.1).
    """
    y_train_a = np.asarray(y_train, dtype=np.float64).reshape(-1)
    y_eval_a = np.asarray(y_eval, dtype=np.float64).reshape(-1)
    if y_train_a.size == 0:
        raise ValueError("y_train is empty")
    constant = float(np.mean(y_train_a))
    y_pred = np.full(y_eval_a.shape, constant, dtype=np.float64)
    out: Dict[str, Any] = dict(regression_metrics(y_eval_a, y_pred))
    out["constant_value"] = constant
    out["y_pred"] = y_pred
    return out


def shuffle_labels_by_group(
    y: ArrayLike,
    groups: Iterable[Any],
    rng: np.random.Generator,
    mode: str = "group_block",
) -> np.ndarray:
    """Shuffle labels **by base group**, never row by row (plan 9.2).

    Plan 9.2 prescribes ``shuffle mapping: base_scene_id -> mass label``.  The
    stated reason is that frames (and mass variants) inside one base scene are
    highly correlated, so a row-level shuffle would break those blocks apart,
    make the shuffled probe unfittable, and yield a null distribution that is
    far too tight -- exactly the false-negative mirror of the false positive the
    control is meant to catch.

    Two faithful readings exist because a base group holds *several* labels (one
    per mass variant), not one:

    ``"group_block"`` (default, the reading used for the reported control)
        Draw a permutation ``pi`` over the unique base groups.  Group ``g``
        takes its labels from the label pool of group ``pi(g)``.  Inside ``g``
        the borrowed labels are assigned to ``g``'s mass-variant units in a
        **random order**.  All rows belonging to one variant unit keep a single
        common label, so the block structure the plan cares about is preserved
        exactly.

        The random order inside the group is essential and is why a naive
        "rank-aligned" variant is rejected: if group ``g``'s variants received
        the source group's labels sorted by mass, the shuffled labels would
        still be monotone in ``g``'s own true mass ordering, and the
        counterfactual-group metrics of plan 11.3 (within-group Spearman and
        slope) would score *perfectly* under the null.  That would defeat the
        control for precisely the metrics the counterfactual design exists to
        support.

        Unequal group sizes (5 vs. 9 mass variants) are handled without any
        alignment gymnastics: if the source pool is at least as large as the
        target group it is sampled without replacement, otherwise with
        replacement.  This keeps every row labelled and only mildly perturbs the
        marginal label distribution.

    ``"variant_unit"``
        Permute labels across *all* ``(group, variant)`` units globally.  Rows
        of one unit still share a label, but one base group can end up holding
        labels sourced from several different groups.  This is the weaker
        reading of 9.2; it is provided for sensitivity checks, not for the
        headline control.

    Variant units are identified by the distinct label values inside a group
    (two variants with an identical mass are indistinguishable here and would
    receive the same label under the truth as well, so collapsing them is
    harmless).

    Args:
        y: Labels, one per row.
        groups: ``base_scene_id`` per row.
        rng: An explicit ``numpy.random.Generator`` -- global ``np.random`` is
            never used (plan 13.2).
        mode: ``"group_block"`` or ``"variant_unit"``.

    Returns:
        A new label array of the same shape; ``y`` is not modified in place.
    """
    y_array = np.asarray(y, dtype=np.float64).reshape(-1)
    group_list = list(groups)
    if len(group_list) != y_array.size:
        raise ValueError(f"groups has length {len(group_list)} but y has {y_array.size} rows")
    if mode not in ("group_block", "variant_unit"):
        raise ValueError(f"unknown shuffle mode {mode!r}")

    order: List[Any] = []
    rows_by_group: Dict[Any, List[int]] = {}
    for index, key in enumerate(group_list):
        if key not in rows_by_group:
            rows_by_group[key] = []
            order.append(key)
        rows_by_group[key].append(index)

    units_by_group: Dict[Any, List[Tuple[float, np.ndarray]]] = {}
    for key in order:
        rows = np.asarray(rows_by_group[key], dtype=np.int64)
        labels = y_array[rows]
        units: List[Tuple[float, np.ndarray]] = []
        for level in np.unique(labels):
            units.append((float(level), rows[labels == level]))
        units_by_group[key] = units

    shuffled = np.empty_like(y_array)

    if mode == "variant_unit":
        flat_units = [unit for key in order for unit in units_by_group[key]]
        pool = np.asarray([label for label, _ in flat_units], dtype=np.float64)
        permuted = pool[rng.permutation(pool.size)]
        for (_, rows), new_label in zip(flat_units, permuted):
            shuffled[rows] = new_label
        return shuffled

    n_groups = len(order)
    permutation = rng.permutation(n_groups)
    for position, key in enumerate(order):
        source_key = order[int(permutation[position])]
        pool = np.asarray([label for label, _ in units_by_group[source_key]], dtype=np.float64)
        target_units = units_by_group[key]
        n_needed = len(target_units)
        if pool.size >= n_needed:
            drawn = pool[rng.permutation(pool.size)][:n_needed]
        else:
            drawn = rng.choice(pool, size=n_needed, replace=True)
        for (_, rows), new_label in zip(target_units, drawn):
            shuffled[rows] = new_label
    return shuffled


def summarize_distribution(values: ArrayLike, prefix: str = "") -> Dict[str, float]:
    """Mean / std / min / max and the 2.5, 50, 97.5 percentiles of ``values``.

    Used to report the *distribution* of the shuffled-label control rather than
    a single run, as plan 9.2 requires.
    """
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    finite = array[np.isfinite(array)]
    if finite.size == 0:
        keys = ("mean", "std", "min", "p2.5", "median", "p97.5", "max")
        return {f"{prefix}{k}": float("nan") for k in keys}
    p025, p50, p975 = np.percentile(finite, [2.5, 50.0, 97.5])
    return {
        f"{prefix}mean": float(np.mean(finite)),
        f"{prefix}std": float(np.std(finite, ddof=1)) if finite.size > 1 else float("nan"),
        f"{prefix}min": float(np.min(finite)),
        f"{prefix}p2.5": float(p025),
        f"{prefix}median": float(p50),
        f"{prefix}p97.5": float(p975),
        f"{prefix}max": float(np.max(finite)),
        f"{prefix}n": float(finite.size),
    }


@dataclass
class ShuffledControlResult:
    """Outcome of the 20-seed shuffled-label control (plan 9.2)."""

    per_seed: List[Dict[str, Any]] = field(default_factory=list)
    summary: Dict[str, float] = field(default_factory=dict)
    n_seeds: int = 0
    mode: str = "group_block"
    metric_names: Tuple[str, ...] = ()

    def values(self, metric: str) -> np.ndarray:
        """All per-seed values of one test metric."""
        return np.asarray([entry.get(metric, np.nan) for entry in self.per_seed], dtype=np.float64)


def shuffled_label_control(
    fit_fn: Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray], FittedProbe],
    X_train: ArrayLike,
    y_train: ArrayLike,
    X_val: ArrayLike,
    y_val: ArrayLike,
    X_test: ArrayLike,
    y_test: ArrayLike,
    train_groups: Iterable[Any],
    val_groups: Optional[Iterable[Any]] = None,
    n_seeds: int = 20,
    seed0: int = DEFAULT_SHUFFLE_SEED,
    mode: str = "group_block",
    test_groups: Optional[Iterable[Any]] = None,
    metric_names: Sequence[str] = ("r2", "mae_log2", "rmse_log2", "spearman_rho"),
) -> ShuffledControlResult:
    """Run the shuffled-label control over ``n_seeds`` seeds (plan 9.2).

    For every seed the **train and validation** labels are shuffled by base
    group (see :func:`shuffle_labels_by_group`), a fresh probe is fitted with
    ``fit_fn`` (which does its own validation-based hyper-parameter selection on
    the shuffled validation labels, so the control is internally consistent),
    and the probe is scored against the **untouched, real** test labels.

    The test labels are never shuffled: the question the control answers is
    "how much apparent test performance does this pipeline manufacture when the
    features carry no information about the labels?", and that requires a real
    yardstick.  The expected answer is a distribution of test ``R^2`` centred on
    ~0 (slightly negative in expectation).

    Plan 9.2 insists on reporting the distribution, not a single run, hence
    ``n_seeds=20`` and the percentile summary.

    Args:
        fit_fn: ``(X_train, y_train, X_val, y_val) -> FittedProbe``.  Use
            ``functools.partial(fit_ridge_probe, cfg=cfg)`` to pin a config.
        train_groups: ``base_scene_id`` per training row.
        val_groups: ``base_scene_id`` per validation row.  If ``None`` each
            validation row is treated as its own group (a row-level fallback);
            pass real groups whenever they are available.
        n_seeds: Number of shuffles (plan 9.2: 20).
        seed0: Base seed; seed ``i`` uses ``seed0 + i`` in a fresh
            ``numpy.random.Generator``, so the whole control is reproducible.
        mode: Shuffle mode, see :func:`shuffle_labels_by_group`.
        test_groups: Optional ``base_scene_id`` per test row; enables the
            counterfactual-group metrics inside each seed's evaluation.
        metric_names: Which test metrics to summarise across seeds.

    Returns:
        :class:`ShuffledControlResult` with one record per seed and a
        mean/std/percentile summary per metric.
    """
    if n_seeds < 1:
        raise ValueError(f"n_seeds must be >= 1, got {n_seeds}")

    X_train_f = as_float32(X_train)
    X_val_f = as_float32(X_val)
    X_test_f = as_float32(X_test)
    y_train_a = np.asarray(y_train, dtype=np.float64).reshape(-1)
    y_val_a = np.asarray(y_val, dtype=np.float64).reshape(-1)
    y_test_a = np.asarray(y_test, dtype=np.float64).reshape(-1)

    train_group_list = list(train_groups)
    if val_groups is None:
        val_group_list: List[Any] = [("__row__", i) for i in range(y_val_a.size)]
    else:
        val_group_list = list(val_groups)
    test_group_list = list(test_groups) if test_groups is not None else None

    per_seed: List[Dict[str, Any]] = []
    for offset in range(n_seeds):
        seed = int(seed0) + offset
        rng = np.random.default_rng(seed)
        y_train_shuffled = shuffle_labels_by_group(y_train_a, train_group_list, rng, mode=mode)
        y_val_shuffled = shuffle_labels_by_group(y_val_a, val_group_list, rng, mode=mode)

        fitted = fit_fn(X_train_f, y_train_shuffled, X_val_f, y_val_shuffled)
        evaluation = evaluate_probe(
            fitted,
            X_test_f,
            y_test_a,
            groups=test_group_list,
            include_predictions=False,
        )
        record: Dict[str, Any] = {
            "seed": seed,
            fitted.hyperparameter_name: fitted.hyperparameter,
            "shuffle_mode": mode,
        }
        record.update({key: value for key, value in evaluation.items() if not key.endswith("_per_group")})
        per_seed.append(record)

    summary: Dict[str, float] = {}
    for name in metric_names:
        values = np.asarray([entry.get(name, np.nan) for entry in per_seed], dtype=np.float64)
        summary.update(summarize_distribution(values, prefix=f"{name}_"))

    return ShuffledControlResult(
        per_seed=per_seed,
        summary=summary,
        n_seeds=n_seeds,
        mode=mode,
        metric_names=tuple(metric_names),
    )
