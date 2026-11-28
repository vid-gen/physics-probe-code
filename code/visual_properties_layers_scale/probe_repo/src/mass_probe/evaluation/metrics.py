"""Evaluation metrics for the mass probe (execution plan section 11).

The module is deliberately dependency-light (numpy + scipy + a little
scikit-learn) and every metric is implemented so that its value can be checked
by hand on a small array.  Three families are provided:

* **Regression metrics** (plan 11.1) on ``log2`` mass -- ``R^2`` (never clipped
  at zero), ``MAE_log2``, ``RMSE_log2``, the multiplicative error factor
  ``2 ** MAE_log2`` and Spearman ``rho``.
* **Pairwise metrics** (plan 11.2) for the counterfactual "which one is
  heavier" task -- accuracy, balanced accuracy, AUROC and the pairwise
  log-ratio MAE, all honouring ``sample_weight`` (plan 7.5 requires
  ``1 / n_pairs_in_base_group`` weights).
* **Counterfactual-group metrics** (plan 11.3) -- per ``base_scene_id``
  Spearman, slope of predicted vs. true log mass, and the pre-collision
  prediction spread ``max - min``.

Plus :func:`per_level_calibration` and :func:`calibration_slope_intercept` for
the calibration plots demanded by plan 11.4.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Union

import numpy as np

__all__ = [
    "REGRESSION_METRIC_NAMES",
    "balanced_accuracy",
    "calibration_slope_intercept",
    "counterfactual_group_metrics",
    "group_slope",
    "group_spearman",
    "mae_log2",
    "multiplicative_error_factor",
    "pairwise_metrics",
    "per_level_calibration",
    "pre_collision_spread",
    "r2_score_raw",
    "regression_metrics",
    "rmse_log2",
    "spearman_rho",
    "weighted_accuracy",
]

ArrayLike = Union[Sequence[float], np.ndarray]

REGRESSION_METRIC_NAMES = (
    "r2",
    "mae_log2",
    "rmse_log2",
    "multiplicative_error_factor",
    "spearman_rho",
)


def _as_1d(values: ArrayLike, name: str) -> np.ndarray:
    """Return ``values`` as a contiguous 1-D float64 array."""
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    if array.size == 0:
        raise ValueError(f"{name} is empty")
    return array


def _check_pair(y_true: ArrayLike, y_pred: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """Validate and coerce a ``(y_true, y_pred)`` pair to matching 1-D arrays."""
    true_array = _as_1d(y_true, "y_true")
    pred_array = _as_1d(y_pred, "y_pred")
    if true_array.shape != pred_array.shape:
        raise ValueError(f"y_true and y_pred must have the same length, got {true_array.shape} vs {pred_array.shape}")
    return true_array, pred_array


def _normalize_weights(sample_weight: Optional[ArrayLike], n: int) -> np.ndarray:
    """Return non-negative weights of length ``n`` (all ones when unspecified)."""
    if sample_weight is None:
        return np.ones(n, dtype=np.float64)
    weights = np.asarray(sample_weight, dtype=np.float64).reshape(-1)
    if weights.shape[0] != n:
        raise ValueError(f"sample_weight has length {weights.shape[0]}, expected {n}")
    if np.any(weights < 0):
        raise ValueError("sample_weight must be non-negative")
    if not np.any(weights > 0):
        raise ValueError("sample_weight must contain at least one positive entry")
    return weights


def r2_score_raw(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    r"""Coefficient of determination, **never clipped** at zero (plan 11.1).

    .. math:: R^2 = 1 - \frac{\sum_i (y_i - \hat y_i)^2}{\sum_i (y_i - \bar y)^2}

    A model worse than predicting the mean of ``y_true`` legitimately returns a
    negative value and callers must report it as such -- clipping would hide
    exactly the failure mode the shuffled-label and constant baselines are
    designed to expose.

    Returns ``nan`` when ``y_true`` has zero variance (the denominator is 0 and
    ``R^2`` is undefined), rather than silently returning 0 or 1.
    """
    true_array, pred_array = _check_pair(y_true, y_pred)
    ss_res = float(np.sum((true_array - pred_array) ** 2))
    ss_tot = float(np.sum((true_array - true_array.mean()) ** 2))
    if ss_tot == 0.0:
        return float("nan")
    return 1.0 - ss_res / ss_tot


def mae_log2(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Mean absolute error in ``log2`` mass units (plan 11.1)."""
    true_array, pred_array = _check_pair(y_true, y_pred)
    return float(np.mean(np.abs(true_array - pred_array)))


def rmse_log2(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Root mean squared error in ``log2`` mass units (plan 11.1)."""
    true_array, pred_array = _check_pair(y_true, y_pred)
    return float(np.sqrt(np.mean((true_array - pred_array) ** 2)))


def multiplicative_error_factor(y_true: ArrayLike, y_pred: Optional[ArrayLike] = None) -> float:
    """Typical multiplicative mass error ``F = 2 ** MAE_log2`` (plan 11.1).

    Two calling conventions are supported:

    * ``multiplicative_error_factor(y_true, y_pred)`` -- computes
      ``MAE_log2`` first;
    * ``multiplicative_error_factor(mae)`` -- ``y_pred`` omitted, ``y_true`` is
      interpreted as an already-computed scalar ``MAE_log2``.

    ``MAE_log2 = 1.0`` gives ``2.0x`` and ``MAE_log2 = 0.5`` gives ``~1.414x``.
    """
    if y_pred is None:
        mae = float(np.asarray(y_true, dtype=np.float64).reshape(()))
    else:
        mae = mae_log2(y_true, y_pred)
    return float(2.0**mae)


def spearman_rho(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Spearman rank correlation (plan 11.1); ``nan`` if either side is constant."""
    from scipy import stats

    true_array, pred_array = _check_pair(y_true, y_pred)
    if true_array.size < 2:
        return float("nan")
    if np.all(true_array == true_array[0]) or np.all(pred_array == pred_array[0]):
        return float("nan")
    result = stats.spearmanr(true_array, pred_array)
    return float(result.statistic)


def regression_metrics(y_true: ArrayLike, y_pred: ArrayLike) -> Dict[str, float]:
    """All plan-11.1 regression metrics plus the sample count.

    Keys: ``r2``, ``mae_log2``, ``rmse_log2``, ``multiplicative_error_factor``,
    ``spearman_rho``, ``n_rows``.
    """
    true_array, pred_array = _check_pair(y_true, y_pred)
    mae = mae_log2(true_array, pred_array)
    return {
        "r2": r2_score_raw(true_array, pred_array),
        "mae_log2": mae,
        "rmse_log2": rmse_log2(true_array, pred_array),
        "multiplicative_error_factor": multiplicative_error_factor(mae),
        "spearman_rho": spearman_rho(true_array, pred_array),
        "n_rows": int(true_array.size),
    }


def weighted_accuracy(
    y_true_binary: ArrayLike,
    y_pred_binary: ArrayLike,
    sample_weight: Optional[ArrayLike] = None,
) -> float:
    """Weighted fraction of correct binary predictions."""
    true_array = _as_1d(y_true_binary, "y_true_binary")
    pred_array = _as_1d(y_pred_binary, "y_pred_binary")
    if true_array.shape != pred_array.shape:
        raise ValueError("y_true_binary and y_pred_binary must have the same length")
    weights = _normalize_weights(sample_weight, true_array.size)
    correct = (true_array == pred_array).astype(np.float64)
    return float(np.sum(weights * correct) / np.sum(weights))


def balanced_accuracy(
    y_true_binary: ArrayLike,
    y_pred_binary: ArrayLike,
    sample_weight: Optional[ArrayLike] = None,
) -> float:
    """Macro-average of the per-class weighted recalls.

    Identical to ``sklearn.metrics.balanced_accuracy_score`` but written out so
    the value is hand-checkable in the unit tests, and so that a class absent
    from ``y_true_binary`` yields ``nan`` instead of a warning.
    """
    true_array = _as_1d(y_true_binary, "y_true_binary")
    pred_array = _as_1d(y_pred_binary, "y_pred_binary")
    if true_array.shape != pred_array.shape:
        raise ValueError("y_true_binary and y_pred_binary must have the same length")
    weights = _normalize_weights(sample_weight, true_array.size)
    classes = np.unique(true_array)
    if classes.size < 2:
        return float("nan")
    recalls = []
    for cls in classes:
        mask = true_array == cls
        denom = float(np.sum(weights[mask]))
        if denom <= 0:
            recalls.append(float("nan"))
            continue
        hit = float(np.sum(weights[mask] * (pred_array[mask] == cls)))
        recalls.append(hit / denom)
    return float(np.mean(recalls))


def pairwise_metrics(
    y_true_binary: ArrayLike,
    y_score: ArrayLike,
    log_ratio_true: Optional[ArrayLike] = None,
    log_ratio_pred: Optional[ArrayLike] = None,
    sample_weight: Optional[ArrayLike] = None,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Plan-11.2 metrics for the counterfactual "which is heavier" task.

    Args:
        y_true_binary: ``1[m_a > m_b]`` for every ordered pair.
        y_score: Probability (or any monotone score) that the pair is labelled
            1.  Hard predictions are ``y_score >= threshold``.
        log_ratio_true: Optional true ``log2(m_a / m_b)``.
        log_ratio_pred: Optional predicted ``log2(m_a / m_b)``; supplying both
            log-ratio arrays adds ``pairwise_log_ratio_mae`` (and its
            multiplicative factor) to the result.
        sample_weight: Per-pair weights.  Plan 7.5 prescribes
            ``1 / n_pairs_in_this_base_group`` so every base group contributes
            equally regardless of how many mass variants it has.
        threshold: Decision threshold applied to ``y_score``.

    Returns:
        ``accuracy``, ``balanced_accuracy``, ``auroc``, ``n_pairs``,
        ``positive_rate`` and -- when log ratios are given --
        ``pairwise_log_ratio_mae`` / ``pairwise_log_ratio_factor``.
    """
    true_array = _as_1d(y_true_binary, "y_true_binary")
    score_array = _as_1d(y_score, "y_score")
    if true_array.shape != score_array.shape:
        raise ValueError("y_true_binary and y_score must have the same length")
    weights = _normalize_weights(sample_weight, true_array.size)
    hard = (score_array >= threshold).astype(np.float64)

    out: Dict[str, float] = {
        "accuracy": weighted_accuracy(true_array, hard, weights),
        "balanced_accuracy": balanced_accuracy(true_array, hard, weights),
        "auroc": _safe_auroc(true_array, score_array, weights),
        "n_pairs": int(true_array.size),
        "positive_rate": float(np.sum(weights * true_array) / np.sum(weights)),
    }

    if log_ratio_true is not None and log_ratio_pred is not None:
        ratio_true = _as_1d(log_ratio_true, "log_ratio_true")
        ratio_pred = _as_1d(log_ratio_pred, "log_ratio_pred")
        if ratio_true.shape != true_array.shape or ratio_pred.shape != true_array.shape:
            raise ValueError("log_ratio_true / log_ratio_pred must match y_true_binary in length")
        abs_err = np.abs(ratio_true - ratio_pred)
        ratio_mae = float(np.sum(weights * abs_err) / np.sum(weights))
        out["pairwise_log_ratio_mae"] = ratio_mae
        out["pairwise_log_ratio_factor"] = float(2.0**ratio_mae)
    return out


def _safe_auroc(y_true: np.ndarray, y_score: np.ndarray, weights: np.ndarray) -> float:
    """AUROC that returns ``nan`` instead of raising when only one class is present."""
    if np.unique(y_true).size < 2:
        return float("nan")
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y_true, y_score, sample_weight=weights))


def _group_indices(groups: Iterable[Any]) -> Dict[Any, np.ndarray]:
    """Map every group key to the row indices it owns, in first-seen order."""
    group_array = np.asarray(list(groups), dtype=object)
    order: Dict[Any, list] = {}
    for index, key in enumerate(group_array):
        order.setdefault(key, []).append(index)
    return {key: np.asarray(idx, dtype=np.int64) for key, idx in order.items()}


def _summarize(per_group: Mapping[Any, float]) -> Dict[str, Any]:
    """Attach mean / median / std / count summaries to a per-group mapping."""
    values = np.asarray([v for v in per_group.values()], dtype=np.float64)
    finite = values[np.isfinite(values)]
    return {
        "per_group": dict(per_group),
        "mean": float(np.mean(finite)) if finite.size else float("nan"),
        "median": float(np.median(finite)) if finite.size else float("nan"),
        "std": float(np.std(finite, ddof=1)) if finite.size > 1 else float("nan"),
        "n_groups": int(values.size),
        "n_groups_finite": int(finite.size),
    }


def group_spearman(y_true: ArrayLike, y_pred: ArrayLike, groups: Iterable[Any]) -> Dict[str, Any]:
    """Per-``base_scene_id`` Spearman between predicted and true log mass (plan 11.3).

    Groups with fewer than two distinct true mass levels yield ``nan`` and are
    excluded from the mean/median summary.
    """
    true_array, pred_array = _check_pair(y_true, y_pred)
    index_map = _group_indices(groups)
    _check_groups_length(index_map, true_array.size)
    per_group = {key: spearman_rho(true_array[idx], pred_array[idx]) for key, idx in index_map.items()}
    return _summarize(per_group)


def group_slope(y_true: ArrayLike, y_pred: ArrayLike, groups: Iterable[Any]) -> Dict[str, Any]:
    """Per-group OLS slope of predicted vs. true log mass (plan 11.3).

    ``slope_g = cov(y_true, y_pred) / var(y_true)`` inside group ``g``.  A slope
    of 1 means the probe tracks the counterfactual mass intervention with the
    right gain; a slope near 0 means it is blind to it.
    """
    true_array, pred_array = _check_pair(y_true, y_pred)
    index_map = _group_indices(groups)
    _check_groups_length(index_map, true_array.size)
    per_group: Dict[Any, float] = {}
    for key, idx in index_map.items():
        sub_true = true_array[idx]
        sub_pred = pred_array[idx]
        var = float(np.sum((sub_true - sub_true.mean()) ** 2))
        if sub_true.size < 2 or var == 0.0:
            per_group[key] = float("nan")
            continue
        cov = float(np.sum((sub_true - sub_true.mean()) * (sub_pred - sub_pred.mean())))
        per_group[key] = cov / var
    return _summarize(per_group)


def pre_collision_spread(y_true: ArrayLike, y_pred: ArrayLike, groups: Iterable[Any]) -> Dict[str, Any]:
    r"""Per-group spread of the predictions (plan 11.3).

    .. math:: \text{pre-spread}_g = \max_m \hat y_{g,m} - \min_m \hat y_{g,m}

    Before the collision all mass variants of a base scene render identical
    pixels, so this should be ~0; a large pre-collision spread is a red flag for
    an appearance leak (plan 22.1).

    ``y_true`` is accepted (and ignored) so that this function has the same
    ``(y_true, y_pred, groups)`` signature as the other counterfactual-group
    metrics and can be dropped into the same dispatch table.
    """
    del y_true
    pred_array = _as_1d(y_pred, "y_pred")
    index_map = _group_indices(groups)
    _check_groups_length(index_map, pred_array.size)
    per_group = {key: float(np.max(pred_array[idx]) - np.min(pred_array[idx])) for key, idx in index_map.items()}
    return _summarize(per_group)


def _check_groups_length(index_map: Mapping[Any, np.ndarray], n_rows: int) -> None:
    """Raise if the group labels do not cover exactly ``n_rows`` rows."""
    covered = sum(int(idx.size) for idx in index_map.values())
    if covered != n_rows:
        raise ValueError(f"groups covers {covered} rows but y has {n_rows}")


def counterfactual_group_metrics(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    groups: Iterable[Any],
    prefix: str = "group",
) -> Dict[str, Any]:
    """Bundle :func:`group_spearman`, :func:`group_slope` and
    :func:`pre_collision_spread` into one flat-ish dict.

    The nested ``per_group`` mappings are kept under
    ``f"{prefix}_{name}_per_group"`` so a caller can drop them before writing a
    metrics row.
    """
    groups_list = list(groups)
    bundle = {
        "spearman": group_spearman(y_true, y_pred, groups_list),
        "slope": group_slope(y_true, y_pred, groups_list),
        "spread": pre_collision_spread(y_true, y_pred, groups_list),
    }
    out: Dict[str, Any] = {}
    for name, result in bundle.items():
        for stat in ("mean", "median", "std"):
            out[f"{prefix}_{name}_{stat}"] = result[stat]
        out[f"{prefix}_{name}_per_group"] = result["per_group"]
    out["n_base_groups"] = bundle["spearman"]["n_groups"]
    return out


def per_level_calibration(y_true: ArrayLike, y_pred: ArrayLike, z: float = 1.959963984540054) -> Dict[str, np.ndarray]:
    """Mean prediction and a 95% normal-approximation CI per true mass level.

    For every unique value of ``y_true`` (the discrete mass levels of the
    counterfactual design) the returned dict holds parallel arrays sorted by
    level:

    ``level``, ``n``, ``mean_pred``, ``std_pred`` (ddof=1), ``sem``,
    ``ci95_low``, ``ci95_high``.

    Levels with a single sample get ``nan`` for ``std_pred``/``sem`` and a
    degenerate (``nan``) interval -- an honest "we cannot estimate this" rather
    than a zero-width bar.
    """
    true_array, pred_array = _check_pair(y_true, y_pred)
    levels = np.unique(true_array)
    n = np.zeros(levels.size, dtype=np.int64)
    mean_pred = np.zeros(levels.size, dtype=np.float64)
    std_pred = np.full(levels.size, np.nan, dtype=np.float64)
    sem = np.full(levels.size, np.nan, dtype=np.float64)
    for position, level in enumerate(levels):
        mask = true_array == level
        sub = pred_array[mask]
        n[position] = sub.size
        mean_pred[position] = float(np.mean(sub))
        if sub.size > 1:
            std = float(np.std(sub, ddof=1))
            std_pred[position] = std
            sem[position] = std / np.sqrt(sub.size)
    return {
        "level": levels,
        "n": n,
        "mean_pred": mean_pred,
        "std_pred": std_pred,
        "sem": sem,
        "ci95_low": mean_pred - z * sem,
        "ci95_high": mean_pred + z * sem,
    }


def calibration_slope_intercept(y_true: ArrayLike, y_pred: ArrayLike) -> Dict[str, float]:
    """Global OLS regression of predicted on true log mass (plan 11.4).

    A perfectly calibrated probe has ``slope = 1`` and ``intercept = 0``;
    ``slope < 1`` is the usual regression-to-the-mean shrinkage.
    """
    true_array, pred_array = _check_pair(y_true, y_pred)
    var = float(np.sum((true_array - true_array.mean()) ** 2))
    if true_array.size < 2 or var == 0.0:
        return {"calibration_slope": float("nan"), "calibration_intercept": float("nan")}
    cov = float(np.sum((true_array - true_array.mean()) * (pred_array - pred_array.mean())))
    slope = cov / var
    return {
        "calibration_slope": slope,
        "calibration_intercept": float(pred_array.mean() - slope * true_array.mean()),
    }
