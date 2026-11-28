"""Ordinal (coarse mass level) classification metrics.

Implements the metric block of the coarse-level plan
(``plans/mass_coarse_level_probe_plan.txt`` section 2, "metrics"):

* :func:`mass_to_level` / :func:`log2_to_level` -- the label definition.  A mass
  in kg becomes ``np.digitize(mass, edges, right=False)``, so the primary edges
  ``[0.5, 5.0]`` mean ``light < 0.5 kg <= medium < 5 kg <= heavy``.  A ridge
  probe predicts ``log2`` mass, so its predictions are binned with
  ``log2(edges)`` -- the *same* boundaries in the *same* order.
* :func:`ordinal_metrics` -- accuracy, balanced accuracy (macro recall),
  macro F1, quadratic weighted kappa, adjacent accuracy (``|delta| <= 1``) and
  the mean absolute level error, plus per-level recall/precision.
* :func:`confusion_matrix_levels` -- rows = truth, columns = prediction.
* :func:`ordinal_bootstrap_cis` -- group bootstrap CIs (unit = ``group_key``,
  i.e. ``image_id``) around accuracy / balanced accuracy / QWK, delegating to
  :func:`mass_probe.evaluation.bootstrap.group_bootstrap_ci` so that every CI in
  the project comes from the same resampler.
* :func:`coverage_accuracy_curve` -- accuracy when only the most confident
  ``c`` fraction of rows is answered (selective prediction).

Everything takes **integer level arrays**, never probabilities, so a binned
regression readout and a direct classifier are scored by literally the same
code path.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

from mass_probe.evaluation.bootstrap import (
    DEFAULT_BOOTSTRAP_REPS,
    group_bootstrap_ci,
)

__all__ = [
    "COARSE_LEVEL_NAMES",
    "DEFAULT_COARSE_BOOTSTRAP_SEED",
    "PRIMARY_EDGES_KG",
    "confusion_matrix_levels",
    "coverage_accuracy_curve",
    "level_accuracy",
    "level_adjacent_accuracy",
    "level_balanced_accuracy",
    "level_mae",
    "level_macro_f1",
    "level_qwk",
    "log2_to_level",
    "mass_to_level",
    "ordinal_bootstrap_cis",
    "ordinal_metrics",
    "quantile_edges_kg",
]

ArrayLike = Union[Sequence[float], np.ndarray]

PRIMARY_EDGES_KG: Tuple[float, ...] = (0.5, 5.0)
COARSE_LEVEL_NAMES: Tuple[str, ...] = ("light", "medium", "heavy")
DEFAULT_COARSE_BOOTSTRAP_SEED = 20260908


def mass_to_level(mass_kg: ArrayLike, edges_kg: Sequence[float] = PRIMARY_EDGES_KG) -> np.ndarray:
    """Bin masses in kg into ordinal levels ``0 .. len(edges_kg)``.

    ``np.digitize(x, edges, right=False)`` puts a value *equal to* an edge into
    the **upper** bin, which is the plan's convention: 0.5 kg is "medium",
    5.0 kg is "heavy", 0.4999 kg is "light".
    """
    edges = np.asarray(edges_kg, dtype=np.float64)
    if edges.ndim != 1 or edges.size == 0:
        raise ValueError(f"edges_kg must be a non-empty 1-D sequence, got {edges_kg!r}")
    if np.any(np.diff(edges) <= 0):
        raise ValueError(f"edges_kg must be strictly increasing, got {edges_kg!r}")
    return np.digitize(np.asarray(mass_kg, dtype=np.float64).reshape(-1), edges, right=False).astype(np.int64)


def log2_to_level(y_log2: ArrayLike, edges_kg: Sequence[float] = PRIMARY_EDGES_KG) -> np.ndarray:
    """Bin ``log2``-mass predictions with ``log2(edges_kg)``.

    Used to turn the ridge readout (R1) into a level.  Binning in log2 space
    with the log2 of the same edges is exactly equivalent to exponentiating and
    binning in kg, but avoids the round trip.
    """
    edges = np.asarray(edges_kg, dtype=np.float64)
    if edges.ndim != 1 or edges.size == 0:
        raise ValueError(f"edges_kg must be a non-empty 1-D sequence, got {edges_kg!r}")
    if np.any(edges <= 0):
        raise ValueError(f"edges_kg must be positive to take log2, got {edges_kg!r}")
    return np.digitize(np.asarray(y_log2, dtype=np.float64).reshape(-1), np.log2(edges), right=False).astype(np.int64)


def quantile_edges_kg(mass_kg: ArrayLike, n_levels: int) -> Tuple[float, ...]:
    """``n_levels``-way equal-frequency edges (in kg) of ``mass_kg``.

    The quantiles are taken on ``log2`` mass, which is a monotone transform, so
    the resulting edges are identical to quantiles taken in kg -- computing them
    in log2 space just keeps the numbers readable next to the plan's
    ``-2.003 / 1.625`` train tertiles.
    """
    if n_levels < 2:
        raise ValueError(f"n_levels must be >= 2, got {n_levels}")
    values = np.asarray(mass_kg, dtype=np.float64).reshape(-1)
    if np.any(values <= 0) or not np.all(np.isfinite(values)):
        raise ValueError("mass_kg must be finite and positive")
    qs = np.arange(1, n_levels, dtype=np.float64) / float(n_levels)
    log2_edges = np.quantile(np.log2(values), qs)
    return tuple(float(2.0**e) for e in log2_edges)


def _as_levels(y: ArrayLike, name: str) -> np.ndarray:
    array = np.asarray(y).reshape(-1)
    if array.size == 0:
        raise ValueError(f"{name} is empty")
    integral = np.asarray(np.rint(array.astype(np.float64)), dtype=np.int64)
    if not np.allclose(array.astype(np.float64), integral):
        raise ValueError(f"{name} must contain integer level indices, got e.g. {array[:5]}")
    return integral


def _check_pair(y_true: ArrayLike, y_pred: ArrayLike) -> Tuple[np.ndarray, np.ndarray]:
    true_levels = _as_levels(y_true, "y_true")
    pred_levels = _as_levels(y_pred, "y_pred")
    if true_levels.shape != pred_levels.shape:
        raise ValueError(f"y_true has {true_levels.size} rows but y_pred has {pred_levels.size}")
    return true_levels, pred_levels


def level_accuracy(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Exact-level accuracy."""
    true_levels, pred_levels = _check_pair(y_true, y_pred)
    return float(np.mean(true_levels == pred_levels))


def level_adjacent_accuracy(y_true: ArrayLike, y_pred: ArrayLike, tolerance: int = 1) -> float:
    """Fraction of rows within ``tolerance`` levels of the truth (plan: ``|delta| <= 1``)."""
    true_levels, pred_levels = _check_pair(y_true, y_pred)
    return float(np.mean(np.abs(true_levels - pred_levels) <= int(tolerance)))


def level_mae(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Mean absolute error in level units."""
    true_levels, pred_levels = _check_pair(y_true, y_pred)
    return float(np.mean(np.abs(true_levels - pred_levels)))


def level_balanced_accuracy(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Macro-averaged recall over the levels **present in ``y_true``**.

    Equivalent to ``sklearn.metrics.balanced_accuracy_score``; implemented here
    so the whole metric block has one dependency-free definition and so that a
    bootstrap resample missing a level cannot silently change the denominator.
    """
    true_levels, pred_levels = _check_pair(y_true, y_pred)
    recalls = []
    for level in np.unique(true_levels):
        mask = true_levels == level
        recalls.append(float(np.mean(pred_levels[mask] == level)))
    return float(np.mean(recalls)) if recalls else float("nan")


def level_macro_f1(y_true: ArrayLike, y_pred: ArrayLike, n_levels: Optional[int] = None) -> float:
    """Macro F1 over the levels present in ``y_true`` **or** ``y_pred``.

    That is sklearn's default ``f1_score(average="macro")`` behaviour with
    ``labels=None``: a level the classifier invents but never gets right drags
    the macro average down, which is the intended penalty.
    """
    true_levels, pred_levels = _check_pair(y_true, y_pred)
    labels = np.unique(np.concatenate([true_levels, pred_levels])) if n_levels is None else np.arange(int(n_levels))
    scores = []
    for level in labels:
        tp = float(np.sum((true_levels == level) & (pred_levels == level)))
        fp = float(np.sum((true_levels != level) & (pred_levels == level)))
        fn = float(np.sum((true_levels == level) & (pred_levels != level)))
        denominator = 2.0 * tp + fp + fn
        scores.append(0.0 if denominator == 0.0 else 2.0 * tp / denominator)
    return float(np.mean(scores)) if scores else float("nan")


def level_qwk(y_true: ArrayLike, y_pred: ArrayLike, n_levels: Optional[int] = None) -> float:
    """Quadratic weighted Cohen's kappa (``sklearn`` ``weights="quadratic"``).

    Delegates to sklearn so the headline ordinal-agreement number is the
    library's, exactly as the plan asks.  ``n_levels`` pins the label set so
    that a subset with a missing level still uses the full K x K weight matrix.
    """
    from sklearn.metrics import cohen_kappa_score

    true_levels, pred_levels = _check_pair(y_true, y_pred)
    labels = None if n_levels is None else np.arange(int(n_levels))
    with np.errstate(invalid="ignore", divide="ignore"):
        value = cohen_kappa_score(true_levels, pred_levels, weights="quadratic", labels=labels)
    return float(value)


def confusion_matrix_levels(y_true: ArrayLike, y_pred: ArrayLike, n_levels: Optional[int] = None) -> np.ndarray:
    """``K x K`` confusion matrix, **rows = truth**, columns = prediction."""
    true_levels, pred_levels = _check_pair(y_true, y_pred)
    if n_levels is None:
        n_levels = int(max(true_levels.max(), pred_levels.max())) + 1
    matrix = np.zeros((int(n_levels), int(n_levels)), dtype=np.int64)
    for t, p in zip(true_levels, pred_levels):
        matrix[int(t), int(p)] += 1
    return matrix


def ordinal_metrics(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    n_levels: Optional[int] = None,
    per_level: bool = True,
) -> Dict[str, Any]:
    """All plan-section-2 coarse-level metrics in one dict.

    Returns keys ``n``, ``accuracy``, ``balanced_accuracy``, ``macro_f1``,
    ``qwk``, ``adjacent_accuracy``, ``level_mae``, ``confusion_matrix`` (nested
    list, rows = truth) and, when ``per_level``, ``recall_level_k`` /
    ``precision_level_k`` / ``support_level_k`` for every level ``k``.
    """
    true_levels, pred_levels = _check_pair(y_true, y_pred)
    if n_levels is None:
        n_levels = int(max(true_levels.max(), pred_levels.max())) + 1
    n_levels = int(n_levels)
    matrix = confusion_matrix_levels(true_levels, pred_levels, n_levels=n_levels)

    out: Dict[str, Any] = {
        "n": int(true_levels.size),
        "n_levels": n_levels,
        "accuracy": level_accuracy(true_levels, pred_levels),
        "balanced_accuracy": level_balanced_accuracy(true_levels, pred_levels),
        "macro_f1": level_macro_f1(true_levels, pred_levels),
        "qwk": level_qwk(true_levels, pred_levels, n_levels=n_levels),
        "adjacent_accuracy": level_adjacent_accuracy(true_levels, pred_levels),
        "level_mae": level_mae(true_levels, pred_levels),
        "confusion_matrix": matrix.tolist(),
    }
    if per_level:
        for level in range(n_levels):
            support = int(matrix[level].sum())
            predicted = int(matrix[:, level].sum())
            out[f"support_level_{level}"] = support
            out[f"recall_level_{level}"] = float(matrix[level, level] / support) if support else float("nan")
            out[f"precision_level_{level}"] = float(matrix[level, level] / predicted) if predicted else float("nan")
    return out


def ordinal_bootstrap_cis(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    groups: Iterable[Any],
    metrics: Sequence[str] = ("accuracy", "balanced_accuracy", "qwk"),
    n_levels: Optional[int] = None,
    n_reps: int = DEFAULT_BOOTSTRAP_REPS,
    ci: float = 0.95,
    seed: Optional[int] = DEFAULT_COARSE_BOOTSTRAP_SEED,
) -> Dict[str, float]:
    """Group bootstrap CIs for the ordinal metrics (plan section 2).

    The resampling unit is ``groups`` -- ``group_key`` == ``image_id`` for the
    ABO manifest -- and the resampler is the project-wide
    :func:`~mass_probe.evaluation.bootstrap.group_bootstrap_ci`, so these
    intervals are built exactly like every other interval in the repository.

    Returns ``{metric}_ci95_low`` / ``{metric}_ci95_high`` for each requested
    metric (plus ``bootstrap_n_reps`` / ``bootstrap_seed``).
    """
    true_levels, pred_levels = _check_pair(y_true, y_pred)
    known = {
        "accuracy": level_accuracy,
        "balanced_accuracy": level_balanced_accuracy,
        "macro_f1": level_macro_f1,
        "adjacent_accuracy": level_adjacent_accuracy,
        "level_mae": level_mae,
        "qwk": lambda t, p: level_qwk(t, p, n_levels=n_levels),
    }
    out: Dict[str, float] = {}
    for name in metrics:
        if name not in known:
            raise ValueError(f"unsupported ordinal bootstrap metric {name!r}; choose from {sorted(known)}")
        result = group_bootstrap_ci(
            known[name],
            true_levels.astype(np.float64),
            pred_levels.astype(np.float64),
            groups,
            n_reps=n_reps,
            ci=ci,
            seed=seed,
        )
        out[f"{name}_ci95_low"] = result.lo
        out[f"{name}_ci95_high"] = result.hi
    out["bootstrap_n_reps"] = int(n_reps)
    out["bootstrap_seed"] = int(seed) if seed is not None else None
    return out


def coverage_accuracy_curve(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    confidence: ArrayLike,
    coverages: Sequence[float] = (1.0, 0.8, 0.6, 0.4, 0.2),
    n_levels: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Accuracy on the most confident ``c`` fraction of rows (plan C3.3).

    Rows are sorted by ``confidence`` descending (the classifier's max class
    probability) and the top ``round(c * n)`` are kept.  Ties at the cut are
    broken by the row order, which is the manifest ``row_id`` order everywhere
    in this study, so the curve is deterministic.

    Returns one record per requested coverage with the realised coverage, the
    number of answered rows, the confidence threshold and the ordinal metrics
    on the answered subset.
    """
    true_levels, pred_levels = _check_pair(y_true, y_pred)
    scores = np.asarray(confidence, dtype=np.float64).reshape(-1)
    if scores.size != true_levels.size:
        raise ValueError(f"confidence has {scores.size} rows but y_true has {true_levels.size}")
    order = np.argsort(-scores, kind="stable")
    records: List[Dict[str, Any]] = []
    for coverage in coverages:
        if not 0.0 < coverage <= 1.0:
            raise ValueError(f"coverage must lie in (0, 1], got {coverage}")
        keep = int(round(float(coverage) * true_levels.size))
        keep = max(1, min(int(true_levels.size), keep))
        index = order[:keep]
        record: Dict[str, Any] = {
            "coverage_requested": float(coverage),
            "coverage_realised": float(keep / true_levels.size),
            "n_answered": int(keep),
            "confidence_threshold": float(scores[index].min()),
        }
        record.update(ordinal_metrics(true_levels[index], pred_levels[index], n_levels=n_levels, per_level=False))
        record.pop("confusion_matrix", None)
        records.append(record)
    return records
