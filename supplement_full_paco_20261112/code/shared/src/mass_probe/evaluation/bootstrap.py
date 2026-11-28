"""Group bootstrap confidence intervals (execution plan section 12).

Every confidence interval in this project resamples **whole ``base_scene_id``
groups with replacement**, never individual rows:

    1. draw ``n_groups`` groups with replacement from the unique test groups;
    2. include *all* rows of every drawn group (a group drawn twice contributes
       its rows twice);
    3. recompute the metric;
    4. report the 2.5% / 97.5% percentiles.

Row-level bootstrap is forbidden (plan 12.1) because all frames and all mass
variants of one base scene are highly correlated -- resampling rows would break
those blocks apart and produce intervals that are far too narrow.

Model comparisons use :func:`paired_group_bootstrap_diff`, which evaluates both
predictors on the *same* resampled group set in every repetition (plan 12.2) so
that the shared scene-level noise cancels in the difference.

All randomness comes from an explicit ``numpy.random.Generator`` seeded per
call: the same ``seed`` always yields the same intervals, and the bootstrap
stream is independent of the split / probe streams (plan 13.2).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

__all__ = [
    "DEFAULT_BOOTSTRAP_REPS",
    "DEFAULT_BOOTSTRAP_SEED",
    "BootstrapResult",
    "group_bootstrap_ci",
    "group_bootstrap_indices",
    "paired_group_bootstrap_diff",
    "percentile_ci",
    "unique_groups_with_indices",
]

ArrayLike = Union[Sequence[float], np.ndarray]
MetricFn = Callable[[np.ndarray, np.ndarray], float]

DEFAULT_BOOTSTRAP_SEED = 20260830
DEFAULT_BOOTSTRAP_REPS = 1000


@dataclass(frozen=True)
class BootstrapResult:
    """A bootstrap estimate.

    Unpacks as exactly ``(point, lo, hi, samples)`` -- the interface the plan
    specifies -- while still exposing the extra diagnostics (:attr:`n_groups`,
    :attr:`n_valid`, :attr:`ci`, :attr:`seed`) as attributes.  The iteration
    protocol is deliberately limited to the four headline fields so that adding
    a diagnostic later cannot break a caller's tuple unpacking.
    """

    point: float
    lo: float
    hi: float
    samples: np.ndarray
    n_groups: int = 0
    n_valid: int = 0
    ci: float = 0.95
    seed: Optional[int] = None

    def __iter__(self):
        """Yield ``point, lo, hi, samples`` for tuple unpacking."""
        return iter((self.point, self.lo, self.hi, self.samples))

    def __len__(self) -> int:
        return 4

    def __getitem__(self, item):
        return (self.point, self.lo, self.hi, self.samples)[item]

    def as_tuple(self) -> Tuple[float, float, float, np.ndarray]:
        """Explicit ``(point, lo, hi, samples)`` tuple."""
        return self.point, self.lo, self.hi, self.samples

    def excludes(self, value: float = 0.0) -> bool:
        """True when the confidence interval lies entirely above or below ``value``."""
        if not (np.isfinite(self.lo) and np.isfinite(self.hi)):
            return False
        return bool(self.lo > value or self.hi < value)


def unique_groups_with_indices(groups: Iterable[Any]) -> Tuple[List[Any], List[np.ndarray]]:
    """Return the unique group keys (first-seen order) and their row indices.

    Group keys are kept as Python objects so that string ``base_scene_id``s,
    integers and tuples all work without a dtype dance.
    """
    keys: List[Any] = []
    buckets: Dict[Any, List[int]] = {}
    for index, key in enumerate(groups):
        if key not in buckets:
            buckets[key] = []
            keys.append(key)
        buckets[key].append(index)
    return keys, [np.asarray(buckets[key], dtype=np.int64) for key in keys]


def group_bootstrap_indices(
    groups: Iterable[Any],
    n_reps: int = DEFAULT_BOOTSTRAP_REPS,
    seed: Optional[int] = DEFAULT_BOOTSTRAP_SEED,
    rng: Optional[np.random.Generator] = None,
) -> List[np.ndarray]:
    """Row indices for ``n_reps`` group-level bootstrap resamples.

    Each returned array is the concatenation of the row indices of
    ``n_groups`` groups drawn with replacement.  Because whole buckets are
    concatenated, rows of a group can never be split across the in/out
    boundary -- that invariant is what ``tests/test_metrics.py`` asserts.

    Exactly one of ``seed`` / ``rng`` drives the draw; passing ``rng`` lets a
    caller share one stream across several metrics.
    """
    if n_reps < 1:
        raise ValueError(f"n_reps must be >= 1, got {n_reps}")
    _keys, buckets = unique_groups_with_indices(groups)
    n_groups = len(buckets)
    if n_groups == 0:
        raise ValueError("groups is empty")
    generator = rng if rng is not None else np.random.default_rng(seed)
    draws = generator.integers(0, n_groups, size=(n_reps, n_groups))
    return [np.concatenate([buckets[g] for g in draws[rep]]) for rep in range(n_reps)]


def percentile_ci(samples: ArrayLike, ci: float = 0.95) -> Tuple[float, float]:
    """Two-sided percentile interval of ``samples``, ignoring ``nan`` entries."""
    if not 0.0 < ci < 1.0:
        raise ValueError(f"ci must be in (0, 1), got {ci}")
    values = np.asarray(samples, dtype=np.float64).reshape(-1)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return float("nan"), float("nan")
    alpha = (1.0 - ci) / 2.0
    lo, hi = np.percentile(finite, [100.0 * alpha, 100.0 * (1.0 - alpha)])
    return float(lo), float(hi)


def _prepare(y_true: ArrayLike, y_pred: ArrayLike, groups: Iterable[Any]) -> Tuple[np.ndarray, np.ndarray, List[Any]]:
    """Coerce inputs and check that ``groups`` labels every row."""
    true_array = np.asarray(y_true, dtype=np.float64).reshape(-1)
    pred_array = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    group_list = list(groups)
    if true_array.shape != pred_array.shape:
        raise ValueError("y_true and y_pred must have the same length")
    if len(group_list) != true_array.size:
        raise ValueError(f"groups has length {len(group_list)} but y has {true_array.size} rows")
    return true_array, pred_array, group_list


def _safe_metric(metric_fn: MetricFn, y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Evaluate ``metric_fn``, turning degenerate resamples into ``nan``."""
    try:
        value = metric_fn(y_true, y_pred)
    except (ValueError, ZeroDivisionError, FloatingPointError):
        return float("nan")
    return float(value)


def group_bootstrap_ci(
    metric_fn: MetricFn,
    y_true: ArrayLike,
    y_pred: ArrayLike,
    groups: Iterable[Any],
    n_reps: int = DEFAULT_BOOTSTRAP_REPS,
    ci: float = 0.95,
    seed: Optional[int] = DEFAULT_BOOTSTRAP_SEED,
) -> BootstrapResult:
    """Group bootstrap CI for ``metric_fn(y_true, y_pred)`` (plan 12.1).

    Args:
        metric_fn: Callable taking ``(y_true_subset, y_pred_subset)``; anything
            in :mod:`mass_probe.evaluation.metrics` with that signature works.
        y_true, y_pred: Parallel arrays of length ``n_rows``.
        groups: ``base_scene_id`` (or any grouping key) for each row.  Whole
            groups are resampled; rows are never resampled individually.
        n_reps: Bootstrap repetitions (plan default 1000).
        ci: Confidence level (plan default 0.95).
        seed: Seed for the dedicated bootstrap ``Generator``.

    Returns:
        :class:`BootstrapResult` = ``(point, lo, hi, samples, ...)`` where
        ``point`` is the metric on the full data (not the bootstrap mean).
    """
    true_array, pred_array, group_list = _prepare(y_true, y_pred, groups)
    point = _safe_metric(metric_fn, true_array, pred_array)
    keys, _buckets = unique_groups_with_indices(group_list)
    index_sets = group_bootstrap_indices(group_list, n_reps=n_reps, seed=seed)
    samples = np.asarray(
        [_safe_metric(metric_fn, true_array[idx], pred_array[idx]) for idx in index_sets],
        dtype=np.float64,
    )
    lo, hi = percentile_ci(samples, ci=ci)
    return BootstrapResult(
        point=point,
        lo=lo,
        hi=hi,
        samples=samples,
        n_groups=len(keys),
        n_valid=int(np.sum(np.isfinite(samples))),
        ci=ci,
        seed=seed,
    )


def paired_group_bootstrap_diff(
    metric_fn: MetricFn,
    y_true: ArrayLike,
    y_pred_a: ArrayLike,
    y_pred_b: ArrayLike,
    groups: Iterable[Any],
    n_reps: int = DEFAULT_BOOTSTRAP_REPS,
    ci: float = 0.95,
    seed: Optional[int] = DEFAULT_BOOTSTRAP_SEED,
) -> BootstrapResult:
    """Paired group bootstrap of ``metric(a) - metric(b)`` (plan 12.2).

    Both predictors are scored on **the same resampled group set** within each
    repetition, so scene-level difficulty cancels and the interval is about the
    difference rather than about the two noisy marginals.  Use it for e.g.
    ``delta_R2 = R2_DINO - R2_baseline``.

    An interval that excludes 0 is the evidence that ``a`` beats ``b``.
    """
    true_array, pred_a, group_list = _prepare(y_true, y_pred_a, groups)
    pred_b = np.asarray(y_pred_b, dtype=np.float64).reshape(-1)
    if pred_b.shape != true_array.shape:
        raise ValueError("y_pred_b must have the same length as y_true")

    point = _safe_metric(metric_fn, true_array, pred_a) - _safe_metric(metric_fn, true_array, pred_b)
    keys, _buckets = unique_groups_with_indices(group_list)
    index_sets = group_bootstrap_indices(group_list, n_reps=n_reps, seed=seed)
    diffs = np.empty(len(index_sets), dtype=np.float64)
    for rep, idx in enumerate(index_sets):
        sub_true = true_array[idx]
        score_a = _safe_metric(metric_fn, sub_true, pred_a[idx])
        score_b = _safe_metric(metric_fn, sub_true, pred_b[idx])
        diffs[rep] = score_a - score_b
    lo, hi = percentile_ci(diffs, ci=ci)
    return BootstrapResult(
        point=point,
        lo=lo,
        hi=hi,
        samples=diffs,
        n_groups=len(keys),
        n_valid=int(np.sum(np.isfinite(diffs))),
        ci=ci,
        seed=seed,
    )
