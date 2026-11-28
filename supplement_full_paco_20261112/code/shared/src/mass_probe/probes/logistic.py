"""Pairwise "which one is heavier" logistic probe (execution plan 8.2 / 7.5).

Task T3 turns the counterfactual design into a classification problem: inside
one ``base_scene_id`` take two mass variants ``m_a`` and ``m_b``, feed the
representation *difference* ``q = z(m_a) - z(m_b)`` and predict
``1[m_a > m_b]``.  Both orderings of every pair are included, so the dataset is
exactly balanced and an intercept-only model can only reach 50%.

Before the collision the two variants render identical pixels, so ``q == 0`` up
to numerical precision and balanced accuracy must sit at ~50%; a
pre-collision score above chance means an appearance leak (plan 22.1).

As in :mod:`mass_probe.probes.ridge`, ``C`` is chosen on validation only and
test evaluation is a separate function (plan 13.4).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, NamedTuple, Optional, Sequence, Tuple, Union

import numpy as np

from mass_probe.evaluation.bootstrap import DEFAULT_BOOTSTRAP_REPS, DEFAULT_BOOTSTRAP_SEED, group_bootstrap_ci
from mass_probe.evaluation.metrics import balanced_accuracy, mae_log2, pairwise_metrics
from mass_probe.probes.base import FittedProbe, as_float32, select_hyperparameter

__all__ = [
    "DEFAULT_C_VALUES",
    "LogisticProbeConfig",
    "PairwiseDataset",
    "PairwiseIndex",
    "evaluate_logistic_probe",
    "fit_logistic_probe",
    "make_pairwise_dataset",
    "make_pairwise_index",
]

ArrayLike = Union[Sequence[float], np.ndarray]

DEFAULT_C_VALUES: Tuple[float, ...] = (1.0e-4, 1.0e-3, 1.0e-2, 1.0e-1, 1.0, 1.0e1, 1.0e2, 1.0e3)


@dataclass(frozen=True)
class LogisticProbeConfig:
    """Pairwise logistic probe hyper-parameters (plan 8.2)."""

    C_values: Tuple[float, ...] = DEFAULT_C_VALUES
    penalty: str = "l2"
    class_weight: Optional[str] = "balanced"
    max_iter: int = 5000
    solver: str = "lbfgs"
    fit_intercept: bool = True
    rel_tol: float = 1e-12
    with_mean: bool = True
    with_std: bool = True
    random_state: Optional[int] = 0
    selection_metric: str = "balanced_accuracy"

    def __post_init__(self) -> None:
        if len(self.C_values) == 0:
            raise ValueError("C_values must not be empty")
        if any(c <= 0 for c in self.C_values):
            raise ValueError("logistic C values must be positive")
        if self.selection_metric not in ("balanced_accuracy", "accuracy", "auroc"):
            raise ValueError(f"unsupported selection_metric {self.selection_metric!r}")


class PairwiseIndex(NamedTuple):
    """Row indices and labels of every ordered within-group pair."""

    idx_a: np.ndarray
    idx_b: np.ndarray
    y_pair: np.ndarray
    weights: np.ndarray
    pair_groups: np.ndarray
    log_ratio: np.ndarray


class PairwiseDataset(NamedTuple):
    """Materialised pairwise design matrix; unpacks as ``(Q, y, w, groups)``."""

    Q: np.ndarray
    y_pair: np.ndarray
    weights: np.ndarray
    pair_groups: np.ndarray


def make_pairwise_index(
    y_log2mass: ArrayLike,
    groups: Iterable[Any],
) -> PairwiseIndex:
    """Enumerate every ordered pair of distinct-mass rows inside each group.

    Rules from plan 7.5:

    * pairs are formed **only within one** ``base_scene_id`` -- comparing across
      base scenes would confound mass with scene identity;
    * every unordered pair enters **twice**, as ``(a, b, label=1)`` and
      ``(b, a, label=0)``, so the labels are perfectly balanced and any
      asymmetry in the feature difference cannot be exploited;
    * pairs of equal mass are skipped -- the label would be undefined;
    * ``sample_weight = 1 / number_of_pairs_in_this_base_group`` where the count
      is the number of pairwise **rows** the group contributes (both directions
      included).  Every base group therefore carries a total weight of exactly
      1.0, regardless of whether it has 5 or 9 mass variants; without this a
      9-variant group would count ``(9*8)/(5*4) = 3.6x`` as much as a 5-variant
      one.

    Returns:
        :class:`PairwiseIndex` with the ``a``/``b`` row indices, the binary
        label, the per-row weight, the originating group, and the true
        ``log2(m_a / m_b)`` for the pairwise log-ratio MAE of plan 11.2.
    """
    y_array = np.asarray(y_log2mass, dtype=np.float64).reshape(-1)
    group_list = list(groups)
    if len(group_list) != y_array.size:
        raise ValueError(f"groups has length {len(group_list)} but y_log2mass has {y_array.size} rows")

    order: List[Any] = []
    rows_by_group: Dict[Any, List[int]] = {}
    for index, key in enumerate(group_list):
        if key not in rows_by_group:
            rows_by_group[key] = []
            order.append(key)
        rows_by_group[key].append(index)

    idx_a: List[int] = []
    idx_b: List[int] = []
    pair_group: List[Any] = []
    counts: Dict[Any, int] = {}
    for key in order:
        rows = rows_by_group[key]
        added = 0
        for position, i in enumerate(rows):
            for j in rows[position + 1 :]:
                if y_array[i] == y_array[j]:
                    continue
                idx_a.extend((i, j))
                idx_b.extend((j, i))
                pair_group.extend((key, key))
                added += 2
        counts[key] = added

    if not idx_a:
        raise ValueError("no valid within-group pairs; every group has a single mass level")

    idx_a_arr = np.asarray(idx_a, dtype=np.int64)
    idx_b_arr = np.asarray(idx_b, dtype=np.int64)
    pair_groups = np.asarray(pair_group, dtype=object)
    log_ratio = y_array[idx_a_arr] - y_array[idx_b_arr]
    y_pair = (log_ratio > 0).astype(np.int64)
    weights = np.asarray([1.0 / counts[key] for key in pair_group], dtype=np.float64)
    return PairwiseIndex(idx_a_arr, idx_b_arr, y_pair, weights, pair_groups, log_ratio)


def make_pairwise_dataset(
    Z: ArrayLike,
    y_log2mass: ArrayLike,
    groups: Iterable[Any],
) -> PairwiseDataset:
    """Build the pairwise design matrix ``q = z_a - z_b`` (plan 7.5).

    Returns ``(Q, y_pair, weights, pair_groups)``; see
    :func:`make_pairwise_index` for the pairing rules.  ``pair_groups`` carries
    the ``base_scene_id`` of each pairwise row so the group bootstrap of plan
    12.1 can resample whole scenes here too.

    Use :func:`make_pairwise_index` directly when the true
    ``log2(m_a / m_b)`` is needed as well.
    """
    features = as_float32(Z)
    index = make_pairwise_index(y_log2mass, groups)
    if features.shape[0] != np.asarray(y_log2mass).reshape(-1).size:
        raise ValueError("Z and y_log2mass must have the same number of rows")
    Q = features[index.idx_a] - features[index.idx_b]
    return PairwiseDataset(Q, index.y_pair, index.weights, index.pair_groups)


def _build_pipeline(C: float, cfg: LogisticProbeConfig):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    return Pipeline(
        [
            ("scaler", StandardScaler(with_mean=cfg.with_mean, with_std=cfg.with_std)),
            (
                "probe",
                LogisticRegression(
                    C=C,
                    penalty=cfg.penalty,
                    class_weight=cfg.class_weight,
                    max_iter=cfg.max_iter,
                    solver=cfg.solver,
                    fit_intercept=cfg.fit_intercept,
                    random_state=cfg.random_state,
                ),
            ),
        ]
    )


def _score(cfg: LogisticProbeConfig, y_true: np.ndarray, proba: np.ndarray, weights: Optional[np.ndarray]) -> float:
    """Validation score for one C candidate (higher is better)."""
    metrics = pairwise_metrics(y_true, proba, sample_weight=weights)
    value = metrics[cfg.selection_metric]
    return float(value)


def fit_logistic_probe(
    Q_train: ArrayLike,
    y_train: ArrayLike,
    Q_val: ArrayLike,
    y_val: ArrayLike,
    cfg: Optional[LogisticProbeConfig] = None,
    sample_weight_train: Optional[ArrayLike] = None,
    sample_weight_val: Optional[ArrayLike] = None,
) -> FittedProbe:
    """Fit the pairwise logistic probe, selecting ``C`` on validation (plan 8.2).

    Mirrors :func:`mass_probe.probes.ridge.fit_ridge_probe`: the scaler is fitted
    on train only, every ``C`` in the grid is scored on validation, and the best
    is kept.  Numerically tied candidates resolve toward the **smaller** ``C``
    (stronger regularisation) -- ``C`` is the inverse penalty, so this is the
    same "prefer the simpler model" rule the plan states for ridge's alpha.

    ``sample_weight_train`` / ``sample_weight_val`` should be the plan-7.5
    ``1 / n_pairs_in_base_group`` weights returned by
    :func:`make_pairwise_dataset`; they are used both for fitting and for the
    validation score, so no base group dominates the choice of ``C``.

    There is no test parameter, by design (plan 13.4).
    """
    cfg = cfg or LogisticProbeConfig()
    Q_train_f = as_float32(Q_train)
    Q_val_f = as_float32(Q_val)
    y_train_a = np.asarray(y_train).reshape(-1).astype(np.int64)
    y_val_a = np.asarray(y_val).reshape(-1).astype(np.int64)
    if Q_train_f.shape[0] != y_train_a.size:
        raise ValueError(f"Q_train has {Q_train_f.shape[0]} rows but y_train has {y_train_a.size}")
    if Q_val_f.shape[0] != y_val_a.size:
        raise ValueError(f"Q_val has {Q_val_f.shape[0]} rows but y_val has {y_val_a.size}")
    if np.unique(y_train_a).size < 2:
        raise ValueError("y_train must contain both classes; check that both pair directions were added")

    w_train = None if sample_weight_train is None else np.asarray(sample_weight_train, dtype=np.float64).reshape(-1)
    w_val = None if sample_weight_val is None else np.asarray(sample_weight_val, dtype=np.float64).reshape(-1)

    val_curve: List[Dict[str, Any]] = []
    fitted_pipelines = []
    for C in cfg.C_values:
        pipe = _build_pipeline(C, cfg)
        pipe.fit(Q_train_f, y_train_a, **({"probe__sample_weight": w_train} if w_train is not None else {}))
        val_proba = pipe.predict_proba(Q_val_f)[:, 1]
        train_proba = pipe.predict_proba(Q_train_f)[:, 1]
        val_metrics = pairwise_metrics(y_val_a, val_proba, sample_weight=w_val)
        train_metrics = pairwise_metrics(y_train_a, train_proba, sample_weight=w_train)
        val_curve.append(
            {
                "C": float(C),
                "val_balanced_accuracy": val_metrics["balanced_accuracy"],
                "val_accuracy": val_metrics["accuracy"],
                "val_auroc": val_metrics["auroc"],
                "val_score": _score(cfg, y_val_a, val_proba, w_val),
                "train_balanced_accuracy": train_metrics["balanced_accuracy"],
                "train_accuracy": train_metrics["accuracy"],
            }
        )
        fitted_pipelines.append(pipe)

    index, C_best = select_hyperparameter(
        params=[entry["C"] for entry in val_curve],
        scores=[-entry["val_score"] for entry in val_curve],
        rel_tol=cfg.rel_tol,
        prefer="smaller",
    )
    for position, entry in enumerate(val_curve):
        entry["selected"] = position == index
    best_pipe = fitted_pipelines[index]

    return FittedProbe(
        estimator=best_pipe,
        hyperparameter=float(C_best),
        hyperparameter_name="C",
        val_curve=val_curve,
        train_metrics=pairwise_metrics(y_train_a, best_pipe.predict_proba(Q_train_f)[:, 1], sample_weight=w_train),
        val_metrics=pairwise_metrics(y_val_a, best_pipe.predict_proba(Q_val_f)[:, 1], sample_weight=w_val),
        n_train=int(Q_train_f.shape[0]),
        n_val=int(Q_val_f.shape[0]),
        n_features=int(Q_train_f.shape[1]),
        config=cfg,
        selection_source=f"validation_{cfg.selection_metric}",
    )


def evaluate_logistic_probe(
    fitted: FittedProbe,
    Q_test: ArrayLike,
    y_test: ArrayLike,
    sample_weight: Optional[ArrayLike] = None,
    log_ratio_true: Optional[ArrayLike] = None,
    log_ratio_pred: Optional[ArrayLike] = None,
    groups: Optional[Iterable[Any]] = None,
    bootstrap: bool = False,
    n_reps: int = DEFAULT_BOOTSTRAP_REPS,
    ci: float = 0.95,
    seed: Optional[int] = DEFAULT_BOOTSTRAP_SEED,
    include_predictions: bool = True,
) -> Dict[str, Any]:
    """Evaluate an already-fitted pairwise probe on held-out pairs (plan 11.2).

    Separate from :func:`fit_logistic_probe` so the test labels cannot reach the
    ``C`` search (plan 13.4); this function never mutates ``fitted``.

    ``groups`` should be the ``pair_groups`` returned by
    :func:`make_pairwise_dataset`; with ``bootstrap=True`` a group bootstrap CI
    (plan 12.1) is added for balanced accuracy, resampling whole base scenes.
    """
    Q_test_f = as_float32(Q_test)
    y_test_a = np.asarray(y_test).reshape(-1).astype(np.int64)
    if Q_test_f.shape[0] != y_test_a.size:
        raise ValueError(f"Q_test has {Q_test_f.shape[0]} rows but y_test has {y_test_a.size}")
    weights = None if sample_weight is None else np.asarray(sample_weight, dtype=np.float64).reshape(-1)

    proba = np.asarray(fitted.estimator.predict_proba(Q_test_f))[:, 1].astype(np.float64)
    out: Dict[str, Any] = dict(
        pairwise_metrics(
            y_test_a,
            proba,
            log_ratio_true=log_ratio_true,
            log_ratio_pred=log_ratio_pred,
            sample_weight=weights,
        )
    )
    out["C"] = fitted.hyperparameter
    out["selection_source"] = fitted.selection_source
    if log_ratio_true is not None and log_ratio_pred is not None:
        out["pairwise_log_ratio_mae_unweighted"] = mae_log2(log_ratio_true, log_ratio_pred)

    if bootstrap:
        if groups is None:
            raise ValueError("group bootstrap requires `groups`; row-level bootstrap is forbidden (plan 12.1)")
        group_list = list(groups)
        if len(group_list) != y_test_a.size:
            raise ValueError(f"groups has length {len(group_list)} but y_test has {y_test_a.size} rows")

        def _balanced_accuracy(y_true: np.ndarray, y_score: np.ndarray) -> float:
            return balanced_accuracy(y_true, (y_score >= 0.5).astype(np.float64))

        result = group_bootstrap_ci(_balanced_accuracy, y_test_a, proba, group_list, n_reps=n_reps, ci=ci, seed=seed)
        out["balanced_accuracy_ci95_low"] = result.lo
        out["balanced_accuracy_ci95_high"] = result.hi
        out["bootstrap_n_reps"] = int(n_reps)
        out["bootstrap_seed"] = seed
    if groups is not None:
        out["n_base_groups"] = len(set(list(groups)))

    if include_predictions:
        out["y_score"] = proba
    return out
