"""Shared plumbing for every probe: fitted-probe container and selection rules.

Two things are shared by the ridge, logistic and MLP probes and are therefore
factored out here:

* :class:`FittedProbe` -- what a ``fit_*_probe`` returns.  It holds the fitted
  estimator, the hyper-parameter chosen **on validation only**, the full
  validation curve (so the choice is auditable) and the train/val metrics.  It
  deliberately holds **no test data and no test metrics**: test evaluation is a
  separate function, which is what makes the plan-13.4 "no hyper-parameter
  leakage" rule enforceable at the API level rather than by convention.
* :func:`select_hyperparameter` -- the plan-8.1 selection rule: minimise the
  validation ``MAE_log2``, and break numerical ties toward the *more strongly
  regularised* model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

__all__ = [
    "FittedProbe",
    "as_float32",
    "select_hyperparameter",
]

ArrayLike = Union[Sequence[float], np.ndarray]


def as_float32(X: ArrayLike) -> np.ndarray:
    """Return ``X`` as a 2-D C-contiguous float32 array.

    Feature stores keep activations in float16/bfloat16 to save disk (plan
    14.2); every probe upcasts to float32 before fitting (plan 8.1) because
    ``StandardScaler`` and the least-squares solvers accumulate badly in
    half precision.  float64 input is *down*-cast for the same reason the
    stores are half: 24 layers x 13 time points x thousands of rows is a lot of
    memory, and float32 is ample for a linear probe.
    """
    array = np.asarray(X)
    if array.dtype != np.float32:
        array = array.astype(np.float32, copy=False)
    if array.ndim == 1:
        array = array.reshape(-1, 1)
    if array.ndim != 2:
        raise ValueError(f"expected a 2-D feature matrix, got shape {array.shape}")
    return np.ascontiguousarray(array)


def select_hyperparameter(
    params: Sequence[float],
    scores: Sequence[float],
    rel_tol: float = 1e-12,
    prefer: str = "larger",
) -> Tuple[int, float]:
    """Pick the hyper-parameter with the lowest validation ``score``.

    Implements plan 8.1 steps 2-4:

    * the winner is the minimum validation score (``MAE_log2``);
    * scores within ``rel_tol`` of the winner count as **tied** -- the
      threshold is ``best + rel_tol * max(|best|, 1.0)``, i.e. relative to the
      best score with an absolute floor so that a best score of exactly 0 still
      behaves sensibly;
    * among ties the *more strongly regularised* model wins.  For ridge that
      means the **larger** ``alpha`` (``prefer="larger"``, the plan's explicit
      rule).  For logistic regression ``C`` is the inverse regularisation
      strength, so the same principle means the **smaller** ``C``
      (``prefer="smaller"``) -- the plan does not spell out a tie rule for
      ``C``, and choosing the simpler model is the conservative reading.

    ``nan`` scores (degenerate fits) are excluded; if every score is ``nan`` a
    ``ValueError`` is raised rather than returning an arbitrary index.

    Returns:
        ``(index, param)`` of the selected entry.
    """
    if len(params) != len(scores):
        raise ValueError(f"params and scores must have equal length, got {len(params)} and {len(scores)}")
    if len(params) == 0:
        raise ValueError("params is empty")
    if prefer not in ("larger", "smaller"):
        raise ValueError(f"prefer must be 'larger' or 'smaller', got {prefer!r}")

    score_array = np.asarray(scores, dtype=np.float64)
    param_array = np.asarray(params, dtype=np.float64)
    finite = np.isfinite(score_array)
    if not np.any(finite):
        raise ValueError("all validation scores are nan/inf; cannot select a hyper-parameter")

    best = float(np.min(score_array[finite]))
    threshold = best + rel_tol * max(abs(best), 1.0)
    tied = np.where(finite & (score_array <= threshold))[0]
    chooser = np.argmax if prefer == "larger" else np.argmin
    winner = int(tied[int(chooser(param_array[tied]))])
    return winner, float(param_array[winner])


@dataclass
class FittedProbe:
    """A probe fitted on train, with its hyper-parameter chosen on validation.

    Attributes:
        estimator: The fitted object exposing ``predict`` (an sklearn
            ``Pipeline`` for ridge/logistic, a thin torch wrapper for the MLP).
        hyperparameter: The selected value (``alpha``, ``C`` or best epoch).
        hyperparameter_name: ``"alpha"`` / ``"C"`` / ``"epoch"``.
        val_curve: One dict per candidate, always including the candidate value
            and its validation score, so the selection can be replotted and
            audited after the fact.
        train_metrics / val_metrics: Metrics on the fitting and the selection
            split.  **Test metrics are never stored here** -- see
            :func:`mass_probe.probes.ridge.evaluate_probe`.
        selection_source: Human-readable description of what the choice was
            made on, written straight into the plan-14.5 ``selection_source``
            column.
    """

    estimator: Any
    hyperparameter: float
    hyperparameter_name: str = "alpha"
    val_curve: List[Dict[str, Any]] = field(default_factory=list)
    train_metrics: Dict[str, Any] = field(default_factory=dict)
    val_metrics: Dict[str, Any] = field(default_factory=dict)
    n_train: int = 0
    n_val: int = 0
    n_features: int = 0
    config: Any = None
    selection_source: str = "validation_mae_log2"
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def alpha(self) -> Optional[float]:
        """The selected ridge ``alpha`` (``None`` for non-ridge probes)."""
        return self.hyperparameter if self.hyperparameter_name == "alpha" else None

    @property
    def C(self) -> Optional[float]:
        """The selected logistic ``C`` (``None`` for non-logistic probes)."""
        return self.hyperparameter if self.hyperparameter_name == "C" else None

    @property
    def pipeline(self) -> Any:
        """Alias of :attr:`estimator` for the sklearn pipelines."""
        return self.estimator

    def predict(self, X: ArrayLike) -> np.ndarray:
        """Predict for ``X`` (upcast to float32 first, as at fit time)."""
        return np.asarray(self.estimator.predict(as_float32(X)))

    def predict_proba(self, X: ArrayLike) -> np.ndarray:
        """Class probabilities, for classifier probes only."""
        if not hasattr(self.estimator, "predict_proba"):
            raise AttributeError(f"{type(self.estimator).__name__} has no predict_proba")
        return np.asarray(self.estimator.predict_proba(as_float32(X)))

    def decision_scores(self, X: ArrayLike) -> np.ndarray:
        """Score for the positive class: ``predict_proba[:, 1]`` when available."""
        proba = self.predict_proba(X)
        return np.asarray(proba[:, 1], dtype=np.float64)

    def val_curve_values(self, key: str = "val_mae_log2") -> np.ndarray:
        """The validation curve as an array, for plotting or assertions."""
        return np.asarray([entry.get(key, np.nan) for entry in self.val_curve], dtype=np.float64)

    def summary(self) -> Dict[str, Any]:
        """Flat dict of the selection outcome, for logging."""
        return {
            self.hyperparameter_name: self.hyperparameter,
            "selection_source": self.selection_source,
            "n_train": self.n_train,
            "n_val": self.n_val,
            "n_features": self.n_features,
            "train_mae_log2": self.train_metrics.get("mae_log2"),
            "val_mae_log2": self.val_metrics.get("mae_log2"),
        }
