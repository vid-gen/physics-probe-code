"""Probe models: ridge, pairwise logistic, MLP ceiling and baselines.

Implemented: ``base`` (shared container + selection rule), ``ridge`` (plan 8.1
primary probe, plus the plan-9.1 constant baseline and plan-9.2 shuffled-label
control), ``logistic`` (plan 8.2 / 7.5 pairwise probe), ``mlp`` (plan 8.3
non-linear ceiling).

The package-level rule everything here obeys: ``fit_*_probe`` functions take
train and validation only, so no hyper-parameter can be chosen on test
(plan 13.4).  Test evaluation is always a separate ``evaluate_*`` call.
"""

from __future__ import annotations

from mass_probe.probes.base import FittedProbe, as_float32, select_hyperparameter
from mass_probe.probes.logistic import (
    DEFAULT_C_VALUES,
    LogisticProbeConfig,
    PairwiseDataset,
    PairwiseIndex,
    evaluate_logistic_probe,
    fit_logistic_probe,
    make_pairwise_dataset,
    make_pairwise_index,
)
from mass_probe.probes.mlp import MLPProbeConfig, fit_mlp_probe
from mass_probe.probes.ridge import (
    DEFAULT_RIDGE_ALPHAS,
    DEFAULT_SHUFFLE_SEED,
    RidgeProbeConfig,
    ShuffledControlResult,
    append_metrics_csv,
    constant_baseline,
    evaluate_probe,
    fit_ridge_probe,
    save_predictions_parquet,
    shuffle_labels_by_group,
    shuffled_label_control,
)

__all__ = [
    "DEFAULT_C_VALUES",
    "DEFAULT_RIDGE_ALPHAS",
    "DEFAULT_SHUFFLE_SEED",
    "FittedProbe",
    "LogisticProbeConfig",
    "MLPProbeConfig",
    "PairwiseDataset",
    "PairwiseIndex",
    "RidgeProbeConfig",
    "ShuffledControlResult",
    "append_metrics_csv",
    "as_float32",
    "constant_baseline",
    "evaluate_logistic_probe",
    "evaluate_probe",
    "fit_logistic_probe",
    "fit_mlp_probe",
    "fit_ridge_probe",
    "make_pairwise_dataset",
    "make_pairwise_index",
    "save_predictions_parquet",
    "select_hyperparameter",
    "shuffle_labels_by_group",
    "shuffled_label_control",
]
