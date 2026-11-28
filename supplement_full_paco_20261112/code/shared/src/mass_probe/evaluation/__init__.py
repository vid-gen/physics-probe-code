"""Metrics, group bootstrap, result tables, layer/time sweeps and figures.

Implemented: ``metrics`` (plan 11), ``bootstrap`` (plan 12), ``tables``
(plan 14.4/14.5), ``plots`` (plan 15).  Planned for later stages:
``timecourse``, ``layer_sweep``.
"""

from __future__ import annotations

from mass_probe.evaluation.bootstrap import (
    DEFAULT_BOOTSTRAP_REPS,
    DEFAULT_BOOTSTRAP_SEED,
    BootstrapResult,
    group_bootstrap_ci,
    group_bootstrap_indices,
    paired_group_bootstrap_diff,
    percentile_ci,
)
from mass_probe.evaluation.metrics import (
    balanced_accuracy,
    calibration_slope_intercept,
    counterfactual_group_metrics,
    group_slope,
    group_spearman,
    mae_log2,
    multiplicative_error_factor,
    pairwise_metrics,
    per_level_calibration,
    pre_collision_spread,
    r2_score_raw,
    regression_metrics,
    rmse_log2,
    spearman_rho,
)
from mass_probe.evaluation.plots import (
    movi_f8_shortcut_breakdown,
    movi_layer_curve,
    save_figure,
)
from mass_probe.evaluation.tables import (
    METRICS_COLUMNS,
    PREDICTION_COLUMNS,
    append_metrics_csv,
    save_predictions_parquet,
)

__all__ = [
    "DEFAULT_BOOTSTRAP_REPS",
    "DEFAULT_BOOTSTRAP_SEED",
    "METRICS_COLUMNS",
    "PREDICTION_COLUMNS",
    "BootstrapResult",
    "append_metrics_csv",
    "balanced_accuracy",
    "calibration_slope_intercept",
    "counterfactual_group_metrics",
    "group_bootstrap_ci",
    "group_bootstrap_indices",
    "group_slope",
    "group_spearman",
    "mae_log2",
    "movi_f8_shortcut_breakdown",
    "movi_layer_curve",
    "multiplicative_error_factor",
    "paired_group_bootstrap_diff",
    "pairwise_metrics",
    "per_level_calibration",
    "percentile_ci",
    "pre_collision_spread",
    "r2_score_raw",
    "regression_metrics",
    "rmse_log2",
    "save_figure",
    "save_predictions_parquet",
    "spearman_rho",
]
