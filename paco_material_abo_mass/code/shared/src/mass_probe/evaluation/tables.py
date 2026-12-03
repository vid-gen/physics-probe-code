"""Predictions and metrics result tables (execution plan sections 14.4 / 14.5).

Two writers with fixed schemas so that every stage of the project produces
tables a downstream script can read without guessing column names:

* ``results/predictions/{run_id}.parquet`` -- one row per evaluated sample
  (plan 14.4);
* ``results/metrics.csv`` -- one appended row per
  ``dataset x condition x model x layer x tau x representation x probe`` cell
  (plan 14.5).

Missing fields are written as ``None`` rather than dropped: a fixed schema is
what makes the layer x time heat-maps of section 15 concatenable.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Mapping, Optional, Sequence, Union

if TYPE_CHECKING:
    import pandas as pd

__all__ = [
    "METRICS_COLUMNS",
    "PREDICTION_COLUMNS",
    "append_metrics_csv",
    "build_prediction_rows",
    "metrics_row_from_result",
    "read_metrics_csv",
    "save_predictions_parquet",
]

PathLike = Union[str, Path]

PREDICTION_COLUMNS: Sequence[str] = (
    "run_id",
    "row_id",
    "base_scene_id",
    "mass_variant_id",
    "split",
    "condition",
    "layer",
    "tau",
    "representation",
    "y_true_log2_mass",
    "y_pred_log2_mass",
    "y_true_mass_kg",
    "y_pred_mass_kg",
    "residual_log2",
)

METRICS_COLUMNS: Sequence[str] = (
    "run_id",
    "dataset",
    "condition",
    "model",
    "layer",
    "tau",
    "representation",
    "probe",
    "alpha",
    "n_rows",
    "n_base_groups",
    "r2",
    "mae_log2",
    "rmse_log2",
    "multiplicative_error_factor",
    "spearman_rho",
    "ci95_low",
    "ci95_high",
    "selection_source",
)


def build_prediction_rows(
    run_id: str,
    rows: Union["pd.DataFrame", Sequence[Mapping[str, Any]]],
) -> "pd.DataFrame":
    """Coerce ``rows`` to the exact plan-14.4 schema.

    ``run_id`` is stamped on every row (overwriting any incoming value so a
    re-used frame cannot carry a stale id), ``residual_log2`` is filled in from
    ``y_true_log2_mass - y_pred_log2_mass`` when both are present, unknown
    columns are dropped and missing ones are added as ``None``.
    """
    import pandas as pd

    frame = rows.copy() if isinstance(rows, pd.DataFrame) else pd.DataFrame(list(rows))
    frame["run_id"] = run_id

    has_truth = "y_true_log2_mass" in frame.columns and "y_pred_log2_mass" in frame.columns
    if has_truth and ("residual_log2" not in frame.columns or frame["residual_log2"].isna().all()):
        frame["residual_log2"] = frame["y_true_log2_mass"] - frame["y_pred_log2_mass"]

    for column in PREDICTION_COLUMNS:
        if column not in frame.columns:
            frame[column] = None
    extra = [c for c in frame.columns if c not in PREDICTION_COLUMNS]
    if extra:
        return frame[list(PREDICTION_COLUMNS) + extra]
    return frame[list(PREDICTION_COLUMNS)]


def save_predictions_parquet(
    path: PathLike,
    run_id: str,
    rows_df: Union["pd.DataFrame", Sequence[Mapping[str, Any]]],
    drop_extra_columns: bool = False,
) -> Path:
    """Write the plan-14.4 predictions table for one run.

    Args:
        path: Destination ``.parquet`` file (parents are created).
        run_id: Run identifier stamped into the ``run_id`` column.
        rows_df: DataFrame or sequence of row dicts.
        drop_extra_columns: If True, keep only :data:`PREDICTION_COLUMNS`.

    Returns:
        The path written.
    """
    from mass_probe.utils.io import write_parquet

    frame = build_prediction_rows(run_id, rows_df)
    if drop_extra_columns:
        frame = frame[list(PREDICTION_COLUMNS)]
    return write_parquet(path, frame)


def append_metrics_csv(path: PathLike, metric_row_dict: Mapping[str, Any]) -> Path:
    """Append one row to the plan-14.5 metrics CSV, writing the header if new.

    Only :data:`METRICS_COLUMNS` are written, in order; absent keys become
    empty cells (``None``).  Unknown keys are ignored rather than silently
    changing the schema of a file other runs are appending to -- pass them via
    the predictions table or a run-config JSON instead.
    """
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not file_path.exists() or file_path.stat().st_size == 0

    row: Dict[str, Any] = {column: metric_row_dict.get(column, None) for column in METRICS_COLUMNS}
    with file_path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(METRICS_COLUMNS), extrasaction="ignore")
        if is_new:
            writer.writeheader()
        writer.writerow({k: ("" if v is None else v) for k, v in row.items()})
    return file_path


def read_metrics_csv(path: PathLike) -> "pd.DataFrame":
    """Read a metrics CSV back, with the plan-14.5 columns guaranteed present."""
    import pandas as pd

    frame = pd.read_csv(Path(path))
    for column in METRICS_COLUMNS:
        if column not in frame.columns:
            frame[column] = None
    return frame


def metrics_row_from_result(
    run_id: str,
    result: Mapping[str, Any],
    *,
    dataset: Optional[str] = None,
    condition: Optional[str] = None,
    model: Optional[str] = None,
    layer: Optional[Any] = None,
    tau: Optional[Any] = None,
    representation: Optional[str] = None,
    probe: Optional[str] = None,
    alpha: Optional[float] = None,
    selection_source: Optional[str] = None,
) -> Dict[str, Any]:
    """Assemble a plan-14.5 row from an :func:`evaluate_probe` result dict."""
    row: Dict[str, Any] = {column: None for column in METRICS_COLUMNS}
    row.update(
        run_id=run_id,
        dataset=dataset,
        condition=condition,
        model=model,
        layer=layer,
        tau=tau,
        representation=representation,
        probe=probe,
        alpha=alpha,
        selection_source=selection_source,
    )
    carried = (
        "n_rows",
        "n_base_groups",
        "r2",
        "mae_log2",
        "rmse_log2",
        "multiplicative_error_factor",
        "spearman_rho",
    )
    for key in carried:
        if key in result:
            row[key] = result[key]
    for source, target in (("r2_ci95_low", "ci95_low"), ("r2_ci95_high", "ci95_high")):
        if source in result:
            row[target] = result[source]
    return row
