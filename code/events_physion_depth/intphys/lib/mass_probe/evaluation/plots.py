"""Result figures (execution plan section 15).

Every figure obeys the plan's output contract: **PNG and PDF plus the source
table** (``.csv``) it was drawn from, so a number in a paper figure can always
be traced back to a row of ``results/metrics/*_details.parquet``.

Two Stage-3 figures live here:

* :func:`movi_layer_curve` -- the "output layer curve" of Stage 3 (plan 18):
  test ``R^2`` against the extracted layer for the three random-split
  representations M1 (target-mask pooled), M2 (CLS) and M3 (background pooled),
  with group-bootstrap 95% intervals.
* :func:`movi_f8_shortcut_breakdown` -- plan F8, "MOVi shortcut breakdown":
  random split against every held-out direction of M4/M5/M6, with the
  handcrafted nuisance baseline (M0) and the constant baseline as reference
  lines.

Matplotlib is imported lazily and forced onto the ``Agg`` backend: these run on
a headless cluster node.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

if TYPE_CHECKING:
    import pandas as pd

__all__ = [
    "HELD_OUT_ORDER",
    "PILOT_REFERENCE_STYLE",
    "REPRESENTATION_LABELS",
    "kubric_pilot_distance_curve",
    "kubric_pilot_heatmap",
    "kubric_pilot_pairwise_bars",
    "kubric_pilot_r2_vs_tau",
    "movi_f8_shortcut_breakdown",
    "movi_layer_curve",
    "save_figure",
]

PathLike = Union[str, Path]

REPRESENTATION_LABELS: Dict[str, Tuple[str, str, str]] = {
    "M1": ("M1  target-mask pooled", "#1f77b4", "o"),
    "M2": ("M2  CLS token", "#d62728", "s"),
    "M3": ("M3  background pooled", "#7f7f7f", "^"),
}

HELD_OUT_ORDER: Sequence[Tuple[str, str]] = (
    ("M4", "material_heldout_test_metal"),
    ("M4", "material_heldout_test_rubber"),
    ("M5", "shape_heldout_test_cube"),
    ("M5", "shape_heldout_test_cylinder"),
    ("M5", "shape_heldout_test_sphere"),
    ("M6", "size_heldout_test_small"),
    ("M6", "size_heldout_test_large"),
)


def _pyplot():
    """Import pyplot with the headless backend selected."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def save_figure(fig, out_dir: PathLike, stem: str, table: Optional["pd.DataFrame"] = None) -> Dict[str, str]:
    """Write ``fig`` as PNG **and** PDF, plus its source ``table`` as CSV.

    Returns:
        ``{"png": ..., "pdf": ..., "csv": ...}`` absolute paths (``csv`` absent
        when no table was given).
    """
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    written: Dict[str, str] = {}
    for suffix in ("png", "pdf"):
        path = directory / f"{stem}.{suffix}"
        fig.savefig(path, dpi=200, bbox_inches="tight")
        written[suffix] = str(path)
    if table is not None:
        csv_path = directory / f"{stem}.csv"
        table.to_csv(csv_path, index=False)
        written["csv"] = str(csv_path)
    return written


def _finite(value: Any) -> float:
    """``float(value)`` with ``None``/missing mapped to ``nan``."""
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return out


def _column(by_layer: Dict[str, Any], layers: Sequence[str], name: str) -> np.ndarray:
    """``name`` for every layer in ``layers``, with ``nan`` where a row is absent."""
    return np.asarray([_finite(by_layer[layer].get(name)) if layer in by_layer else np.nan for layer in layers])


def movi_layer_curve(
    records: Union["pd.DataFrame", Sequence[Dict[str, Any]]],
    out_dir: PathLike,
    stem: str = "movi_layer_curve",
    experiments: Sequence[str] = ("M1", "M2", "M3"),
    constant_r2: Optional[float] = None,
    bootstrap_reps: int = 1000,
    title: str = "MOVi-A apparent-mass sanity check: test $R^2$ by layer (DINOv3 ViT-B/16)",
) -> Dict[str, str]:
    """Test ``R^2`` against layer for the random-split experiments.

    Args:
        records: The metric records of one :func:`run_movi_sanity` call.
        out_dir: ``results/figures/movi_sanity``.
        stem: File stem shared by the PNG, PDF and CSV.
        experiments: Which random-split experiments to draw, in legend order.
        constant_r2: Constant-baseline test ``R^2`` drawn as a reference line.
        title: Figure title.

    Returns:
        The paths written, as :func:`save_figure` reports them.
    """
    import pandas as pd

    plt = _pyplot()
    frame = records if isinstance(records, pd.DataFrame) else pd.DataFrame(list(records))
    subset = frame[(frame["condition"] == "random_split") & (frame["experiment"].isin(list(experiments)))]
    if subset.empty:
        raise ValueError("no random-split records for the requested experiments")

    layers = sorted({str(layer) for layer in subset["layer"].dropna()})
    x_positions = np.arange(len(layers), dtype=np.float64)

    table_rows: List[Dict[str, Any]] = []
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for experiment in experiments:
        rows = subset[subset["experiment"] == experiment]
        if rows.empty:
            continue
        by_layer = {str(row["layer"]): row for _, row in rows.iterrows()}
        label, colour, marker = REPRESENTATION_LABELS.get(experiment, (experiment, None, "o"))
        y = _column(by_layer, layers, "r2")
        lo = _column(by_layer, layers, "r2_ci95_low")
        hi = _column(by_layer, layers, "r2_ci95_high")
        ax.plot(x_positions, y, marker=marker, color=colour, label=label, linewidth=1.8, markersize=6)
        ax.fill_between(x_positions, lo, hi, color=colour, alpha=0.15, linewidth=0)
        for position, layer in enumerate(layers):
            if layer not in by_layer:
                continue
            row = by_layer[layer]
            table_rows.append(
                {
                    "experiment": experiment,
                    "representation": row.get("representation"),
                    "layer": layer,
                    "test_r2": _finite(row["r2"]),
                    "test_r2_ci95_low": _finite(row.get("r2_ci95_low")),
                    "test_r2_ci95_high": _finite(row.get("r2_ci95_high")),
                    "test_mae_log2": _finite(row.get("mae_log2")),
                    "test_mae_log2_ci95_low": _finite(row.get("mae_log2_ci95_low")),
                    "test_mae_log2_ci95_high": _finite(row.get("mae_log2_ci95_high")),
                    "test_spearman_rho": _finite(row.get("spearman_rho")),
                    "test_spearman_rho_ci95_low": _finite(row.get("spearman_rho_ci95_low")),
                    "test_spearman_rho_ci95_high": _finite(row.get("spearman_rho_ci95_high")),
                    "val_mae_log2": _finite(row.get("val_mae_log2")),
                    "val_r2": _finite(row.get("val_r2")),
                    "alpha": _finite(row.get("alpha")),
                    "n_rows": row.get("n_rows"),
                    "n_base_groups": row.get("n_base_groups"),
                    "x_position": float(position),
                }
            )

    ax.axhline(0.0, color="black", linewidth=0.8, linestyle="-")
    if constant_r2 is not None and np.isfinite(constant_r2):
        ax.axhline(
            float(constant_r2),
            color="#2ca02c",
            linewidth=1.2,
            linestyle=":",
            label=f"constant baseline ({constant_r2:+.3f})",
        )
    ax.set_xticks(x_positions)
    ax.set_xticklabels(layers)
    ax.set_xlabel("DINOv3 ViT-B/16 block (1-based report name)")
    ax.set_ylabel("test $R^2$ (log$_2$ mass)")
    ax.set_title(title, fontsize=10.5)
    ax.grid(True, alpha=0.25, linewidth=0.6)
    ax.legend(loc="lower right", fontsize=8.5, framealpha=0.9)
    fig.text(
        0.005,
        -0.02,
        f"Shaded band: 95% group bootstrap CI ({bootstrap_reps} reps, unit = video_key). "
        "Apparent-mass readout only: MOVi-A mass is a deterministic function of (shape, size, material).",
        fontsize=7,
        va="top",
    )
    written = save_figure(fig, out_dir, stem, pd.DataFrame(table_rows))
    plt.close(fig)
    return written


def _select_layer_on_validation(rows: "pd.DataFrame") -> Optional["pd.Series"]:
    """Pick the row with the lowest **validation** ``MAE_log2`` (plan 13.4)."""
    usable = rows[rows["val_mae_log2"].notna()]
    if usable.empty:
        return None
    return usable.loc[usable["val_mae_log2"].astype(float).idxmin()]


def movi_f8_shortcut_breakdown(
    records: Union["pd.DataFrame", Sequence[Dict[str, Any]]],
    out_dir: PathLike,
    stem: str = "movi_f8_shortcut_breakdown",
    include_video_disjoint: bool = True,
    nuisance_r2: Optional[float] = None,
    constant_r2: Optional[float] = None,
    bootstrap_reps: int = 1000,
    title: str = "F8  MOVi-A shortcut breakdown: apparent-mass $R^2$ under attribute hold-out",
) -> Dict[str, str]:
    """Plan F8: random split vs. each held-out direction of M4/M5/M6.

    Every bar uses the layer selected on **that condition's own validation
    split** (the retained-attribute validation rows for a held-out direction),
    so no bar is chosen with test data.  The selected layer is printed under the
    bar and stored in the CSV.

    Args:
        records: The metric records of one :func:`run_movi_sanity` call.
        out_dir: ``results/figures/movi_sanity``.
        stem: File stem shared by the PNG, PDF and CSV.
        include_video_disjoint: Also draw the hatched "video-disjoint test rows
            only" variant of each held-out direction.
        nuisance_r2: M0 test ``R^2`` drawn as a reference line.
        constant_r2: Constant-baseline test ``R^2`` drawn as a reference line.
        title: Figure title.
    """
    import pandas as pd

    plt = _pyplot()
    frame = records if isinstance(records, pd.DataFrame) else pd.DataFrame(list(records))

    wanted: List[Tuple[str, str, bool]] = [("M1", "random_split", False)]
    for experiment, condition in HELD_OUT_ORDER:
        wanted.append((experiment, condition, False))
        if include_video_disjoint:
            wanted.append((experiment, f"{condition}_videodisjoint", True))

    table_rows: List[Dict[str, Any]] = []
    for experiment, condition, is_disjoint in wanted:
        rows = frame[(frame["experiment"] == experiment) & (frame["condition"] == condition)]
        if rows.empty:
            continue
        best = _select_layer_on_validation(rows)
        if best is None:
            continue
        table_rows.append(
            {
                "experiment": experiment,
                "condition": condition,
                "held_out_attribute": best.get("held_out_attribute"),
                "held_out_value": best.get("held_out_value"),
                "video_disjoint_test": bool(is_disjoint),
                "selected_layer": best.get("layer"),
                "layer_selection_source": "validation_mae_log2_within_condition",
                "test_r2": _finite(best.get("r2")),
                "test_r2_ci95_low": _finite(best.get("r2_ci95_low")),
                "test_r2_ci95_high": _finite(best.get("r2_ci95_high")),
                "test_mae_log2": _finite(best.get("mae_log2")),
                "test_spearman_rho": _finite(best.get("spearman_rho")),
                "val_mae_log2": _finite(best.get("val_mae_log2")),
                "alpha": _finite(best.get("alpha")),
                "n_rows": best.get("n_rows"),
                "n_base_groups": best.get("n_base_groups"),
                "n_train": best.get("n_train"),
                "n_val": best.get("n_val"),
            }
        )
    if not table_rows:
        raise ValueError("no F8 records found; run the held-out experiments first")

    table = pd.DataFrame(table_rows)
    x_positions = np.arange(len(table), dtype=np.float64)
    values = table["test_r2"].to_numpy(dtype=np.float64)
    lo = table["test_r2_ci95_low"].to_numpy(dtype=np.float64)
    hi = table["test_r2_ci95_high"].to_numpy(dtype=np.float64)
    errors = np.vstack([np.clip(values - lo, 0.0, None), np.clip(hi - values, 0.0, None)])

    palette = {"M1": "#1f77b4", "M4": "#ff7f0e", "M5": "#9467bd", "M6": "#8c564b"}
    colours = [palette.get(str(e), "#666666") for e in table["experiment"]]
    hatches = ["//" if flag else "" for flag in table["video_disjoint_test"]]

    fig, ax = plt.subplots(figsize=(11.5, 5.6))
    bars = ax.bar(x_positions, values, yerr=errors, capsize=3, color=colours, edgecolor="black", linewidth=0.6)
    for bar, hatch in zip(bars, hatches):
        if hatch:
            bar.set_hatch(hatch)
            bar.set_alpha(0.75)

    ax.set_yscale("symlog", linthresh=1.0, linscale=1.4)
    ticks = [-20.0, -10.0, -5.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0]
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{t:g}" for t in ticks])
    finite = values[np.isfinite(values)]
    ax.set_ylim(min(-25.0, float(np.min(finite)) * 1.3) if finite.size else -25.0, 1.35)

    if nuisance_r2 is not None and np.isfinite(nuisance_r2):
        ax.axhline(
            float(nuisance_r2),
            color="#111111",
            linestyle="--",
            linewidth=1.2,
            label=f"M0 handcrafted nuisance, random split ({nuisance_r2:+.3f})",
        )
    if constant_r2 is not None and np.isfinite(constant_r2):
        ax.axhline(
            float(constant_r2),
            color="#2ca02c",
            linestyle=":",
            linewidth=1.4,
            label=f"constant baseline ({constant_r2:+.3f})",
        )
    ax.axhline(0.0, color="black", linewidth=0.9)

    labels = []
    for _, row in table.iterrows():
        if row["condition"] == "random_split":
            head = "random split"
        else:
            head = str(row["held_out_value"])
            if row["video_disjoint_test"]:
                head += " (vd)"
        labels.append(f"{row['experiment']}  {head}\n[{row['selected_layer']}]")
    ax.set_xticks(x_positions)
    ax.set_xticklabels(labels, fontsize=7.6, rotation=45, ha="right", rotation_mode="anchor")
    for position, value in zip(x_positions, values):
        if not np.isfinite(value):
            continue
        ax.annotate(
            f"{value:+.2f}",
            (position, value),
            textcoords="offset points",
            xytext=(0, 7 if value >= 0 else 8),
            ha="center",
            va="bottom",
            fontsize=6.8,
            bbox=None if value >= 0 else dict(boxstyle="square,pad=0.12", fc="white", ec="none", alpha=0.75),
        )

    ax.set_ylabel("test $R^2$ (log$_2$ mass), symlog scale")
    ax.set_xlabel("experiment and held-out attribute value (the value that forms the TEST set)")
    ax.set_title(title, fontsize=11)
    ax.grid(True, axis="y", alpha=0.25, linewidth=0.6)
    ax.legend(loc="lower left", fontsize=8.5, framealpha=0.9)
    fig.text(
        0.005,
        -0.11,
        "Bars: DINOv3 ViT-B/16 target-mask pooled features, ridge, layer chosen on each condition's own validation "
        f"split; error bars are 95% group bootstrap CIs ({bootstrap_reps} reps, unit = video_key).\n"
        "'(vd)' = hatched video-disjoint variant: test rows whose video contributed no training row. "
        "y is symlog (linear within |R^2| <= 1, logarithmic outside).\n"
        "Each held-out bar is evaluated on a different test population than the random split, so read it against the "
        "0 line, not against the random-split bar.",
        fontsize=7,
        va="top",
    )
    written = save_figure(fig, out_dir, stem, table)
    plt.close(fig)
    return written


PILOT_REFERENCE_STYLE: Dict[str, Tuple[str, str, str]] = {
    "oracle_kinematic": ("kinematic oracle (plan 9.4)", "#2ca02c", "s"),
    "baseline_pixel_geometry": ("pixel/geometry baseline (plan 9.5)", "#ff7f0e", "^"),
}


def _pilot_pivot(frame: "pd.DataFrame", representation: str, value: str = "r2") -> "pd.DataFrame":
    """``layer x tau`` table of one metric for one representation."""
    subset = frame[frame["representation"] == representation]
    if subset.empty:
        raise ValueError(f"no rows with representation={representation!r}")
    table = subset.pivot_table(index="layer", columns="tau", values=value, aggfunc="first")
    return table.sort_index().sort_index(axis=1)


def kubric_pilot_heatmap(
    records: Union["pd.DataFrame", Sequence[Dict[str, Any]]],
    out_dir: PathLike,
    representation: str,
    stem: str,
    title: str,
    vmin: float = -0.5,
    vmax: float = 1.0,
) -> Dict[str, str]:
    """F1: test ``R^2`` as a layer x relative-time heat map.

    The colour scale is *diverging around zero* and clipped at ``vmin``: with
    four test groups a badly fitted cell can reach large negative ``R^2``, and
    letting it set the scale would flatten every informative cell to one colour.
    Clipped cells keep their printed number, so nothing is hidden.
    """
    import pandas as pd

    plt = _pyplot()
    frame = records if isinstance(records, pd.DataFrame) else pd.DataFrame(list(records))
    table = _pilot_pivot(frame, representation)
    values = table.to_numpy(dtype=np.float64)

    fig, ax = plt.subplots(figsize=(1.05 + 0.52 * table.shape[1], 1.6 + 0.42 * table.shape[0]))
    mesh = ax.imshow(
        np.clip(values, vmin, vmax), aspect="auto", cmap="RdBu_r", vmin=vmin, vmax=vmax, interpolation="nearest"
    )
    ax.set_xticks(np.arange(table.shape[1]))
    ax.set_xticklabels([f"{int(t):+d}" for t in table.columns], fontsize=8)
    ax.set_yticks(np.arange(table.shape[0]))
    ax.set_yticklabels([str(layer) for layer in table.index], fontsize=8)
    ax.set_xlabel(r"relative frame $\tau$ (0 = first contact)")
    ax.set_ylabel("DINOv3 ViT-B/16 layer")
    ax.set_title(title, fontsize=10)
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            value = values[i, j]
            if not np.isfinite(value):
                continue
            shade = abs(np.clip(value, vmin, vmax)) / max(abs(vmin), abs(vmax))
            ax.text(
                j,
                i,
                f"{value:+.2f}".replace("+0.", "+.").replace("-0.", "-."),
                ha="center",
                va="center",
                fontsize=6.2,
                color="white" if shade > 0.62 else "black",
            )
    taus = [int(t) for t in table.columns]
    if 0 in taus:
        ax.axvline(taus.index(0) - 0.5, color="black", linewidth=1.4)
    fig.colorbar(mesh, ax=ax, fraction=0.025, pad=0.015, label=f"test $R^2$ (clipped to [{vmin}, {vmax}])")
    long_table = table.reset_index().melt(id_vars="layer", var_name="tau", value_name="r2")
    written = save_figure(fig, out_dir, stem, long_table)
    plt.close(fig)
    return written


def kubric_pilot_r2_vs_tau(
    records: Union["pd.DataFrame", Sequence[Dict[str, Any]]],
    out_dir: PathLike,
    selected_layer: str,
    stem: str = "t2_best_layer_r2_vs_tau",
    primary_representation: str = "t2_temporal_delta",
    shuffled_band: Optional[Tuple[float, float]] = None,
    bootstrap_reps: int = 500,
    title: str = "Temporal-delta mass decoding vs relative time (Kubric pilot, 4 test groups)",
) -> Dict[str, str]:
    """F2/F6: the primary curve with its oracle, pixel and shuffled references."""
    import pandas as pd

    plt = _pyplot()
    frame = records if isinstance(records, pd.DataFrame) else pd.DataFrame(list(records))

    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    table_rows: List[Dict[str, Any]] = []

    primary = frame[(frame["representation"] == primary_representation) & (frame["layer"] == selected_layer)]
    primary = primary.sort_values("tau")
    ax.plot(
        primary["tau"],
        primary["r2"],
        marker="o",
        color="#1f77b4",
        linewidth=1.9,
        label=f"DINOv3 temporal delta, {selected_layer} (layer chosen on val)",
    )
    ax.fill_between(primary["tau"], primary["ci95_low"], primary["ci95_high"], color="#1f77b4", alpha=0.15, linewidth=0)
    for _, row in primary.iterrows():
        table_rows.append({"curve": f"t2_{selected_layer}", **{k: row[k] for k in ("tau", "r2", "ci95_low", "ci95_high")}})

    for representation, (label, colour, marker) in PILOT_REFERENCE_STYLE.items():
        rows = frame[frame["representation"] == representation].sort_values("tau")
        if rows.empty:
            continue
        ax.plot(rows["tau"], rows["r2"], marker=marker, color=colour, linewidth=1.5, markersize=4.5, label=label)
        ax.fill_between(rows["tau"], rows["ci95_low"], rows["ci95_high"], color=colour, alpha=0.12, linewidth=0)
        for _, row in rows.iterrows():
            table_rows.append(
                {"curve": representation, **{k: row[k] for k in ("tau", "r2", "ci95_low", "ci95_high")}}
            )

    if shuffled_band is not None:
        ax.axhspan(shuffled_band[0], shuffled_band[1], color="#7f7f7f", alpha=0.22, linewidth=0)
        ax.plot([], [], color="#7f7f7f", alpha=0.5, linewidth=8, label="shuffled-label control, 2.5-97.5 pct (20 seeds)")

    ax.axhline(0.0, color="black", linewidth=0.9, linestyle="--", label="constant baseline ($R^2 = 0$)")
    ax.axvline(-0.5, color="black", linewidth=1.2)
    ax.set_xlabel(r"relative frame $\tau$ (0 = first contact)")
    ax.set_ylabel("test $R^2$ (log$_2$ target mass)")
    ax.set_title(title, fontsize=11)
    ax.grid(True, alpha=0.25, linewidth=0.6)
    ax.legend(loc="lower right", fontsize=8)
    fig.text(
        0.005,
        -0.06,
        "Shaded bands are 95% group bootstrap CIs "
        f"({bootstrap_reps} reps, unit = base_scene_id, only 4 test groups -- read them as wide).\n"
        r"$\tau < 0$ frames are pixel-identical across the five mass variants by construction, so every curve is "
        "pinned at 0 there (H0 negative control).",
        fontsize=7,
        va="top",
    )
    written = save_figure(fig, out_dir, stem, pd.DataFrame(table_rows))
    plt.close(fig)
    return written


def kubric_pilot_distance_curve(
    summary: "pd.DataFrame",
    out_dir: PathLike,
    stem: str = "t4_variant_feature_distance",
    title: str = "T4: feature distance between the mass variants of one scene (plan 7.6)",
) -> Dict[str, str]:
    """F7: mean pair-state L2 distance and its dose-response, against ``tau``."""
    plt = _pyplot()
    layers = sorted(summary["layer"].astype(str).unique())
    colours = plt.cm.viridis(np.linspace(0.08, 0.88, len(layers)))

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.2))
    for layer, colour in zip(layers, colours):
        rows = summary[summary["layer"].astype(str) == layer].sort_values("tau")
        axes[0].plot(rows["tau"], rows["mean_l2_distance"], marker="o", markersize=4, color=colour, label=layer)
        axes[1].plot(
            rows["tau"], rows["spearman_distance_vs_log_ratio"], marker="o", markersize=4, color=colour, label=layer
        )
    for axis, ylabel, title_text in (
        (axes[0], r"mean $\|z(m_a) - z(m_b)\|_2$", "magnitude of the response"),
        (axes[1], r"Spearman$(D, |\log_2(m_a/m_b)|)$", "dose-response ordering"),
    ):
        axis.axvline(-0.5, color="black", linewidth=1.2)
        axis.set_xlabel(r"relative frame $\tau$")
        axis.set_ylabel(ylabel)
        axis.set_title(title_text, fontsize=10)
        axis.grid(True, alpha=0.25, linewidth=0.6)
    axes[1].axhline(0.0, color="black", linewidth=0.8, linestyle="--")
    axes[0].legend(fontsize=8, title="layer", title_fontsize=8)
    fig.suptitle(title, fontsize=11)
    fig.text(
        0.005,
        -0.02,
        r"Pair state $z = [h_{target}, h_{reference}]$, all 20 base groups, 10 unordered variant pairs each; "
        r"no probe is trained. Spearman is undefined while every distance is exactly 0 ($\tau < 0$).",
        fontsize=7,
        va="top",
    )
    fig.tight_layout()
    written = save_figure(fig, out_dir, stem, summary)
    plt.close(fig)
    return written


def kubric_pilot_pairwise_bars(
    records: Union["pd.DataFrame", Sequence[Dict[str, Any]]],
    out_dir: PathLike,
    stem: str = "t3_pairwise_balanced_accuracy",
    bootstrap_reps: int = 500,
    title: str = "T3: pairwise 'which variant is heavier', before vs after the collision",
) -> Dict[str, str]:
    """Balanced accuracy of the plan-7.5 pairwise probe, per layer and ``tau``."""
    import pandas as pd

    plt = _pyplot()
    frame = records if isinstance(records, pd.DataFrame) else pd.DataFrame(list(records))
    subset = frame[frame["representation"] == "t3_pairwise"].copy()
    if subset.empty:
        raise ValueError("no t3_pairwise rows")
    layers = sorted(subset["layer"].astype(str).unique())
    taus = sorted(int(t) for t in subset["tau"].unique())
    width = 0.8 / max(len(taus), 1)
    positions = np.arange(len(layers), dtype=np.float64)

    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    palette = {taus[0]: "#7f7f7f", taus[-1]: "#1f77b4"}
    for offset, tau in enumerate(taus):
        rows = subset[subset["tau"] == tau].copy()
        rows["layer"] = rows["layer"].astype(str)
        by_layer = {row["layer"]: row for _, row in rows.iterrows()}
        values = np.asarray([_finite(by_layer[layer]["balanced_accuracy"]) if layer in by_layer else np.nan for layer in layers])
        lo = np.asarray([_finite(by_layer[layer]["ci95_low"]) if layer in by_layer else np.nan for layer in layers])
        hi = np.asarray([_finite(by_layer[layer]["ci95_high"]) if layer in by_layer else np.nan for layer in layers])
        x = positions + (offset - (len(taus) - 1) / 2.0) * width
        label = rf"$\tau = {tau:+d}$" + (" (pre-collision control)" if tau < 0 else " (post-collision)")
        ax.bar(x, values, width=width * 0.92, color=palette.get(tau, "#d62728"), label=label)
        ax.errorbar(
            x, values, yerr=[values - lo, hi - values], fmt="none", ecolor="black", elinewidth=0.9, capsize=2.5
        )
        for xi, value in zip(x, values):
            if np.isfinite(value):
                ax.annotate(f"{value:.2f}", (xi, value), textcoords="offset points", xytext=(0, 3), ha="center", fontsize=7)

    ax.axhline(0.5, color="black", linewidth=1.0, linestyle="--", label="chance (0.50)")
    ax.set_xticks(positions)
    ax.set_xticklabels(layers)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("DINOv3 ViT-B/16 layer")
    ax.set_ylabel("test balanced accuracy")
    ax.set_title(title, fontsize=11)
    ax.grid(True, axis="y", alpha=0.25, linewidth=0.6)
    ax.legend(loc="lower left", fontsize=8, ncol=2)
    fig.text(
        0.005,
        -0.08,
        r"Pairs are drawn within one base_scene_id, both directions, weighted $1/n_{pairs}$ (plan 7.5). "
        f"Error bars: 95% group bootstrap CI ({bootstrap_reps} reps, unit = base_scene_id).\n"
        r"At $\tau = -2$ the two variants are the same image, so $q = z_a - z_b = 0$ exactly and the probe cannot "
        "do better than chance by construction.",
        fontsize=7,
        va="top",
    )
    written = save_figure(fig, out_dir, stem, subset)
    plt.close(fig)
    return written
