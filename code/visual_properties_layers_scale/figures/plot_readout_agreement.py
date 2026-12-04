"""Draw Figure 2 from paired final-block linear and MLP scores."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.lines import Line2D
from matplotlib.markers import MarkerStyle
from matplotlib.ticker import FormatStrFormatter
from scipy.stats import pearsonr, rankdata, spearmanr


MODELS = (
    ("DINOv3 ViT-L/16", "DINOv3-L", "#4E79A7", "o"),
    ("V-JEPA 2.1 ViT-L", "V-JEPA 2.1-L", "#D87952", "s"),
    ("Qwen3-VL-8B (visual)", "Qwen3-VL-8B", "#3A9689", "^"),
    ("LTX-2.5", "LTX-2.5", "#B58B2A", "D"),
    ("VGGT-1B", "VGGT-1B", "#8B6EAF", "P"),
    ("Cosmos-Predict2.5-2B", "Cosmos-2.5-2B", "#BE6A93", "X"),
)
PANELS = (
    ("mass", "(a) Mass", "Ridge · MAE ↓", "MLP · MAE ↓",
     (.53, 1.72), (.40, 1.25), (1., 1.5), (.6, .9, 1.2)),
    ("material", "(b) Material", "LDA · Balanced accuracy ↑", "MLP · Balanced accuracy ↑",
     (.47, .91), (.50, .96), (.6, .75), (.6, .75, .9)),
    ("speed_mean", "(c) Mean speed", r"Ridge · $R^2$ ↑", r"MLP · $R^2$ ↑",
     (.9855, 1.0015), (.9883, 1.0001), (.990, .996), (.992, .996, 1.)),
    ("friction", "(d) Friction", r"Ridge · $R^2$ ↑", r"MLP · $R^2$ ↑",
     (.908, 1.004), (.915, 1.007), (.92, .96, 1.), (.92, .96, 1.)),
)
# Offsets are in points, in MODELS order. The markers stay at their measured scores.
LABEL_OFFSETS = (
    ((-5, -17), (17, -10), (-3, 19), (-12, 15), (-1, 15), (-8, -19)),
    ((12, 19.2), (17, -8), (-11, 17), (0, -21.4), (0, 16), (14, -17)),
    ((-2, 16), (-8, -18), (12, -10), (-11, 17), (18, -6), (-17, 11)),
    ((0, 16), (-20, 13), (-3, 16), (2, -19), (13, -10), (-17, 18)),
)
MARKER_SIZE = 6.25
# Start these two leaders beyond the adjacent grid or fitted line (points).
LEADER_GAPS = {("material", "DINOv3 ViT-L/16"): 5, ("material", "LTX-2.5"): 3.2}
STYLE = {
    "font.family": "DejaVu Serif", "font.size": 9, "axes.titlesize": 10.5,
    "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#A1A7AD",
    "axes.linewidth": .6, "xtick.major.size": 2.3, "ytick.major.size": 2.3,
    "xtick.major.width": .6, "ytick.major.width": .6, "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.facecolor": "white",
}


def add_leaders(fig, annotations):
    """Draw each leader between the marker clearance and the edge of the label."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    pixels_per_point = fig.dpi / 72
    for ax, xy, marker, annotation, marker_gap in annotations:
        center = ax.transData.transform(xy)
        bounds = annotation.get_window_extent(renderer)
        text_center = np.array([(bounds.x0 + bounds.x1) / 2, (bounds.y0 + bounds.y1) / 2])
        direction = text_center - center
        direction /= np.linalg.norm(direction)
        style = MarkerStyle(marker)
        path = style.get_path().transformed(style.get_transform())
        low, high = 0., 2.
        for _ in range(40):
            mid = (low + high) / 2
            if path.contains_point(direction * mid):
                low = mid
            else:
                high = mid
        start = center + direction * ((high * MARKER_SIZE + marker_gap) * pixels_per_point)
        half_size = np.array([bounds.width, bounds.height]) / 2
        axes_used = np.abs(direction) > 1e-10
        distance_to_box = np.min(half_size[axes_used] / np.abs(direction[axes_used]))
        end = text_center - direction * (distance_to_box + pixels_per_point)
        if np.dot(end - start, direction) > pixels_per_point:
            a, b = fig.transFigure.inverted().transform([start, end])
            fig.add_artist(Line2D([a[0], b[0]], [a[1], b[1]], transform=fig.transFigure,
                                  color="#A8AEB4", linewidth=.58, solid_capstyle="butt", zorder=3))


@plt.rc_context(STYLE)
def draw_readout_agreement(data):
    fig, axes = plt.subplots(1, 4, figsize=(10.83, 2.77), dpi=160)
    fig.subplots_adjust(left=.055, right=.993, bottom=.255, top=.790, wspace=.565)
    rank_fonts = FontProperties(family=["Arial", "Liberation Sans", "DejaVu Sans"])
    font = FontProperties(fname=findfont(rank_fonts), size=8)
    annotations = []
    for panel_index, (ax, spec) in enumerate(zip(axes, PANELS)):
        task, title, xlabel, ylabel, xlim, ylim, xticks, yticks = spec
        rows = data.loc[data.panel == task].set_index("model", verify_integrity=True)
        rows = rows.loc[[model for model, _, _, _ in MODELS]]
        x, y = rows.linear_score.to_numpy(), rows.mlp_score.to_numpy()
        direction = 1 if task == "mass" else -1
        linear_ranks = rankdata(direction * x, method="average")
        mlp_ranks = rankdata(direction * y, method="average")
        r, rho = pearsonr(x, y).statistic, spearmanr(x, y).statistic
        ax.set_title(title + "\n" + rf"$r={r:.3f},\,\rho={rho:.2f}$", pad=8.2, linespacing=1.15)
        ax.set(xlim=xlim, ylim=ylim, xticks=xticks, yticks=yticks, xlabel=xlabel, ylabel=ylabel)
        ax.set_axisbelow(True)
        ax.grid(color="#E9EBEE", linewidth=.55)
        ax.xaxis.labelpad, ax.yaxis.labelpad = 4, 5
        if task != "mass":
            fmt = "%.3f" if task == "speed_mean" else "%.2f"
            ax.xaxis.set_major_formatter(FormatStrFormatter(fmt))
            ax.yaxis.set_major_formatter(FormatStrFormatter(fmt))
        endpoints = np.array([x.min(), x.max()])
        ax.plot(endpoints, np.polyval(np.polyfit(x, y, 1), endpoints),
                ls="--", lw=.95, color="#B7BCC1", zorder=1)
        for index, (model, _, color, marker) in enumerate(MODELS):
            point = (x[index], y[index])
            ax.plot(*point, marker=marker, markersize=MARKER_SIZE, linestyle="none",
                    markerfacecolor=color, markeredgecolor="white", markeredgewidth=.45, zorder=5)
            label = f"{linear_ranks[index]:g}→{mlp_ranks[index]:g}"
            annotation = ax.annotate(label, point, xytext=LABEL_OFFSETS[panel_index][index],
                                     textcoords="offset points", ha="center", va="center",
                                     fontproperties=font, color="#363A3F", zorder=6)
            annotations.append((ax, point, marker, annotation, LEADER_GAPS.get((task, model), 1)))

    handles = [Line2D([], [], linestyle="none", marker=marker, markersize=MARKER_SIZE,
                      markerfacecolor=color, markeredgecolor="white", markeredgewidth=.45, label=short)
               for _, short, color, marker in MODELS]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.523, .010),
               frameon=False, ncol=6, fontsize=8.1, handletextpad=.40, columnspacing=1.65,
               borderpad=0, handlelength=1.)
    add_leaders(fig, annotations)
    return fig
