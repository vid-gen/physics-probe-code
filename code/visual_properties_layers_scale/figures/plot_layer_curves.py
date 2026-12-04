"""Draw Figure 3 from the linear-readout scores at each model layer."""

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter


MODELS = (
    ("DINOv3 ViT-L/16", "DINOv3 ViT-L/16", "#4E79A7"),
    ("V-JEPA 2.1 ViT-L", "V-JEPA 2.1 ViT-L", "#D87952"),
    ("Qwen3-VL-8B (visual)", "Qwen3-VL-8B", "#3A9689"),
    ("LTX-2.5", "LTX-2.5", "#B58B2A"),
    ("VGGT-1B", "VGGT-1B", "#8B6EAF"),
    ("Cosmos-Predict2.5-2B", "Cosmos-Predict2.5-2B", "#BE6A93"),
)

PANELS = (
    ("mass", "(a) Mass", r"$\log_2$-mass MAE $\downarrow$", (.40, 2.70), (.5, 1, 1.5, 2, 2.5)),
    ("material", "(b) Material", r"Balanced accuracy $\uparrow$", (.48, .92), (.5, .6, .7, .8, .9)),
    ("speed", "(c) Mean speed", r"$R^2\uparrow$", (.985, 1.001), (.985, .990, .995, 1.000)),
    ("friction", "(d) Friction", r"$R^2\uparrow$", (.70, 1.012), (.7, .8, .9, 1.0)),
)

LAYER_STYLE = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 10,
    "axes.labelsize": 10.8,
    "axes.titlesize": 11.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.edgecolor": "#858585",
    "axes.linewidth": .6,
    "text.color": "#202020",
    "xtick.color": "#414141",
    "ytick.color": "#414141",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.facecolor": "white",
}


def _format_depth_axis(ax, ylabel):
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(True, color="#EBEDF0", linewidth=.42)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.tick_params(axis="both", length=2.7, width=.55, pad=2.4)
    ax.set_ylabel(ylabel, labelpad=4)
    ax.set_xlabel("Relative depth (%)", labelpad=3.5)


@plt.rc_context(LAYER_STYLE)
def draw_layer_curves(dataframe):
    """Return the four-panel figure, with both zoomed and full-range speed axes."""
    fig = plt.figure(figsize=(10.8, 3.28))
    grid = fig.add_gridspec(1, 4, left=.063, right=.989, bottom=.285, top=.872, wspace=.45)
    mass, material = (fig.add_subplot(grid[0, i]) for i in (0, 1))
    speed_grid = grid[0, 2].subgridspec(2, 1, height_ratios=[3.25, 1], hspace=.22)
    speed = fig.add_subplot(speed_grid[0])
    overview = fig.add_subplot(speed_grid[1], sharex=speed)
    friction = fig.add_subplot(grid[0, 3])
    series = dataframe.sort_values("layer").groupby(["panel", "model"])
    for ax, (task, title, ylabel, limits, ticks) in zip((mass, material, speed, friction), PANELS):
        _format_depth_axis(ax, ylabel)
        ax.set_title(title, pad=9, fontweight="normal")
        for model, label, color in MODELS:
            scores = series.get_group((task, model))
            line_style = dict(color=color, linewidth=1.5, linestyle="-",
                              solid_capstyle="round", solid_joinstyle="round")
            ax.plot(scores["rel_depth_pct"], scores["value"], label=label, **line_style)
            if task == "speed":
                overview.plot(scores["rel_depth_pct"], scores["value"], **line_style)
        ax.set_ylim(limits)
        ax.set_yticks(ticks)
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f" if task == "speed" else "%.1f"))
    speed.set_xlabel("")
    speed.tick_params(axis="x", labelbottom=False)
    _format_depth_axis(overview, "")
    overview.tick_params(axis="both", labelsize=8)
    overview.set_ylim(.79, 1.005)
    overview.set_yticks([.8, 1.0])
    overview.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    overview.annotate("Full range", xy=(1, 1), xycoords="axes fraction", xytext=(0, 2),
                      textcoords="offset points", ha="right", va="bottom", fontsize=7.3,
                      color="#646464", annotation_clip=False)
    handles = [Line2D([0], [0], color=color, lw=1.5, label=label) for _, label, color in MODELS]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.524, .088), ncol=6,
               frameon=False, fontsize=8.5, handlelength=2.35, columnspacing=1.35,
               handletextpad=.65, borderaxespad=0)
    fig.canvas.draw()
    return fig
