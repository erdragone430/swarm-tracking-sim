"""Static figures for sweep tables (matplotlib, PNG)."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

TEXT, TEXT_2, GRID = "#191919", "#666666", "#e5e5e5"
# One-hue sequential ramp (light -> dark blue); light means small.
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
# Ordinal steps for ordered series (lightest still clears 2:1 on white).
ORDINAL = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
# Categorical slots for identities (methods, sensors), in this fixed order; the first
# three are the validated default slots (blue, orange, aqua) on white.
CATEGORICAL = ["#257de0", "#f47230", "#00b894"]


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_2)
    ax.tick_params(colors=TEXT_2, labelcolor=TEXT)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    ax.title.set_color(TEXT)


def _select(rows, metric):
    return [r for r in rows if r["metric"] == metric]


def heatmap(rows, x, y, metric, title=None, fmt="{:.2f}", ax=None):
    """Mean of ``metric`` over a 2-D grid; each cell is labelled "mean ± ci"."""
    sel = _select(rows, metric)
    xs = sorted({r[x] for r in sel})
    ys = sorted({r[y] for r in sel})
    grid = np.full((len(ys), len(xs)), np.nan)
    ci = np.full_like(grid, np.nan)
    for r in sel:
        grid[ys.index(r[y]), xs.index(r[x])] = r["mean"]
        ci[ys.index(r[y]), xs.index(r[x])] = r["ci"]
    if ax is None:
        _, ax = plt.subplots(figsize=(5.5, 4.2))
    cmap = LinearSegmentedColormap.from_list("seq", SEQ)
    im = ax.imshow(grid, cmap=cmap, origin="lower", aspect="auto")
    lo, hi = np.nanmin(grid), np.nanmax(grid)
    for i in range(len(ys)):
        for j in range(len(xs)):
            dark_cell = hi > lo and (grid[i, j] - lo) / (hi - lo) > 0.55
            ax.text(
                j,
                i,
                f"{fmt.format(grid[i, j])}\n± {fmt.format(ci[i, j])}",
                ha="center",
                va="center",
                fontsize=8,
                color="#ffffff" if dark_cell else TEXT,
            )
    ax.set_xticks(range(len(xs)), [str(v) for v in xs])
    ax.set_yticks(range(len(ys)), [str(v) for v in ys])
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_title(title or metric, fontsize=10, loc="left")
    cbar = ax.figure.colorbar(im, ax=ax, fraction=0.05)
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(colors=TEXT_2, labelcolor=TEXT)
    _style(ax)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return ax


def lines(rows, x, series, metric, title=None, ylabel=None, ax=None, colors=None):
    """``metric`` vs. ``x``, one line per value of the ordered ``series`` field, with
    95% CI error bars, a legend and a direct label at each line end.

    colors: {series value: color} for categorical series (the color follows the entity);
    default: the ordinal ramp for ordered series.
    """
    sel = _select(rows, metric)
    levels = sorted({r[series] for r in sel})
    if len(levels) > len(ORDINAL):
        raise ValueError(f"at most {len(ORDINAL)} series; facet or fold the rest")
    palette = [colors[v] for v in levels] if colors else ORDINAL
    ends = []  # (y, x, text) of each line end, for the direct labels
    if ax is None:
        _, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    x_vals = sorted({r[x] for r in sel})
    dodge = 0.012 * (x_vals[-1] - x_vals[0] or 1)  # keep error bars of series apart
    for idx, (level, color) in enumerate(zip(levels, palette, strict=False)):
        pts = sorted((r[x], r["mean"], r["ci"]) for r in sel if r[series] == level)
        xs, ms, cs = map(np.array, zip(*pts, strict=True))
        xs = xs + (idx - (len(levels) - 1) / 2) * dodge
        ax.errorbar(
            xs,
            ms,
            yerr=cs,
            color=color,
            linewidth=2,
            marker="o",
            markersize=5,
            markeredgecolor="#ffffff",
            markeredgewidth=1,
            capsize=2,
            label=f"{series} = {level}",
        )
        ends.append((ms[-1], xs[-1], f"{level}"))
    _end_labels(ax, ends)
    ax.set_xticks(x_vals)
    ax.set_xlabel(x)
    ax.set_ylabel(ylabel or metric)
    ax.set_title(title or metric, fontsize=10, loc="left")
    leg = ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.04, 1))
    for text in leg.get_texts():
        text.set_color(TEXT)
    _style(ax)
    return ax


def _end_labels(ax, ends, min_gap=0.06):
    """Direct labels at the line ends, pushed apart to at least ``min_gap`` of the y-range."""
    lo, hi = ax.get_ylim()
    gap = min_gap * (hi - lo)
    to_pts = 72 / ax.figure.dpi  # display pixels -> points
    prev = None
    for y, x, text in sorted(ends):
        y_lab = y if prev is None else max(y, prev + gap)
        prev = y_lab
        dy = (ax.transData.transform((x, y_lab))[1] - ax.transData.transform((x, y))[1]) * to_pts
        ax.annotate(
            text,
            (x, y),
            xytext=(6, dy),
            textcoords="offset points",
            va="center",
            fontsize=8,
            color=TEXT,
            annotation_clip=False,
        )


def save(fig_or_ax, path, dpi=150):
    fig = getattr(fig_or_ax, "figure", fig_or_ax)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, facecolor="#ffffff")
    plt.close(fig)
    return path
