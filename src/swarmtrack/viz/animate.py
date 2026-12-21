"""Animated top view of one tracking run: truth, measurements, tracks, 2-sigma ellipses."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.patches import Ellipse  # noqa: E402

TEXT, TEXT_2, GRID = "#191919", "#666666", "#e5e5e5"
# Categorical slots in fixed order (validated light-mode palette), one per truth target.
TARGET_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
MEAS, CLUTTER = "#191919", "#b3b3b3"


def ellipse_params(P_xy, n_sigma=2.0):
    """Width, height and angle [deg] of the n-sigma ellipse of a 2x2 covariance.

    The semi-axes are n_sigma * sqrt(eigenvalues), along the eigenvectors.
    """
    vals, vecs = np.linalg.eigh(P_xy)
    angle = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))
    return 2 * n_sigma * np.sqrt(vals[1]), 2 * n_sigma * np.sqrt(vals[0]), angle


def _limits(history, margin=600.0):
    pts = [x[:2] for h in history for x in h["truth"].values()]
    pts += [p[:2] for h in history for p in h.get("platforms", {}).values()]
    pts = np.array(pts)
    lo, hi = pts.min(axis=0) - margin, pts.max(axis=0) + margin
    span = max(hi - lo)  # square view so circles look like circles
    mid = (lo + hi) / 2
    return (mid[0] - span / 2, mid[0] + span / 2), (mid[1] - span / 2, mid[1] + span / 2)


def _draw_platforms(ax, history, frame, start):
    """Sensor platforms (trail and triangle) and the beams of this step (dashed)."""
    h = history[frame]
    for n, (b_from, b_to) in enumerate(h.get("beams", [])):
        ax.plot(
            [b_from[0], b_to[0]],
            [b_from[1], b_to[1]],
            linestyle="--",
            linewidth=0.9,
            color=TEXT_2,
            label="beam" if n == 0 else None,
        )
    for n, (pid, pos) in enumerate(h.get("platforms", {}).items()):
        trail = np.array([hh["platforms"][pid][:2] for hh in history[start : frame + 1]])
        ax.plot(trail[:, 0], trail[:, 1], linewidth=1.2, color=TEXT_2)
        ax.plot(
            *pos[:2],
            marker="^",
            markersize=9,
            linestyle="none",
            markerfacecolor="#ffffff",
            markeredgecolor=TEXT,
            markeredgewidth=1.5,
            label="sensor platform" if n == 0 else None,
        )
        ax.annotate(
            pid, pos[:2], xytext=(7, -10), textcoords="offset points", fontsize=7, color=TEXT_2
        )


def animate(history, sensor, path, title="", fps=8, dpi=80, trail=None, legend_outside=False):
    """Write a GIF of a recorded run (``simulate(..., record=True)``) to ``path``.

    legend_outside: put the legend right of the plot (when platforms fill the corners).
    """
    fig, ax = plt.subplots(figsize=(8.2, 6.0) if legend_outside else (6.4, 6.0))
    xlim, ylim = _limits(history)
    ids = sorted({i for h in history for i in h["truth"]})
    colors = {i: TARGET_COLORS[n % len(TARGET_COLORS)] for n, i in enumerate(ids)}

    def draw(frame):
        ax.clear()
        h = history[frame]
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_aspect("equal")
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        start = 0 if trail is None else max(0, frame - trail)
        for i in (i for i in ids if i in h["truth"]):  # trails of live targets only
            pts = np.array(
                [hh["truth"][i][:2] for hh in history[start : frame + 1] if i in hh["truth"]]
            )
            if len(pts):
                ax.plot(
                    pts[:, 0],
                    pts[:, 1],
                    color=colors[i],
                    linewidth=2,
                    label=f"target {i}" if i in h["truth"] else None,
                )
        if len(h["Z"]):
            xy = np.array([sensor.to_cartesian(z)[:2] for z in h["Z"]])
            det = h["origin"] >= 0
            ax.scatter(
                xy[~det, 0],
                xy[~det, 1],
                marker="x",
                s=30,
                color=CLUTTER,
                linewidths=1.2,
                label="clutter",
            )
            ax.scatter(xy[det, 0], xy[det, 1], marker="o", s=14, color=MEAS, label="detection")
        for tid, status, x, P in h["tracks"]:
            w, hgt, ang = ellipse_params(P[:2, :2])
            confirmed = status == "confirmed"
            ax.add_patch(
                Ellipse(
                    x[:2],
                    w,
                    hgt,
                    angle=ang,
                    fill=False,
                    edgecolor=TEXT if confirmed else CLUTTER,
                    linewidth=1.2 if confirmed else 0.8,
                    linestyle="-" if confirmed else ":",
                )
            )
            if confirmed:
                ax.plot(
                    *x[:2],
                    marker="s",
                    markersize=6,
                    markerfacecolor="#ffffff",
                    markeredgecolor=TEXT,
                    markeredgewidth=1.5,
                )
                ax.annotate(
                    f"T{tid}",
                    x[:2],
                    xytext=(6, 6),
                    textcoords="offset points",
                    fontsize=8,
                    color=TEXT,
                )
        ax.plot(
            [],
            [],
            marker="s",
            linestyle="none",
            markerfacecolor="#ffffff",
            markeredgecolor=TEXT,
            label="confirmed track (2σ)",
        )
        _draw_platforms(ax, history, frame, start)
        ax.set_title(f"{title}  step {h['k']}", fontsize=10, loc="left", color=TEXT)
        ax.set_xlabel("x [m]", color=TEXT)
        ax.set_ylabel("y [m]", color=TEXT)
        ax.tick_params(colors=TEXT_2, labelcolor=TEXT, labelsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        if legend_outside:
            leg = ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=7)
        else:
            leg = ax.legend(loc="upper left", fontsize=7, frameon=True, framealpha=0.9)
        leg.get_frame().set_edgecolor(GRID)

    anim = FuncAnimation(fig, draw, frames=len(history))
    anim.save(path, writer=PillowWriter(fps=fps), dpi=dpi)
    plt.close(fig)
    return path
