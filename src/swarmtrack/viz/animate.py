"""Animated top view of a tracking run: who is who (targets, drones, ground radar), what the
sensors report, and what the tracker believes (docs/notes/visualization.md)."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Ellipse  # noqa: E402
from matplotlib.path import Path  # noqa: E402

TEXT, TEXT_2, GRID = "#191919", "#666666", "#e5e5e5"
# One color and one shape per role, so nothing depends on color alone.
TARGET, DRONE, CLUTTER, ALERT = "#f47230", "#257de0", "#b3b3b3", "#c0392b"


def _circle(x, y, r):
    c = Path.circle((x, y), r)
    return c.vertices, c.codes


def _compound(parts):
    """One marker path out of (vertices, codes) pieces."""
    return Path(np.concatenate([v for v, _ in parts]), np.concatenate([c for _, c in parts]))


def _polygon(points):
    codes = [Path.MOVETO] + [Path.LINETO] * (len(points) - 1) + [Path.CLOSEPOLY]
    return np.array([*points, points[0]], float), np.array(codes)


# Quadcopter seen from above: four rotors, two arms and a body.
_ARM = np.array([(-1, -0.8), (-0.8, -1), (1, 0.8), (0.8, 1)])
QUADCOPTER = _compound(
    [_circle(x, y, 0.45) for x in (-1, 1) for y in (-1, 1)]
    + [_polygon(_ARM), _polygon(_ARM * [-1, 1]), _circle(0, 0, 0.35)]
)
# Radar station: a dish facing up on a mast.
_DISH = [(np.cos(a), 0.55 + 0.8 * np.sin(a)) for a in np.linspace(np.pi, 2 * np.pi, 13)]
RADAR = _compound([_polygon(_DISH), _polygon([(-0.75, -1.3), (0.75, -1.3), (0, 0.1)])])
PLANE = np.array([(1.3, 0), (-0.9, 0.85), (-0.45, 0), (-0.9, -0.85)])  # nose along +x


def _heading_marker(v):
    c, s = np.cos(a := np.arctan2(v[1], v[0])), np.sin(a)
    return _compound([_polygon(PLANE @ np.array([[c, s], [-s, c]]))])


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


def _track_style(matched):
    """A confirmed track is solid if a target is within the 100 m matching distance."""
    return dict(ls="-", color=TEXT) if matched else dict(ls=(0, (2, 1.5)), color=ALERT)


def switch_events(history):
    """[(step index, position)] where a target's matched track id changes."""
    last, out = {}, []
    for n, h in enumerate(history):
        for target, track in h["match"].items():
            if last.setdefault(target, track) != track:
                out.append((n, h["truth"][target][:2]))
                last[target] = track
    return out


def _draw_platforms(ax, history, frame, start, size):
    """Drones (blue, with their beams and trails) and ground stations (black)."""
    h = history[frame]
    drones = h.get("drones", ())
    for a, b in h.get("beams", []):
        ax.plot([a[0], b[0]], [a[1], b[1]], lw=1.6, color=DRONE, alpha=0.55, zorder=2)
    for pid, pos in h.get("platforms", {}).items():
        flies = pid in drones
        if flies:
            trail = np.array([hh["platforms"][pid][:2] for hh in history[start : frame + 1]])
            ax.plot(trail[:, 0], trail[:, 1], lw=1.4, color=DRONE, alpha=0.5)
        ax.plot(
            *pos[:2],
            marker=QUADCOPTER if flies else RADAR,
            ms=size,
            color=DRONE if flies else TEXT,
            mew=0,
            zorder=5,
        )
        name = f"drone {drones.index(pid) + 1}" if flies else "ground radar"
        ax.annotate(
            name,
            pos[:2],
            xytext=(0, -size * 0.75),
            textcoords="offset points",
            ha="center",
            va="top",
            fontsize=9,
            color=TEXT,
        )


def _legend_handles(history, switches):
    """The same entries in every frame: only the roles that occur in the run."""

    def mark(label, **kw):
        return Line2D([], [], ls="none", label=label, **kw)

    out = [mark("target (true position)", marker=_heading_marker((1, 0)), color=TARGET, ms=11)]
    if any(h.get("drones") for h in history):
        out.append(mark("drone", marker=QUADCOPTER, color=DRONE, ms=12, mew=0))
        out.append(Line2D([], [], color=DRONE, alpha=0.55, lw=1.6, label="drone's radar beam"))
    if any(len(h.get("platforms", {})) > len(h.get("drones", ())) for h in history):
        out.append(mark("ground radar", marker=RADAR, color=TEXT, ms=12, mew=0))
    out += [
        mark("ground radar detection", marker="o", color=TEXT_2, ms=4),
        mark("false alarm (clutter)", marker="x", color=CLUTTER, ms=6),
        mark("track, target within 100 m", marker="o", mfc="none", mec=TEXT, ms=11, mew=1.6),
        mark("track, no target there (T?)", marker="o", mfc="none", mec=ALERT, ms=11, mew=1.6),
    ]
    if switches:
        out.append(mark("track lost, new number", marker="X", color=ALERT, ms=8, mew=0))
    return out


def _draw(ax, history, frame, sensor, start, switches, size=17):
    h = history[frame]
    for i in h["truth"]:  # live targets only
        pts = np.array([hh["truth"][i] for hh in history[start : frame + 1] if i in hh["truth"]])
        ax.plot(pts[:, 0], pts[:, 1], color=TARGET, lw=2, alpha=0.6)
        ax.plot(*pts[-1, :2], marker=_heading_marker(pts[-1, 3:5]), color=TARGET, ms=12, zorder=4)
    if len(h["Z"]):
        xy = np.array([sensor.to_cartesian(z)[:2] for z in h["Z"]])
        det = h["origin"] >= 0
        ax.scatter(*xy[~det].T, marker="x", s=30, color=CLUTTER, linewidths=1.3)
        ax.scatter(*xy[det].T, marker="o", s=14, color=TEXT_2, zorder=5)
    matched = set(h["match"].values())
    for tid, status, x, P in h["tracks"]:
        w, hgt, ang = ellipse_params(P[:2, :2])
        if status != "confirmed":
            ax.add_patch(Ellipse(x[:2], w, hgt, angle=ang, fill=False, ec=CLUTTER, ls=":", lw=1))
            continue
        st = _track_style(tid in matched)
        ax.add_patch(
            Ellipse(x[:2], w, hgt, angle=ang, fill=False, ec=st["color"], ls=st["ls"], lw=1.1)
        )
        ax.plot(*x[:2], marker="o", ms=17, mfc="none", mec=st["color"], mew=1.6, zorder=6)
        ax.annotate(
            f"T{tid}" if tid in matched else f"T{tid}?",
            x[:2],
            xytext=(9, 9),
            textcoords="offset points",
            fontsize=10,
            weight="bold",
            color=st["color"],
            zorder=7,
        )
    _draw_platforms(ax, history, frame, start, size)
    for n, p in switches:
        if n <= frame:
            ax.plot(*p, marker="X", color=ALERT, ms=8, mew=0, zorder=3)


def animate(
    history,
    sensor,
    path,
    title="",
    fps=8,
    dpi=80,
    trail=None,
    show_switches=False,
    progress=None,
):
    """Write a GIF of a recorded run (``simulate(..., record=True)``) to ``path``.

    history: one run, or {panel title: run} to draw several runs of the same scenario side
    by side with the same view. ``trail``: length of the trails in steps (None = all).
    show_switches: mark where a target's track was lost and replaced, and count them.
    ``progress(frame, n_frames)``, if given, is called for every frame written.
    """
    panels = history if isinstance(history, dict) else {"": history}
    runs = list(panels.values())
    switches = [switch_events(r) if show_switches else [] for r in runs]
    fig, axes = plt.subplots(
        1, len(runs), figsize=(5.0 * len(runs) + 1.2, 6.9), squeeze=False, sharey=True
    )
    top = 0.86 if show_switches else 0.92
    fig.subplots_adjust(left=0.1 if len(runs) == 1 else 0.065, right=0.985, top=top, bottom=0.215)
    xlim, ylim = _limits([h for r in runs for h in r])
    fig.legend(
        handles=_legend_handles(runs[0], show_switches),
        loc="lower center",
        ncol=3 if len(runs) == 1 else 4,
        fontsize=9,
        frameon=False,
    )
    heading = fig.suptitle("", fontsize=11, x=0.02, ha="left", color=TEXT)

    def draw(frame):
        heading.set_text(f"{title}   t = {runs[0][frame]['k']} s")
        start = 0 if trail is None else max(0, frame - trail)
        for ax, name, run, sw in zip(axes[0], panels, runs, switches, strict=True):
            ax.clear()
            ax.set(xlim=xlim, ylim=ylim, aspect="equal", xlabel="x [km]")
            ax.xaxis.set_major_formatter(lambda v, _: f"{v / 1000:g}")
            ax.yaxis.set_major_formatter(lambda v, _: f"{v / 1000:g}")
            ax.grid(color=GRID, linewidth=0.8)
            ax.set_axisbelow(True)
            ax.tick_params(colors=TEXT_2, labelcolor=TEXT, labelsize=8)
            ax.spines[["top", "right"]].set_visible(False)
            _draw(ax, run, frame, sensor, start, sw)
            if show_switches:
                name += f"\ntracks lost and replaced: {sum(n <= frame for n, _ in sw)}"
            ax.set_title(name, fontsize=11, loc="left", color=TEXT)
        axes[0, 0].set_ylabel("y [km]")

    anim = FuncAnimation(fig, draw, frames=len(runs[0]))
    anim.save(path, writer=PillowWriter(fps=fps), dpi=dpi, progress_callback=progress)
    plt.close(fig)
    return path
