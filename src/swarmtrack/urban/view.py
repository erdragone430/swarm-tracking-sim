"""Top-view GIF of an urban pursuit run: one color per target and the drone that follows it."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Ellipse, Patch, Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

from swarmtrack.viz.animate import QUADCOPTER, TEXT, TEXT_2, ellipse_params  # noqa: E402

# The first five differ clearly also with red-green color blindness; numbers repeat the pairing.
COLORS = ["#1f6fd6", "#f08a24", "#0b7a3b", "#e0559b", "#5b2ea6", "#8a5a2b", "#0fa3a3", "#c0392b"]
GROUND, IDLE = "#f4f2ec", "#666666"


def _building_color(height, top=40.0):
    """Taller is darker."""
    v = 0.80 - 0.38 * min(height / top, 1.0)
    return (v, v, v + 0.03)


def _legend():
    def mark(label, **kw):
        return Line2D([], [], label=label, color=TEXT_2, **kw)

    return [
        mark("drone", ls="none", marker=QUADCOPTER, ms=11, mew=0),
        mark("target in view", ls="none", marker="o", ms=8),
        mark("target hidden (true position)", ls="none", marker="o", ms=8, mfc="white", mew=1.8),
        mark("drone sees its target", lw=2),
        mark("sight blocked or out of range", lw=1.6, ls=(0, (3, 2))),
        Patch(fc="#66666640", ec=TEXT_2, label="where the drones think it is (2σ)"),
    ]


def animate(history, city, cfg, path, title="", every=2, frame_ms=70, dpi=88, progress=None):
    """Write the run to ``path``, one frame per ``every`` steps. The map is drawn once and
    copied; all frames share one palette, which keeps the file small."""
    size = cfg.map.size
    fig = plt.figure(figsize=(7.0, 8.1), dpi=dpi)
    ax = fig.add_axes((0.065, 0.135, 0.905, 0.782))
    ax.set(xlim=(-1, size + 1), ylim=(-1, size + 1), aspect="equal", facecolor=GROUND)
    ax.tick_params(colors=TEXT_2, labelsize=8, length=0)
    ax.spines[:].set_visible(False)
    ax.set_xlabel("metres", fontsize=8, color=TEXT_2, labelpad=1)
    for x0, y0, x1, y1, h in city.boxes:
        ax.add_patch(
            Rectangle((x0, y0), x1 - x0, y1 - y0, fc=_building_color(h), ec="#55555a", lw=0.8)
        )
        ax.text(
            (x0 + x1) / 2, (y0 + y1) / 2, f"{h:.0f} m", ha="center", va="center", fontsize=7.5,
            color="white" if h > 14 else TEXT,
        )  # fmt: skip
    fig.legend(handles=_legend(), loc="lower center", ncol=3, fontsize=8.5, frameon=False)
    fig.text(0.02, 0.975, title, fontsize=10.5, color=TEXT_2, va="center")
    fig.canvas.draw()
    background = fig.canvas.copy_from_bbox(fig.bbox)

    frames, palette = [], None
    steps = range(0, len(history), every)
    for n, k in enumerate(steps):
        fig.canvas.restore_region(background)
        for artist in _artists(fig, ax, history, k, cfg):
            artist.axes.draw_artist(artist) if artist.axes else fig.draw_artist(artist)
            artist.remove()
        image = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        if palette is None:
            palette = image.quantize(128)
        frames.append(image.quantize(palette=palette, dither=Image.Dither.NONE))
        if progress is not None:
            progress(n, len(steps))
    plt.close(fig)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=frame_ms, loop=0)
    return path


def _artists(fig, ax, history, k, cfg):
    """Everything that moves in the frame of step k, back to front."""
    h, out = history[k], []
    trail = np.array([f["truth"][:, :2] for f in history[max(0, k - 60) : k + 1 : 3]])
    flown = np.array([f["drones"][:, :2] for f in history[max(0, k - 25) : k + 1 : 3]])
    seen = h["sees"].any(axis=0)
    for j, (x, P, _) in enumerate(h["est"]):
        c = COLORS[j % len(COLORS)]
        w, height, angle = ellipse_params(P[:2, :2] + 0.4**2 * np.eye(2))
        out.append(
            ax.add_patch(Ellipse(x[:2], w, height, angle=angle, fc=c, ec=c, alpha=0.28, lw=1))
        )
        out += ax.plot(*trail[:, j].T, color=c, lw=1.6, alpha=0.45)
    for i, targets in h["pairs"].items():
        c = COLORS[targets[0] % len(COLORS)] if targets else IDLE
        p = h["drones"][i, :2]
        out += ax.plot(*flown[:, i].T, color=c, lw=1.2, alpha=0.35, ls=":")
        for j in targets:
            style = {"lw": 2.0} if h["sees"][i, j] else {"lw": 1.5, "ls": (0, (3, 2))}
            end = h["truth"][j, :2] if h["sees"][i, j] else h["est"][j][0][:2]
            line = np.array([p, end])
            out += ax.plot(*line.T, color=COLORS[j % len(COLORS)], alpha=0.9, **style)
    for j, p in enumerate(h["truth"][:, :2]):
        c = COLORS[j % len(COLORS)]
        fill = c if seen[j] else "white"
        out += ax.plot(*p, "o", ms=11, mfc=fill, mec=c, mew=2)
        ink = "white" if seen[j] else c
        out.append(
            ax.text(*p, str(j + 1), ha="center", va="center_baseline", fontsize=7.5, color=ink,
                    weight="bold")
        )  # fmt: skip
    for i, targets in h["pairs"].items():
        c = COLORS[targets[0] % len(COLORS)] if targets else IDLE
        out += ax.plot(*h["drones"][i, :2], marker=QUADCOPTER, ms=19, color=c, mec="white", mew=0.7)
    n = int(seen.sum())
    out.append(
        fig.text(0.02, 0.942, f"targets in view: {n}/{len(seen)}", fontsize=15, weight="bold",
                 color=TEXT, va="center")
    )  # fmt: skip
    clock = f"{h['k'] * cfg.dt:4.1f} s"
    out.append(fig.text(0.97, 0.942, clock, fontsize=12, color=TEXT_2, ha="right", va="center"))
    return out
