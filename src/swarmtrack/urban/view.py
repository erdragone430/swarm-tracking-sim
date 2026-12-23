"""Top-view GIF of an urban pursuit run: one color per target and the drone that follows it."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle, Ellipse, Patch, Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

from swarmtrack.urban.citymap import inside  # noqa: E402
from swarmtrack.viz.animate import QUADCOPTER, TEXT, TEXT_2, ellipse_params  # noqa: E402

# The first five differ clearly also with red-green color blindness; numbers repeat the pairing.
COLORS = ["#1f6fd6", "#f08a24", "#0b7a3b", "#e0559b", "#5b2ea6", "#8a5a2b", "#0fa3a3", "#c0392b"]
GROUND, IDLE, EDGE = "#f7f6f2", "#666666", "#55555a"


LOW, TALL = "#e3d3b0", "#737a87"  # flown over / flown around


def _legend(cfg):
    def mark(label, **kw):
        return Line2D([], [], label=label, color=TEXT_2, **kw)

    return [
        mark("target in view", ls="none", marker="o", ms=8),
        mark("target hidden (true position)", ls="none", marker="o", ms=8, mfc="white", mew=1.8),
        Patch(fc="#66666640", ec=TEXT_2, label="where the drones think it is (2σ)"),
        mark("drone sees its target", lw=2.2),
        mark("seen by a teammate", lw=0.9),
        mark("its own drone does not see it", lw=1.6, ls=(0, (3, 2))),
        mark(f"drone, flying at {cfg.altitude:g} m", ls="none", marker=QUADCOPTER, ms=11, mew=0),
        Patch(fc=LOW, ec=EDGE, label="low building, drones fly over"),
        Patch(fc=TALL, ec=EDGE, label="tall building, drones fly around"),
        mark(
            f"{cfg.drone_gap:g} m safety circle",
            ls="none",
            marker="o",
            ms=10,
            mfc="none",
            mew=0.8,
        ),
        mark("shadow: over a low building", ls="none", marker="o", ms=8, mew=0, alpha=0.35),
    ]


def animate(history, city, cfg, path, title="", every=3, frame_ms=70, dpi=100, progress=None):
    """Write the run to ``path``, one frame per ``every`` steps. The map is drawn once and
    copied; all frames share one palette, which keeps the file small."""
    size = cfg.map.size
    fig = plt.figure(figsize=(9.6, 10.9), dpi=dpi)
    ax = fig.add_axes((0.045, 0.125, 0.94, 0.822))
    ax.set(xlim=(-1, size + 1), ylim=(-1, size + 1), aspect="equal", facecolor=GROUND)
    ax.tick_params(colors=TEXT_2, labelsize=8, length=0)
    ax.spines[:].set_visible(False)
    ax.set_xlabel("metres", fontsize=8, color=TEXT_2, labelpad=1)
    for x0, y0, x1, y1, h in city.boxes:
        tall = h > cfg.fly_over
        ax.add_patch(
            Rectangle((x0, y0), x1 - x0, y1 - y0, fc=TALL if tall else LOW, ec=EDGE, lw=0.8)
        )
        ax.text(
            (x0 + x1) / 2, (y0 + y1) / 2, f"{h:.0f} m", ha="center", va="center", fontsize=7.5,
            color="white" if tall else TEXT,
        )  # fmt: skip
    fig.legend(
        handles=_legend(cfg),
        loc="lower center",
        ncol=4,
        fontsize=9,
        columnspacing=1.3,
        handletextpad=0.6,
        bbox_to_anchor=(0.5, 0.03),
        frameon=False,
    )
    fig.text(0.02, 0.986, title, fontsize=11, color=TEXT_2, va="center")
    note = f"Not to scale: drones are drawn {cfg.drone_gap / (2 * cfg.radius):g} times larger "
    note += "than they are, and targets larger too."
    fig.text(0.5, 0.012, note, fontsize=9, color=TEXT_2, ha="center", style="italic")
    fig.canvas.draw()
    background = fig.canvas.copy_from_bbox(fig.bbox)

    low = city.boxes[city.boxes[:, 4] <= cfg.fly_over]

    def draw(k):
        fig.canvas.restore_region(background)
        for artist in _artists(fig, ax, history, k, cfg, low):
            artist.axes.draw_artist(artist) if artist.axes else fig.draw_artist(artist)
            artist.remove()
        return Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())

    steps = range(0, len(history), every)
    # the palette comes from frames spread over the run, so that it has every color
    sample = [np.asarray(draw(k)) for k in steps[:: max(1, len(steps) // 6)]]
    palette = Image.fromarray(np.vstack(sample)).quantize(255)
    frames = []
    for n, k in enumerate(steps):
        frames.append(draw(k).quantize(palette=palette, dither=Image.Dither.NONE))
        if progress is not None:
            progress(n, len(steps))
    plt.close(fig)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=frame_ms, loop=0)
    return path


def _artists(fig, ax, history, k, cfg, low):
    """Everything that moves in the frame of step k, back to front."""
    h, out = history[k], []
    trail = np.array([f["truth"][:, :2] for f in history[max(0, k - 200) : k + 1 : 4]])
    flown = np.array([f["drones"][:, :2] for f in history[max(0, k - 25) : k + 1 : 3]])
    seen = h["sees"].any(axis=0)
    for j, (x, P, _) in enumerate(h["est"]):
        c = COLORS[j % len(COLORS)]
        w, height, angle = ellipse_params(P[:2, :2] + 0.4**2 * np.eye(2))
        out.append(
            ax.add_patch(Ellipse(x[:2], w, height, angle=angle, fc=c, ec=c, alpha=0.28, lw=1))
        )
        out += ax.plot(*trail[:, j].T, color=c, lw=2.2, alpha=0.28, solid_capstyle="round")
    for i, targets in h["pairs"].items():
        c = COLORS[targets[0] % len(COLORS)] if targets else IDLE
        p = h["drones"][i, :2]
        out += ax.plot(*flown[:, i].T, color=c, lw=1.2, alpha=0.35, ls=":")
        for j in targets:
            style = {"lw": 2.2} if h["sees"][i, j] else {"lw": 1.5, "ls": (0, (3, 2))}
            end = h["truth"][j, :2] if h["sees"][i, j] else h["est"][j][0][:2]
            out += ax.plot(*np.array([p, end]).T, color=COLORS[j % len(COLORS)], alpha=0.9, **style)
    for j, p in enumerate(h["truth"][:, :2]):  # thin line from the closest helping drone
        own = [i for i, targets in h["pairs"].items() if j in targets]
        if seen[j] and not h["sees"][own, j].any():
            who = np.flatnonzero(h["sees"][:, j])
            q = h["drones"][who[np.linalg.norm(h["drones"][who, :2] - p, axis=1).argmin()], :2]
            out += ax.plot(*np.array([q, p]).T, color=COLORS[j % len(COLORS)], lw=0.9)
    for j, p in enumerate(h["truth"][:, :2]):
        c = COLORS[j % len(COLORS)]
        fill = c if seen[j] else "white"
        out += ax.plot(*p, "o", ms=11, mfc=fill, mec=c, mew=2)
        ink = "white" if seen[j] else c
        out.append(
            ax.text(*p, str(j + 1), ha="center", va="center_baseline", fontsize=8, color=ink,
                    weight="bold")
        )  # fmt: skip
    # a drone is as wide as the safety distance: icons can only overlap when it is violated
    ends = ax.transData.transform([(0, 0), (cfg.drone_gap, 0)])
    width = (ends[1, 0] - ends[0, 0]) * 72 / fig.dpi  # [pt]
    for i, targets in h["pairs"].items():
        c = COLORS[targets[0] % len(COLORS)] if targets else IDLE
        p = h["drones"][i, :2]
        if inside(p, low)[0]:
            q = p + cfg.drone_gap * np.array([0.35, -0.35])
            out.append(ax.add_patch(Circle(q, 0.42 * cfg.drone_gap, fc="black", alpha=0.3, lw=0)))
        out.append(ax.add_patch(Circle(p, cfg.drone_gap / 2, fc="none", ec=c, lw=0.8)))
        out += ax.plot(*p, marker=QUADCOPTER, ms=0.86 * width, color=c, mew=0)
    n = int(seen.sum())
    out.append(
        fig.text(0.02, 0.9635, f"targets in view of any drone: {n}/{len(seen)}", fontsize=16,
                 weight="bold", color=TEXT, va="center")
    )  # fmt: skip
    clock = f"{h['k'] * cfg.dt:4.1f} s"
    out.append(fig.text(0.97, 0.9635, clock, fontsize=12, color=TEXT_2, ha="right", va="center"))
    return out
