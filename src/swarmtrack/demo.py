"""``swarmtrack demo``: simulate one swarm run, save it as a GIF and summarize it in words."""

import argparse
import math
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

from swarmtrack.experiments.runner import Config, DecentralizedConfig, simulate
from swarmtrack.experiments.scenarios import swarm
from swarmtrack.sensing.radar_sensor import RadarSensor
from swarmtrack.world.targets import MIN_SCENARIO_STEPS

RING = 4000.0  # distance of the drones from the ground radar at the start [m]
LINK_OPTIONS = {"comm_range": math.inf, "dropout": 0.0, "share_evidence": "on"}


def _number(kind, lo, hi, what, open_lo=False):
    """argparse type: a number in [lo, hi] (or (lo, hi]), with a readable error."""

    def parse(text):
        try:
            value = kind(text)
        except ValueError:
            value = None
        if value is None or not (lo < value if open_lo else lo <= value) or not value <= hi:
            raise argparse.ArgumentTypeError(f"must be {what}, got {text!r}")
        return value

    return parse


def add_arguments(parser):
    def count(lo, hi):
        return _number(int, lo, hi, f"a whole number from {lo} to {hi}")

    add = parser.add_argument
    add("--drones", type=count(1, 20), default=4, metavar="N", help="1 to 20 (default: 4)")
    add("--targets", type=count(1, 20), default=6, metavar="N", help="1 to 20 (default: 6)")
    add(
        "--steps",
        type=count(MIN_SCENARIO_STEPS, 1000),
        default=100,
        metavar="N",
        help=f"simulated seconds, {MIN_SCENARIO_STEPS} to 1000 (default: 100)",
    )
    add(
        "--seed",
        type=_number(int, 0, math.inf, "a whole number, 0 or larger"),
        default=1,
        metavar="N",
        help="random seed; the same seed gives the same run (default: 1)",
    )
    add(
        "--mode",
        choices=("centralized", "decentralized"),
        default="decentralized",
        help="one tracker with all data, or one per platform over radio links "
        "(default: decentralized)",
    )
    # None = not given, so that using them with --mode centralized can be reported
    add(
        "--comm-range",
        type=_number(float, 0, math.inf, "a distance in km larger than 0", open_lo=True),
        metavar="KM",
        help="radio range in km; decentralized only (default: unlimited)",
    )
    add(
        "--dropout",
        type=_number(float, 0, 1, "a probability from 0 to 1"),
        metavar="P",
        help="probability of losing a message; decentralized only (default: 0)",
    )
    add(
        "--share-evidence",
        choices=("on", "off"),
        help="also share look outcomes and unconfirmed tracks; decentralized only (default: on)",
    )
    add("--out", default="demo.gif", metavar="FILE", help="output GIF (default: demo.gif)")
    add("--no-open", action="store_true", help="do not open the GIF when it is ready")


def build_config(args):
    base = Config(n_steps=args.steps, birth_spread=1000.0)
    cfg = swarm(base, args.drones, args.targets, "central", ring=RING, center=(0.0, 0.0))
    if args.mode == "centralized":
        return cfg
    link = {k: v if getattr(args, k) is None else getattr(args, k) for k, v in LINK_OPTIONS.items()}
    share = link["share_evidence"] == "on"
    return replace(
        cfg,
        decentralized=DecentralizedConfig(
            comm_range=link["comm_range"] * 1000.0,
            dropout=link["dropout"],
            share_looks=share,
            share_tentative=share,
        ),
    )


def _progress(label):
    """Callback (done, total) that redraws one line on a terminal, and otherwise prints the
    label once, so that logs stay short."""
    live = sys.stderr.isatty()
    if not live:
        print(f"{label}...", file=sys.stderr, flush=True)

    def show(i, total):
        if live:
            done = min(1.0, (i + 1) / total)
            bar = "#" * round(30 * done)
            end = "\n" if i + 1 == total else ""
            print(f"\r{label:<10} [{bar:<30}] {done:4.0%}", end=end, file=sys.stderr, flush=True)

    return show


def summary(metrics, history, args):
    seen = {i for h in history for i in h["match"]}
    alive = {i for h in history for i in h["truth"]}
    by = note = ""
    if args.mode == "decentralized":
        by = "  (by the ground radar, as in the animation)"
        note = f"\nThe last three are averages over {args.drones + 1} trackers: "
        note += "the ground radar's and one per drone."
    return (
        f"Targets tracked:  {len(seen)} of {len(alive)}{by}\n"
        f"ID switches:      {metrics['id_switches']:.1f}  "
        "(times a target's track was lost and replaced by a new one)\n"
        f"False tracks:     {metrics['false_tracks']:.2f}  "
        "(tracks with no target there, on average at any moment)\n"
        f"Tracking error:   {metrics['ospa']:.1f} m  "
        "(OSPA: position error, missed and false tracks together; 0 is perfect, 100 is worst)"
        f"{note}"
    )


def can_open(env=None):
    """False on CI, over SSH, and on Linux without a graphical display."""
    env = os.environ if env is None else env
    if any(env.get(k) for k in ("CI", "SSH_CONNECTION", "SSH_CLIENT", "SSH_TTY")):
        return False
    if sys.platform in ("win32", "darwin"):
        return True
    return bool(env.get("DISPLAY") or env.get("WAYLAND_DISPLAY"))


def open_file(path):
    """Open ``path`` in the system's default viewer; a missing viewer is not an error."""
    try:
        if sys.platform == "win32":
            os.startfile(path)
        else:
            opener = "open" if sys.platform == "darwin" else "xdg-open"
            quiet = subprocess.DEVNULL
            subprocess.Popen(
                [opener, str(path)], stdin=quiet, stdout=quiet, stderr=quiet, start_new_session=True
            )
    except OSError:
        pass


def run(args, error):
    """Run the demo. ``error(message)`` reports a usage error and exits (argparse)."""
    if args.mode == "centralized":
        for key in LINK_OPTIONS:
            if getattr(args, key) is not None:
                name = "--" + key.replace("_", "-")
                error(f"{name} only applies to --mode decentralized (there are no radio links)")
    out = Path(args.out)
    if out.suffix.lower() != ".gif":
        error(f"--out must end in .gif, got {args.out!r}")
    if out.is_dir() or not out.parent.is_dir():
        error(f"--out: cannot write {args.out!r}; the folder {str(out.parent)!r} must exist")
    if not os.access(out if out.exists() else out.parent, os.W_OK):
        error(f"--out: no permission to write {args.out!r}")

    from swarmtrack.viz.animate import animate  # matplotlib is slow to import

    cfg = build_config(args)
    tick = _progress("Simulating")
    metrics, history = simulate(cfg, args.seed, record=True, progress=lambda k, n: tick(k, n + 1))
    sensor = RadarSensor(cfg.sigma_r, cfg.sigma_ang, cfg.sigma_ang)  # the ground radar
    view = "the ground radar's view" if args.mode == "decentralized" else "one central tracker"
    title = f"{args.drones} drones, {args.targets} targets, {view}"
    animate(history, sensor, out, title, trail=30, progress=_progress("Rendering"))
    print(f"\nSaved {out.resolve()}\n\n{summary(metrics, history, args)}")
    if not args.no_open and can_open():
        open_file(out.resolve())
