"""``swarmtrack demo``: simulate one run, save it as a GIF and summarize it in words."""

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
# Options are None when not given: their defaults depend on the scenario, and an option of
# the other scenario is reported instead of ignored.
DEFAULTS = {
    "swarm": {"drones": 4, "targets": 6, "steps": 100, "mode": "decentralized"},
    "urban": {"drones": 5, "targets": 5, "steps": 900, "map": "city", "map_seed": 1},
}
MAP_OPTIONS = ("density", "map_size", "building_size", "building_height")
SPEED_OPTIONS = ("target_speed", "drone_speed")
ONLY = {
    "swarm": ("mode", *LINK_OPTIONS),
    "urban": ("map", "map_seed", *MAP_OPTIONS, *SPEED_OPTIONS),
}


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
    add(
        "--scenario",
        choices=tuple(DEFAULTS),
        default="swarm",
        help="swarm: radar drones track aircraft; urban: camera drones follow ground targets "
        "between buildings (default: swarm)",
    )
    add("--drones", type=count(1, 20), metavar="N", help="1 to 20 (default: 4, urban: 5)")
    add("--targets", type=count(1, 20), metavar="N", help="1 to 20 (default: 6, urban: 5)")
    add(
        "--steps",
        type=count(MIN_SCENARIO_STEPS, 1000),
        metavar="N",
        help=f"time steps, {MIN_SCENARIO_STEPS} to 1000; 1 s each, urban: 0.1 s "
        "(default: 100, urban: 900)",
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
        help="swarm only: one tracker with all data, or one per platform over radio links "
        "(default: decentralized)",
    )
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
    city = parser.add_argument_group("options of --scenario urban")
    add_map = city.add_argument
    add_map(
        "--map",
        choices=("open", "suburb", "city"),
        help="preset: open field, scattered low buildings, or dense tall ones (default: city)",
    )
    add_map(
        "--map-seed",
        type=_number(int, 0, math.inf, "a whole number, 0 or larger"),
        metavar="N",
        help="draws the buildings; --seed only changes targets and noise (default: 1)",
    )
    add_map(
        "--density",
        type=_number(float, 0, 0.9, "a fraction from 0 to 0.9"),
        metavar="F",
        help="fraction of the ground covered by buildings, 0 = open field (default: the preset's)",
    )
    length = _number(float, 1, 300, "a length from 1 to 300 m")
    add_map(
        "--map-size",
        type=_number(float, 50, 600, "a length from 50 to 600 m"),
        metavar="M",
        help="side of the square map in metres (default: 300)",
    )
    for name in ("size", "height"):
        add_map(
            f"--building-{name}",
            type=length,
            nargs=2,
            metavar=("MIN", "MAX"),
            help=f"range of the building {name}s in metres (default: the preset's)",
        )
    add_map(
        "--target-speed",
        type=_number(float, 1, 30, "a speed from 1 to 30 m/s"),
        nargs=2,
        metavar=("MIN", "MAX"),
        help="range of the targets' cruising speeds in m/s (default: 5 8)",
    )
    add_map(
        "--drone-speed",
        type=_number(float, 1, 30, "a speed from 1 to 30 m/s"),
        metavar="V",
        help="top speed of the drones in m/s (default: 15)",
    )
    add("--out", default="demo.gif", metavar="FILE", help="output GIF (default: demo.gif)")
    add("--no-open", action="store_true", help="do not open the GIF when it is ready")


def resolve(args, error):
    """Fill in the scenario's defaults; report options that belong to the other one."""
    for scenario, names in ONLY.items():
        for key in names:
            if scenario != args.scenario and getattr(args, key) is not None:
                name = "--" + key.replace("_", "-")
                error(f"{name} only applies to --scenario {scenario}")
    for key, value in DEFAULTS[args.scenario].items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    return args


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
    resolve(args, error)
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

    text = (_run_urban if args.scenario == "urban" else _run_swarm)(args, out, error)
    print(f"\nSaved {out.resolve()}\n\n{text}")
    if not args.no_open and can_open():
        open_file(out.resolve())


def _run_swarm(args, out, error):
    from swarmtrack.viz.animate import animate  # matplotlib is slow to import

    cfg = build_config(args)
    tick = _progress("Simulating")
    metrics, history = simulate(cfg, args.seed, record=True, progress=lambda k, n: tick(k, n + 1))
    sensor = RadarSensor(cfg.sigma_r, cfg.sigma_ang, cfg.sigma_ang)  # the ground radar
    view = "the ground radar's view" if args.mode == "decentralized" else "one central tracker"
    title = f"{args.drones} drones, {args.targets} targets, {view}"
    animate(history, sensor, out, title, trail=30, progress=_progress("Rendering"))
    return summary(metrics, history, args)


def _run_urban(args, out, error):
    from swarmtrack.urban import citymap, pursuit, view

    cfg = citymap.PRESETS[args.map]
    given = {k.removeprefix("map_"): getattr(args, k) for k in MAP_OPTIONS}
    cfg = replace(cfg, **{k: tuple(v) if isinstance(v, list) else v for k, v in given.items() if v})
    if args.density == 0:
        cfg = replace(cfg, density=0.0)
    try:
        city = citymap.generate(cfg, args.map_seed)
        run = pursuit.PursuitConfig(cfg, args.drones, args.targets, args.steps)
        run = replace(
            run,
            target_speed=tuple(args.target_speed or run.target_speed),
            v_max=args.drone_speed or run.v_max,
        )
        if run.target_speed[0] > run.target_speed[1]:
            raise ValueError("--target-speed must be a range, smallest first")
        if run.v_max < 1.5 * run.target_speed[1]:
            print(
                f"Warning: the drones ({run.v_max:g} m/s) are less than 1.5 times faster than the "
                f"fastest targets ({run.target_speed[1]:g} m/s); they may not keep up.",
                file=sys.stderr,
            )
        metrics, history, _ = pursuit.simulate(
            run, seed=args.seed, city=city, progress=_progress("Simulating")
        )
    except ValueError as e:
        error(str(e))
    title = f"{args.drones} drones follow {args.targets} targets (map {args.map_seed}, "
    title += f"seed {args.seed})"
    view.animate(history, city, run, out, title, progress=_progress("Rendering"))
    wait = metrics["reacquire"]
    wait = f"{wait:.1f} s" if math.isfinite(wait) else "no target was lost and found again"
    return (
        f"Map:              {len(city.boxes)} buildings on {city.density:.0%} of the ground\n"
        f"Targets in view:  {metrics['seen']:.0%} of the time, on average per target "
        "(the flight from the base included)\n"
        f"Targets tracked:  {metrics['tracked']:.0%} of the time "
        f"(estimate within {run.cutoff:g} m)\n"
        f"Back in view:     {wait}  (average time after losing sight)\n"
        f"Right target:     {metrics['follows']:.0%} of the time a drone sees the target it was "
        "assigned\n"
        f"Swaps:            {metrics['swaps']}  (an estimate moved to another target)\n"
        f"Collisions:       {metrics['collisions']}\n"
        f"Closest drones:   {metrics['min_drone_gap']:.1f} m between centres "
        f"(safety distance {run.drone_gap:g} m)\n"
        f"Closest wall:     {metrics['min_wall_gap']:.1f} m from a drone's centre "
        f"(safety distance {run.wall_gap:g} m)\n"
        f"Safety violations: {metrics['violations']}"
    )
