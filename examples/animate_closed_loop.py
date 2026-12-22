"""Animated GIF of one closed-loop run: drones reposition, beams follow the tracks.

Scenario configs/drones.toml, seed from the first argument. The default, 1, was chosen for
visual clarity only: it is the first seed whose targets all stay above the ground and never
come within 600 m of each other in the top view. Writes docs/media/closed_loop.gif and
prints the run's metrics.

Usage: uv run python examples/animate_closed_loop.py [seed]
"""

import sys
from pathlib import Path

from swarmtrack.experiments.closed_loop import run_closed_loop
from swarmtrack.experiments.config_io import load_config
from swarmtrack.sensing.radar_sensor import RadarSensor
from swarmtrack.viz.animate import animate

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1
cfg = load_config("configs/drones.toml")
run = run_closed_loop(cfg, seed)
# Detections drawn are those of the static surveillance radar (radar0, at the origin)
sensor = RadarSensor(cfg.sigma_r, cfg.sigma_ang, cfg.sigma_ang)
out = Path("docs/media/closed_loop.gif")
out.parent.mkdir(parents=True, exist_ok=True)
title = f"Sense, decide, act: two drones and a ground radar (seed {seed})"
animate(run["history"], sensor, out, title, trail=30)
m = run["metrics"]
print(
    f"{out} ({out.stat().st_size / 1e6:.1f} MB): OSPA {m['ospa']:.1f} m, "
    f"trace(P) {m['trace_p']:.0f} m², ID switches {m['id_switches']}"
)
