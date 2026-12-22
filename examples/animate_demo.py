"""Animated GIFs of single runs (top view): truth, detections, clutter, tracks, 2-sigma.

Usage: uv run python examples/animate_demo.py [seed]
Writes docs/media/tracking_<scenario>.gif and docs/media/cv_vs_imm.gif: the same
maneuvering targets and measurements tracked by the constant-velocity filter (process
noise of the truth) and by the tuned IMM A of examples/compare_imm.py. The seed is not
cherry-picked: it is the first argument (default 0) for every scenario.
"""

import sys
from dataclasses import replace
from pathlib import Path

from swarmtrack.estimation.imm import ImmConfig
from swarmtrack.experiments.config_io import load_config
from swarmtrack.experiments.runner import simulate
from swarmtrack.sensing.radar_sensor import RadarSensor
from swarmtrack.viz.animate import animate

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
out_dir = Path("docs/media")
out_dir.mkdir(parents=True, exist_ok=True)
for name in ("baseline", "maneuvering"):
    cfg = load_config(f"configs/{name}.toml")
    metrics, history = simulate(cfg, seed, record=True)
    sensor = RadarSensor(cfg.sigma_r, cfg.sigma_ang, cfg.sigma_ang)
    path = animate(
        history, sensor, out_dir / f"tracking_{name}.gif", title=f"{name}, seed {seed}", trail=30
    )
    size = path.stat().st_size / 1e6
    print(
        f"{path} ({size:.1f} MB): OSPA {metrics['ospa']:.1f} m, "
        f"ID switches {metrics['id_switches']}"
    )

cfg = load_config("configs/maneuvering.toml")
imm = replace(cfg, imm=ImmConfig(omegas=(0.1, -0.1), p_stay=0.95, q_cv=0.1, q_ct=20.0))
panels = {}
for name, c in (("CV filter: assumes straight flight", cfg), ("IMM: straight + turn models", imm)):
    metrics, panels[name] = simulate(c, seed, record=True)
    print(f"{name}: OSPA {metrics['ospa']:.1f} m, ID switches {metrics['id_switches']}")
title = f"Same turning targets, same measurements (seed {seed})"
path = animate(panels, sensor, out_dir / "cv_vs_imm.gif", title, trail=30, show_switches=True)
print(f"{path} ({path.stat().st_size / 1e6:.1f} MB)")
