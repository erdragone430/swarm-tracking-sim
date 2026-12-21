"""Animated GIFs of single runs (top view): truth, detections, clutter, tracks, 2-sigma.

Usage: uv run python examples/animate_demo.py [seed]
Writes docs/media/tracking_<scenario>.gif. The seed is not cherry-picked: it is the
first argument (default 0) for every scenario.
"""

import sys
from pathlib import Path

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
