"""T13b: information-driven repositioning vs. hovering, and a separation stress test.

Part 1: configs/drones.toml (two one-beam radars on drones plus a static surveillance
  radar); controller "info" vs. "hold", paired on the same seeds.
Part 2 (stress): three "info" drones start 400 m apart (just outside the 300 m
  repulsion range) and plan independently, so the planner can drive them together;
  reports the closest approach over all runs against d_min.

Usage: uv run python examples/compare_drones.py [n_runs] [seed] [seed_stress]
  defaults: 100, 15, 16. Writes docs/results/drones_*.{csv,json}.
"""

import json
import sys
from dataclasses import replace

import numpy as np

from swarmtrack.experiments.compare import multi_study
from swarmtrack.experiments.config_io import load_config
from swarmtrack.experiments.results import save_results
from swarmtrack.experiments.runner import run_many, summarize

n_runs, seed, seed_stress = ([int(a) for a in sys.argv[1:]] + [100, 15, 16][len(sys.argv) - 1 :])[
    :3
]
info = load_config("configs/drones.toml")


def with_controller(cfg, controller):
    return replace(
        cfg,
        platforms=tuple(
            replace(p, drone=replace(p.drone, controller=controller)) if p.drone else p
            for p in cfg.platforms
        ),
    )


multi_study(
    {"hold": with_controller(info, "hold"), "info": info},
    [("hold", "info")],
    n_runs,
    seed,
    "docs/results/drones",
)

uav = info.platforms[1]
stress = replace(
    info,
    platforms=(
        info.platforms[0],
        *(replace(uav, id=f"uav{i}", position=(8000.0, 400.0 * i, 500.0)) for i in range(3)),
    ),
)
runs = run_many(stress, n_runs, seed_stress, n_jobs=-3)
sep = np.array([r["min_separation"] for r in runs])
d_min, d_act = uav.drone.d_min, uav.drone.d_act
extra = {
    "closest_approach_m": float(sep.min()),
    "median_min_separation_m": float(np.median(sep)),
    "runs_below_d_min": int((sep < d_min).sum()),
    "runs_in_repulsion_range": int((sep < d_act).sum()),
}
save_results("docs/results/drones_stress", runs, stress, seed_stress, extra=extra)
print(f"stress: closest approach over {n_runs} runs = {sep.min():.1f} m (d_min {d_min:.0f} m);")
print(f"  median {np.median(sep):.1f} m; runs below d_min: {(sep < d_min).sum()};")
print(f"  runs that entered the repulsion range ({d_act:.0f} m): {(sep < d_act).sum()}")
print(json.dumps({k: v[0] for k, v in summarize(runs).items()}, indent=1))
