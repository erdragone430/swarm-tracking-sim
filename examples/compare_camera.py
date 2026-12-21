"""T06: camera fusion experiments, paired on the same seeds (baseline scenario).

1. radar alone vs. radar + camera (camera at (8000, -2000, 0))
2. two cameras (triangulation; at (0, 0, 0) and (8000, -2000, 0)) vs. two cameras + radar
3. exploratory: two cameras for 1, 3, 5 and 8 targets (ghost tracks = false_tracks)
Cameras: 1 mrad noise, aimed at the middle of the target area, Pd and false positives
per frame as the radar (0.9, 3).

Usage: uv run python examples/compare_camera.py [n_runs] [seed]   (defaults 1000, 10)
"""

import sys
from dataclasses import replace

import numpy as np

from swarmtrack.experiments.compare import multi_study
from swarmtrack.experiments.config_io import load_config
from swarmtrack.experiments.results import save_results
from swarmtrack.experiments.runner import SensorConfig, run_many, summarize

n_runs = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 10
LOOK = (5500.0, 4000.0, 1500.0)


def camera(position, sigma=0.001):
    d = np.subtract(LOOK, position)
    bore = (float(np.arctan2(d[1], d[0])), float(np.arctan2(d[2], np.hypot(d[0], d[1]))))
    return SensorConfig(kind="camera", position=position, boresight=bore, sigma_ang=sigma)


RADAR, CAM_A, CAM_B = SensorConfig(), camera((0.0, 0.0, 0.0)), camera((8000.0, -2000.0, 0.0))
base = load_config("configs/baseline.toml")
configs = {
    "radar": replace(base, sensors=(RADAR,)),
    "radar_cam": replace(base, sensors=(RADAR, CAM_B)),
    "cams": replace(base, sensors=(CAM_A, CAM_B)),
    "cams_radar": replace(base, sensors=(CAM_A, CAM_B, RADAR)),
}
metrics = (
    "ospa",
    "rmse",
    "id_switches",
    "continuity",
    "false_tracks",
    "confirmation_delay",
    "nees",
)
multi_study(
    configs,
    [("radar", "radar_cam"), ("cams", "cams_radar")],
    n_runs,
    seed,
    "docs/results/camera",
    metrics=metrics,
)

print("=== exploratory: two cameras vs. number of targets (no CI comparisons)")
for n in (1, 3, 5, 8):
    cfg = replace(configs["cams"], n_targets=n)
    runs = run_many(cfg, n_runs, seed, n_jobs=-1)
    save_results(f"docs/results/camera_cams_n{n}", runs, cfg, seed)
    s = summarize(runs)
    print(
        f"n_targets {n}: " + ", ".join(f"{k} {s[k][0]:.3f} ± {s[k][1]:.3f}" for k in metrics),
        flush=True,
    )
