"""T05b: one radar vs. two radars (the second at (8000, 0, 0)), paired on the same seeds.

Cases (baseline and maneuvering scenario):
  one       radar0 at the origin (the default)
  two_sync  + radar1 at (8000, 0, 0), both scanning every step
  two_alt   both radars at half rate, alternating (offsets 0 and 1): same number of
            scans per second as one radar, but from two viewpoints
Usage: uv run python examples/compare_sensors.py [n_runs] [seed]   (defaults 1000, 9)
"""

import sys
from dataclasses import replace

from swarmtrack.experiments.compare import multi_study
from swarmtrack.experiments.config_io import load_config
from swarmtrack.experiments.runner import SensorConfig

n_runs = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 9
FAR = (8000.0, 0.0, 0.0)
pairs = [("one", "two_sync"), ("one", "two_alt")]
for scenario in ("baseline", "maneuvering"):
    base = load_config(f"configs/{scenario}.toml")
    configs = {
        "one": base,
        "two_sync": replace(base, sensors=(SensorConfig(), SensorConfig(position=FAR))),
        "two_alt": replace(
            base,
            sensors=(SensorConfig(period=2), SensorConfig(position=FAR, period=2, offset=1)),
        ),
    }
    print(f"=== scenario: {scenario}")
    multi_study(
        configs,
        pairs,
        n_runs,
        seed,
        f"docs/results/sensors_{scenario}",
        metrics=(
            "ospa",
            "rmse",
            "id_switches",
            "continuity",
            "false_tracks",
            "confirmation_delay",
            "nees",
        ),
    )
