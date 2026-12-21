"""T14c: centralized vs. decentralized tracking, paired on the same seeds.

Scenarios:
  radars  two static radar nodes 8 km apart (each sees everything);
  drones  configs/drones.toml: a surveillance radar node and two drone nodes with one
          steerable beam each (the decentralized drones must get tracks by fusion).
Configs per scenario: central (one tracker with every sensor), decentralized with CI
fusion at dropout 0, 0.2, 0.5, plus no fusion and naive fusion at dropout 0.
Paired differences (b - a); Bonferroni over both scenarios x pairs x metrics.

Usage: uv run python examples/compare_decentralized.py [n_runs] [seed_radars] [seed_drones]
  defaults: 200, 17, 18. Writes docs/results/decentral_<scenario>_*.{csv,json}.
"""

import sys
from dataclasses import replace

from swarmtrack.experiments.compare import multi_study
from swarmtrack.experiments.config_io import load_config
from swarmtrack.experiments.runner import Config, DecentralizedConfig, PlatformConfig, SensorConfig

args = [int(a) for a in sys.argv[1:]] + [200, 17, 18][len(sys.argv) - 1 :]
n_runs, seed_radars, seed_drones = args[:3]

radars = Config(
    platforms=(
        PlatformConfig("a", (0.0, 0.0, 0.0), sensors=(SensorConfig(),)),
        PlatformConfig("b", (8000.0, 0.0, 0.0), sensors=(SensorConfig(),)),
    )
)
drones = load_config("configs/drones.toml")


def variants(base):
    dec = DecentralizedConfig
    return {
        "central": base,
        "ci_d0": replace(base, decentralized=dec()),
        "ci_d02": replace(base, decentralized=dec(dropout=0.2)),
        "ci_d05": replace(base, decentralized=dec(dropout=0.5)),
        "none_d0": replace(base, decentralized=dec(fusion="none")),
        "naive_d0": replace(base, decentralized=dec(fusion="naive")),
    }


PAIRS = [
    ("central", "ci_d0"),
    ("central", "ci_d02"),
    ("central", "ci_d05"),
    ("ci_d0", "ci_d02"),
    ("ci_d0", "ci_d05"),
    ("none_d0", "ci_d0"),
    ("ci_d0", "naive_d0"),
]
METRICS = ("ospa", "rmse", "nees", "false_tracks", "continuity", "trace_p")
n_family = 2 * len(PAIRS) * 11  # two scenarios x pairs x up to 11 metrics
for name, base, seed in (("radars", radars, seed_radars), ("drones", drones, seed_drones)):
    print(f"=== {name}")
    multi_study(
        variants(base),
        PAIRS,
        n_runs,
        seed,
        f"docs/results/decentral_{name}",
        metrics=METRICS,
        n_comparisons=n_family,
    )
