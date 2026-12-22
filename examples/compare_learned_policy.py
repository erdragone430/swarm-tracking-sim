"""T16: closed-loop OSPA of the learned assignment policy, paired with Hungarian.

Scenario: experiments/scenarios.py::swarm, centralized, at a training size (4 drones,
6 targets) and an unseen larger one (8 drones, 24 targets). The network is
models/assignment_gnn.pt (examples/train_assignment_gnn.py).

Usage: uv run python examples/compare_learned_policy.py [n_runs] [seed]   defaults: 100, 21
Writes docs/results/learned_policy_<size>_*.{csv,json}.
"""

import sys
from dataclasses import replace

from swarmtrack.experiments.compare import multi_study
from swarmtrack.experiments.runner import Config
from swarmtrack.experiments.scenarios import swarm

n_runs, seed = ([int(a) for a in sys.argv[1:]] + [100, 21][len(sys.argv) - 1 :])[:2]
MODEL = "models/assignment_gnn.pt"
METRICS = ("ospa", "rmse", "trace_p", "id_switches", "false_tracks", "continuity")
SIZES = {"4x6": (4, 6), "8x24": (8, 24)}
for name, (d, t) in SIZES.items():
    base = swarm(Config(birth_spread=1000.0), d, t, "central")
    print(f"=== {name}")
    multi_study(
        {
            "hungarian": base,
            "learned": replace(base, policy="learned", learned_model=MODEL),
            "greedy": replace(base, policy="greedy"),
        },
        [("hungarian", "learned"), ("hungarian", "greedy")],
        n_runs,
        seed,
        f"docs/results/learned_policy_{name}",
        metrics=METRICS,
        n_comparisons=len(SIZES) * 2 * len(METRICS),
    )
