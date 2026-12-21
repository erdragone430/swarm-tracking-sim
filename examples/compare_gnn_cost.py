"""Paired comparison of the GNN cost: Gaussian NLL (d2 + ln|2 pi S|) vs. d2 alone.

Usage: uv run python examples/compare_gnn_cost.py [n_runs] [seed]
Writes docs/results/gnn_cost_<scenario>_{d2,nll}.{csv,json}.
"""

import sys
from dataclasses import replace

from swarmtrack.experiments.compare import paired_study
from swarmtrack.experiments.runner import Config

n_runs = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
scenarios = {
    # init is pinned explicitly so the committed results stay reproducible
    "default": Config(init="single"),
    "clutter30": Config(init="single", clutter_rate=30.0),
    "two_point": Config(init="two_point"),
    "two_point_clutter30": Config(init="two_point", clutter_rate=30.0),
}
cases = {name: (cfg, replace(cfg, gnn_cost="nll")) for name, cfg in scenarios.items()}
paired_study(cases, n_runs, seed, "docs/results/gnn_cost", labels=("d2", "nll"))
