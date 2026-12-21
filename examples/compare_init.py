"""Paired comparison of two-point vs. single-point track initialization.

Usage: uv run python examples/compare_init.py [n_runs] [seed]
Writes docs/results/init_<scenario>_{single,two_point}.{csv,json}.
"""

import sys
from dataclasses import replace

from swarmtrack.experiments.compare import paired_study
from swarmtrack.experiments.runner import Config

n_runs = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
scenarios = {"default": Config(), "clutter30": Config(clutter_rate=30.0)}
cases = {name: (cfg, replace(cfg, init="two_point")) for name, cfg in scenarios.items()}
paired_study(cases, n_runs, seed, "docs/results/init", labels=("single", "two_point"))
