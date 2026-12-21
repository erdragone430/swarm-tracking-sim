"""Paired EKF vs. UKF comparison on three scenarios (common random numbers).

Usage: uv run python examples/compare_filters.py [n_runs] [seed]
Writes docs/results/filters_<scenario>_{ekf,ukf}.{csv,json}. Exploratory: Bonferroni
over scenarios x metrics.
"""

import sys
from dataclasses import replace

from swarmtrack.estimation.ukf import UnscentedKalmanFilter
from swarmtrack.experiments.compare import paired_study
from swarmtrack.experiments.runner import Config

n_runs = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 3
scenarios = {
    "base": Config(),
    "high_noise": Config(sigma_ang=0.05),
    "flyby": Config(birth_pos=(3000, 2000, 500), birth_vel=(-60, -40, 0)),
}
cases = {n: (c, replace(c, filter_cls=UnscentedKalmanFilter)) for n, c in scenarios.items()}
paired_study(cases, n_runs, seed, "docs/results/filters", labels=("ekf", "ukf"))
