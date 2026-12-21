"""Paired EKF vs. UKF comparison on three scenarios (common random numbers).

Usage: uv run python examples/compare_filters.py [n_runs] [seed]
Writes results/compare_filters_<scenario>_{ekf,ukf}.{csv,json}.
"""

import sys
from dataclasses import replace

from swarmtrack.estimation.ukf import UnscentedKalmanFilter
from swarmtrack.experiments.compare import paired
from swarmtrack.experiments.results import save_results
from swarmtrack.experiments.runner import Config

n_runs = int(sys.argv[1]) if len(sys.argv) > 1 else 100
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0

scenarios = {
    "base": Config(),
    "high_noise": replace(Config(), sigma_ang=0.05),
    "flyby": replace(Config(), birth_pos=(3000, 2000, 500), birth_vel=(-60, -40, 0)),
}
for name, cfg_ekf in scenarios.items():
    cfg_ukf = replace(cfg_ekf, filter_cls=UnscentedKalmanFilter)
    runs_ekf, runs_ukf, diff = paired(cfg_ekf, cfg_ukf, n_runs, seed, n_jobs=-1)
    diff_json = {k: {"mean": m, "ci95": c, "n": n} for k, (m, c, n) in diff.items()}
    save_results(f"results/compare_filters_{name}_ekf", runs_ekf, cfg_ekf, seed)
    save_results(
        f"results/compare_filters_{name}_ukf",
        runs_ukf,
        cfg_ukf,
        seed,
        extra={"paired_diff_ukf_minus_ekf": diff_json},
    )
    print(f"{name}  (UKF - EKF, {n_runs} paired runs, seed {seed})")
    for key, (mean, ci, n) in diff.items():
        print(f"  {key:20s} {mean:+8.3f} ± {ci:.3f}  (n={n})")
print("RMSE counts only truth-track pairs matched within 100 m.")
