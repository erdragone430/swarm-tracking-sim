"""Confirmatory test of the hypothesis from T02a (exploratory, seed 0, 200 runs):

    H: with high angle noise (sigma_ang = 0.05 rad), the UKF has fewer ID switches
       than the EKF (paired difference UKF - EKF < 0).

Pre-specified before running: one metric (id_switches), fresh seed 4, 1000 paired runs,
two conditions (the new default with two-point init, and the original single-point init
in which the hypothesis was formed), Bonferroni over the 2 conditions. "Confirmed" in a
condition means the corrected 95% CI lies entirely below 0.

Usage: uv run python examples/confirm_ukf_id_switches.py [n_runs] [seed]
Writes docs/results/confirm_ukf_idsw_<condition>_{ekf,ukf}.{csv,json}.
"""

import sys
from dataclasses import replace

from swarmtrack.estimation.ukf import UnscentedKalmanFilter
from swarmtrack.experiments.compare import bonferroni_z, paired
from swarmtrack.experiments.results import save_results
from swarmtrack.experiments.runner import Config

n_runs = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 4
conditions = {
    "two_point": Config(sigma_ang=0.05),
    "single": Config(sigma_ang=0.05, init="single"),
}
z = bonferroni_z(len(conditions))
for name, cfg in conditions.items():
    cfg_ukf = replace(cfg, filter_cls=UnscentedKalmanFilter)
    runs_e, runs_u, diff = paired(cfg, cfg_ukf, n_runs, seed, n_jobs=-3)
    mean, ci, n = diff["id_switches"]
    ci_b = ci * z / 1.96
    verdict = "CONFIRMED" if mean + ci_b < 0 else "NOT CONFIRMED"
    result = {
        "metric": "id_switches",
        "mean": mean,
        "ci95": ci,
        "ci95_bonferroni": ci_b,
        "n": n,
        "verdict": verdict,
        "hypothesis": "UKF - EKF id_switches < 0",
    }
    save_results(f"docs/results/confirm_ukf_idsw_{name}_ekf", runs_e, cfg, seed)
    save_results(
        f"docs/results/confirm_ukf_idsw_{name}_ukf",
        runs_u,
        cfg_ukf,
        seed,
        extra={"confirmatory_test": result},
    )
    ekf_mean = sum(r["id_switches"] for r in runs_e) / n_runs
    print(
        f"{name}: EKF ID switches {ekf_mean:.3f}; UKF - EKF = {mean:+.3f} ± {ci:.3f} "
        f"(Bonferroni ± {ci_b:.3f}), n={n} -> {verdict}",
        flush=True,
    )
