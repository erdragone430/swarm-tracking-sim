"""Compare IMM variant B (turn rate in the state) with variant A and CV, on FRESH seeds.

Tuned values (tuning seed 1000; docs/results/tuning_imm.csv, tuning_imm_B.csv):
  cv        CV, tracker q = truth q (0.5)
  cv_tuned  CV, tracker q = 100
  imm_a3    CV + CT(+-0.1), p_stay 0.95, q_cv 0.1, q_ct 20
  imm_b     CV + CT(omega in the state), p_stay 0.95, q_cv 0.1, q_ct 20, sigma_omega 0.03
  imm_b_ukf the same with UKF mode filters (unscented turn prediction)
Paired on the same seeds, maneuvering and non-maneuvering scenario.

Usage: uv run python examples/compare_imm_b.py [n_runs] [seed]   (defaults 1000, 7)
"""

import sys
from dataclasses import replace

from swarmtrack.estimation.imm import ImmConfig
from swarmtrack.estimation.ukf import UnscentedKalmanFilter
from swarmtrack.experiments.compare import multi_study
from swarmtrack.experiments.config_io import load_config

n_runs = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 7
assert seed < 1000, "report on fresh seeds, not tuning seeds"

IMM_A3 = ImmConfig(omegas=(0.1, -0.1), p_stay=0.95, q_cv=0.1, q_ct=20.0)
IMM_B = ImmConfig(estimate_omega=True, p_stay=0.95, q_cv=0.1, q_ct=20.0, sigma_omega=0.03)
pairs = [("cv", "imm_b"), ("cv_tuned", "imm_b"), ("imm_a3", "imm_b"), ("imm_b", "imm_b_ukf")]
for scenario in ("maneuvering", "baseline"):
    base = load_config(f"configs/{scenario}.toml")
    configs = {
        "cv": base,
        "cv_tuned": replace(base, tracker_q=100.0),
        "imm_a3": replace(base, imm=IMM_A3),
        "imm_b": replace(base, imm=IMM_B),
        "imm_b_ukf": replace(base, imm=IMM_B, filter_cls=UnscentedKalmanFilter),
    }
    print(f"=== scenario: {scenario}")
    multi_study(
        configs,
        pairs,
        n_runs,
        seed,
        f"docs/results/immb_{scenario}",
        metrics=("ospa", "rmse", "id_switches", "continuity", "false_tracks", "nees"),
    )
