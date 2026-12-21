"""Evaluate tuned IMM variant A against CV filters on FRESH seeds (paired).

Tuned values come from examples/tune_imm.py (seed 1000, docs/results/tuning_imm.csv).
Configs (all EKF mode filters):
  cv        CV, tracker q = truth q (0.5)
  cv_tuned  CV, tracker q = 100 (best on the maneuvering tuning seeds)
  imm_a3    CV + CT(+-0.1), p_stay 0.95, q_cv 0.1, q_ct 20
  imm_a7    CV + CT(+-0.05, +-0.1, +-0.15), p_stay 0.9, q_cv 0.1, q_ct 5   (bank ablation)
on the maneuvering and the non-maneuvering scenario.

Usage: uv run python examples/compare_imm.py [n_runs] [seed]   (defaults 1000, 6)
Writes docs/results/imm_<scenario>_<config>.{csv,json} and imm_<scenario>_pairs.json.
"""

import sys
from dataclasses import replace

from swarmtrack.estimation.imm import ImmConfig
from swarmtrack.experiments.compare import multi_study
from swarmtrack.experiments.config_io import load_config

n_runs = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 6
assert seed < 1000, "report on fresh seeds, not tuning seeds"

IMM_A3 = ImmConfig(omegas=(0.1, -0.1), p_stay=0.95, q_cv=0.1, q_ct=20.0)
IMM_A7 = ImmConfig(omegas=(0.05, -0.05, 0.1, -0.1, 0.15, -0.15), p_stay=0.9, q_cv=0.1, q_ct=5.0)
pairs = [("cv", "imm_a3"), ("cv_tuned", "imm_a3"), ("imm_a3", "imm_a7")]
for scenario in ("maneuvering", "baseline"):
    base = load_config(f"configs/{scenario}.toml")
    configs = {
        "cv": base,
        "cv_tuned": replace(base, tracker_q=100.0),
        "imm_a3": replace(base, imm=IMM_A3),
        "imm_a7": replace(base, imm=IMM_A7),
    }
    print(f"=== scenario: {scenario}")
    multi_study(
        configs,
        pairs,
        n_runs,
        seed,
        f"docs/results/imm_{scenario}",
        metrics=("ospa", "rmse", "id_switches", "continuity", "false_tracks", "nees"),
    )
