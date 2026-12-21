"""T07b: is the IMM's straight-flight cost real or a tuning artifact?

The IMM (variant A3) and the CV q are re-tuned on the MIXED scenario (half the targets
maneuver; examples/tune_imm.py 200 1001 CV,A3 configs/mixed.toml), and compared on
FRESH seeds against the T04b IMM (tuned on maneuvering targets only):
  cv         CV, tracker q = truth q
  cv_mixed   CV, q tuned on the mixed scenario
  imm_t04b   A3 tuned on maneuvering targets (p_stay 0.95, q_cv 0.1, q_ct 20)
  imm_mixed  A3 tuned on the mixed scenario
in the straight (baseline), maneuvering and mixed scenarios.

Usage: uv run python examples/compare_imm_mixed.py [n_runs] [seed]   (defaults 1000, 13)
"""

import csv
import sys
from dataclasses import replace

from swarmtrack.estimation.imm import ImmConfig
from swarmtrack.experiments.compare import multi_study
from swarmtrack.experiments.config_io import load_config

n_runs = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 13
assert seed < 1000, "report on fresh seeds, not tuning seeds"

rows = list(csv.DictReader(open("docs/results/tuning_imm_mixed.csv")))
best = {
    f: min((r for r in rows if r["family"] == f), key=lambda r: float(r["ospa"]))
    for f in ("CV", "A3")
}
q_mixed = float(best["CV"]["tracker_q"])
a = best["A3"]
IMM_MIXED = ImmConfig(
    omegas=(0.1, -0.1), p_stay=float(a["p_stay"]), q_cv=float(a["q_cv"]), q_ct=float(a["q_ct"])
)
IMM_T04B = ImmConfig(omegas=(0.1, -0.1), p_stay=0.95, q_cv=0.1, q_ct=20.0)
print(f"tuned on mixed: CV q = {q_mixed}, {IMM_MIXED}")

pairs = [("cv", "imm_mixed"), ("cv_mixed", "imm_mixed"), ("imm_t04b", "imm_mixed")]
for scenario in ("baseline", "maneuvering", "mixed"):
    base = load_config(f"configs/{scenario}.toml")
    configs = {
        "cv": base,
        "cv_mixed": replace(base, tracker_q=q_mixed),
        "imm_t04b": replace(base, imm=IMM_T04B),
        "imm_mixed": replace(base, imm=IMM_MIXED),
    }
    print(f"=== scenario: {scenario}")
    multi_study(
        configs,
        pairs,
        n_runs,
        seed,
        f"docs/results/immmix_{scenario}",
        metrics=("ospa", "rmse", "id_switches", "continuity", "nees"),
    )
