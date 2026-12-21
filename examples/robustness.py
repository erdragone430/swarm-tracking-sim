"""T04c: robustness to model mismatch (tracker assumes the wrong q or R).

Non-maneuvering scenario (the only one where a "true" q exists). One parameter at a time
is scaled by 0.5 or 2 as a VARIANCE factor (q, or R = diag(sigma^2), i.e. sigma x 1/sqrt 2
or sqrt 2), for CV-EKF (tracker_q) and IMM A3 (q_cv and q_ct both scaled). Paired
against the matched tracker on the same seeds; Bonferroni over all cells x metrics.
Pd is not part of the GNN tracker's model, so it has no mismatch to test until JPDA (T07).

Usage: uv run python examples/robustness.py [n_runs] [seed]   (defaults 1000, 8)
"""

import sys
from dataclasses import replace
from math import sqrt

from swarmtrack.estimation.imm import ImmConfig
from swarmtrack.experiments.compare import multi_study
from swarmtrack.experiments.config_io import load_config

n_runs = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 8
base = load_config("configs/baseline.toml")
IMM = ImmConfig(omegas=(0.1, -0.1), p_stay=0.95, q_cv=0.1, q_ct=20.0)  # tuned, T04b

configs, pairs = {}, []
for fam, cfg in (("cv", base), ("imm", replace(base, imm=IMM))):
    configs[fam] = cfg
    for f in (0.5, 2.0):
        if fam == "cv":
            configs[f"{fam}_q{f}"] = replace(cfg, tracker_q=cfg.q * f)
        else:
            configs[f"{fam}_q{f}"] = replace(
                cfg, imm=replace(IMM, q_cv=IMM.q_cv * f, q_ct=IMM.q_ct * f)
            )
        configs[f"{fam}_R{f}"] = replace(
            cfg, tracker_sigma_r=cfg.sigma_r * sqrt(f), tracker_sigma_ang=cfg.sigma_ang * sqrt(f)
        )
        pairs += [(fam, f"{fam}_q{f}"), (fam, f"{fam}_R{f}")]

multi_study(
    configs,
    pairs,
    n_runs,
    seed,
    "docs/results/robustness",
    metrics=("ospa", "rmse", "id_switches", "nees"),
)
