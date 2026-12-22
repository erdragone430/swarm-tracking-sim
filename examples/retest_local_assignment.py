"""T16 variant (b) re-test: does the 16 x 24 @ 5 km win hold on a fresh seed?

examples/local_assignment_study.py (seed 22) found one setting where the local network
beat the neighbourhood Hungarian. This script trains nothing: it loads that model
(models/local_assignment_gnn.pt) and repeats only that setting on a new seed, with the
same methods and per-run gaps (one sample per run, paired over runs). One comparison,
so no Bonferroni correction.

Usage: uv run python examples/retest_local_assignment.py n_runs seed n_jobs
Writes docs/results/local_assignment_retest.json.
"""

import json
import sys

import numpy as np
from joblib import Parallel, delayed

from swarmtrack.decision import learned
from swarmtrack.decision.local import (
    joint_value,
    local_greedy,
    local_hungarian,
    local_learned,
    neighbourhoods,
)
from swarmtrack.experiments.results import git_revision
from swarmtrack.experiments.runner import Config, mean_ci
from swarmtrack.experiments.scenarios import swarm

n_runs, seed, n_jobs = [int(a) for a in sys.argv[1:4]]
MODEL = "models/local_assignment_gnn.pt"
SIZE, RANGE = (16, 24), 5000.0


def run_gaps(ss):
    """Mean gap per method over the decision steps of one run (as in the study)."""
    m = learned.load(MODEL)
    cfg = swarm(Config(birth_spread=1000.0), *SIZE, "central")
    gaps = {"local greedy": [], "neighbourhood hungarian": [], "local learned": []}
    for G, D, X in learned.record_instances(cfg, ss, positions=True):
        opt = joint_value(G, learned.label(G))
        if opt <= 0:
            continue
        N = neighbourhoods(X, RANGE)
        gaps["local greedy"].append(1 - joint_value(G, local_greedy(G)) / opt)
        gaps["neighbourhood hungarian"].append(1 - joint_value(G, local_hungarian(G, N)) / opt)
        gaps["local learned"].append(1 - joint_value(G, local_learned(m, G, D, N)) / opt)
    return {k: float(np.mean(v)) for k, v in gaps.items()}


runs = Parallel(n_jobs=n_jobs)(
    delayed(run_gaps)(ss) for ss in np.random.SeedSequence(seed).spawn(n_runs)
)
res = {}
for method in runs[0]:
    m, c, n = mean_ci([r[method] for r in runs])
    res[method] = {"mean": m, "ci95": c, "n": n}
    print(f"{method:24s} gap {m:.4f} ± {c:.4f}")
m, c, n = mean_ci([r["local learned"] - r["neighbourhood hungarian"] for r in runs])
res["local learned - neighbourhood hungarian"] = {"mean": m, "ci95": c, "n": n}
print(f"local learned - neighbourhood hungarian: {m:+.4f} ± {c:.4f}")
out = {
    "command": "uv run python " + " ".join(sys.argv),
    "git": git_revision(),
    "seed": seed,
    "n_runs": n_runs,
    "model": MODEL,
    "drones": SIZE[0],
    "targets": SIZE[1],
    "range_m": RANGE,
    "results": res,
    "runs": runs,
}
with open("docs/results/local_assignment_retest.json", "w") as f:
    json.dump(out, f, indent=2)
