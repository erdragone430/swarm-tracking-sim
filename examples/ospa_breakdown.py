"""Where the decentralized OSPA gap comes from (review item 1).

Splits OSPA (c = 100 m, p = 1) into localization, cut-off (a pair farther than c),
missed-target and false-track parts, for the T14c drones scenario (configs/drones.toml:
a surveillance radar node and two drone nodes with one steerable beam each), centralized
vs. decentralized CI fusion at dropout 0, per node type. Paired on the same seeds;
differences are decentralized - centralized, Bonferroni over the whole table.

Usage: uv run python examples/ospa_breakdown.py [n_runs] [seed] [n_jobs]
  defaults: 200, 30, 9. Writes docs/results/ospa_breakdown*.{csv,json}.
"""

import json
import sys
from dataclasses import replace

import numpy as np

from swarmtrack.experiments.compare import bonferroni_z
from swarmtrack.experiments.config_io import load_config
from swarmtrack.experiments.results import git_revision, save_results
from swarmtrack.experiments.runner import DecentralizedConfig, mean_ci, run_many

args = [int(a) for a in sys.argv[1:]] + [200, 30, 9][len(sys.argv) - 1 :]
n_runs, seed, n_jobs = args[:3]
out = "docs/results/ospa_breakdown"

base = replace(load_config("configs/drones.toml"), diagnostics=True)
configs = {
    "central": base,
    "ci_d0": replace(base, decentralized=DecentralizedConfig()),
    "none_d0": replace(base, decentralized=DecentralizedConfig(fusion="none")),
}
runs = {}
for name, cfg in configs.items():
    runs[name] = run_many(cfg, n_runs, seed, n_jobs)
    save_results(f"{out}_{name}", runs[name], cfg, seed)

PARTS = ("ospa", "ospa_loc", "ospa_cut", "ospa_miss", "ospa_false", "n_tracks")
VIEWS = {  # how a decentralized run is scored, per metric key
    "node_avg": lambda r, k: r[k],
    "surveillance": lambda r, k: r[f"{k}@surveillance"],
    "drones": lambda r, k: (r[f"{k}@uav0"] + r[f"{k}@uav1"]) / 2,
}
z = bonferroni_z(2 * len(VIEWS) * len(PARTS))
table = []
central = {k: np.array([r[k] for r in runs["central"]]) for k in PARTS}
for dec in ("ci_d0", "none_d0"):
    for view, get in VIEWS.items():
        for k in PARTS:
            v = np.array([get(r, k) for r in runs[dec]])
            m, c, n = mean_ci(v - central[k])
            row = {"variant": dec, "view": view, "metric": k, "central": central[k].mean()}
            row |= {"value": v.mean(), "diff": m, "ci95": c, "ci95_bonferroni": c * z / 1.96}
            table.append(row | {"n": n})
print(f"decentralized - central, {n_runs} paired runs, seed {seed} (* Bonferroni)")
print(f"{'variant':8s} {'view':12s} {'metric':11s} {'central':>8s} {'value':>8s}  diff")
for r in table:
    flag = "*" if abs(r["diff"]) > r["ci95_bonferroni"] else " "
    print(
        f"{r['variant']:8s} {r['view']:12s} {r['metric']:11s} {r['central']:8.2f} "
        f"{r['value']:8.2f}  {r['diff']:+7.2f} ± {r['ci95']:.2f}{flag}"
    )
with open(f"{out}.json", "w") as f:
    json.dump(
        {
            "command": "uv run python " + " ".join(sys.argv),
            "git": git_revision(),
            "seed": seed,
            "n_runs": n_runs,
            "n_comparisons": 2 * len(VIEWS) * len(PARTS),
            "table": table,
        },
        f,
        indent=1,
    )
