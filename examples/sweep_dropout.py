"""Dropout-only link sweep with infinite range (review item 5).

T15 mixed range and dropout, so its "link quality" axis became a connectivity axis.
Here every link has infinite range and only the Bernoulli dropout varies, so the
communication graph is complete before dropout. Scenario: experiments/scenarios.py::swarm
(CI fusion). Paired differences dropout p - dropout 0 per (drones, targets) cell,
Bonferroni over all of them.

Usage: uv run python examples/sweep_dropout.py [n_runs] [seed] [n_jobs]
  defaults: 100, 33, 9. Writes docs/results/dropout_sweep{.csv,_diffs.csv,.json}.
"""

import json
import sys
from dataclasses import replace

from swarmtrack.experiments.compare import bonferroni_z, paired_diff
from swarmtrack.experiments.results import git_revision
from swarmtrack.experiments.runner import Config, DecentralizedConfig
from swarmtrack.experiments.scenarios import swarm
from swarmtrack.experiments.sweep import save_table, sweep, sweep_table

args = [int(a) for a in sys.argv[1:]] + [100, 33, 9][len(sys.argv) - 1 :]
n_runs, seed, n_jobs = args[:3]
out = "docs/results/dropout_sweep"
base = Config(birth_spread=1000.0, diagnostics=True)
DRONES, TARGETS, DROPOUT = (2, 4, 8), (6, 12), (0.0, 0.2, 0.5, 0.8)
METRICS = ("ospa", "ospa_miss", "ospa_false", "false_tracks", "isolated_frac_drones")


def build(b, n_drones, n_targets, dropout):
    cfg = swarm(b, n_drones=n_drones, n_targets=n_targets, comm="perfect")
    return replace(cfg, decentralized=DecentralizedConfig(dropout=dropout))


grid = {"n_drones": DRONES, "n_targets": TARGETS, "dropout": DROPOUT}
cells = sweep(base, grid, n_runs, seed, n_jobs=n_jobs, build=build)
save_table(sweep_table(cells), f"{out}.csv")

runs = {(p["n_drones"], p["n_targets"], p["dropout"]): r for p, r in cells}
n_cmp = len(DRONES) * len(TARGETS) * (len(DROPOUT) - 1) * len(METRICS)
z = bonferroni_z(n_cmp)
diffs = []
for nd in DRONES:
    for nt in TARGETS:
        for p in DROPOUT[1:]:
            d = paired_diff(runs[(nd, nt, 0.0)], runs[(nd, nt, p)])
            for m in METRICS:
                mean, ci, n = d[m]
                diffs.append(
                    {
                        "n_drones": nd,
                        "n_targets": nt,
                        "dropout": p,
                        "metric": m,
                        "diff": mean,
                        "ci": ci,
                        "ci_bonf": ci * z / 1.96,
                        "n_pairs": n,
                    }
                )
                if m == "ospa":
                    flag = "*" if abs(mean) > ci * z / 1.96 else " "
                    print(
                        f"{nd} drones {nt:2d} targets dropout {p:.1f}: "
                        f"OSPA {mean:+6.2f} ± {ci:.2f}{flag}"
                    )
save_table(diffs, f"{out}_diffs.csv")
with open(f"{out}.json", "w") as f:
    meta = {"command": "uv run python " + " ".join(sys.argv), "git": git_revision()}
    json.dump(meta | {"seed": seed, "n_runs": n_runs, "n_comparisons": n_cmp}, f, indent=1)
print(f"* = Bonferroni-corrected 95% CI excludes 0 ({n_cmp} comparisons).")
