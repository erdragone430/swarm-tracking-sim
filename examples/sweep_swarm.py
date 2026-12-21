"""T15: swarm-scale Monte Carlo: drones x targets x communication quality.

Scenario: experiments/scenarios.py::swarm (a surveillance radar plus n drones with one
precise beam each, information-driven). Comm: "central" (one tracker, reference) or
decentralized with CI fusion over "perfect" (range inf, no dropout), "medium" (10 km,
20% dropout) or "poor" (6 km, 50% dropout) links. All cells share the seeds; paired
differences decentralized - central per (drones, targets), Bonferroni over all of them.

Usage: uv run python examples/sweep_swarm.py [n_runs] [seed]   defaults: 100, 19
Writes docs/results/swarm_sweep{,_diffs}.csv, swarm_sweep.json and
docs/figures/swarm_sweep.png.
"""

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from swarmtrack.experiments.compare import bonferroni_z, paired_diff
from swarmtrack.experiments.results import config_to_dict, git_revision
from swarmtrack.experiments.runner import Config, mean_ci
from swarmtrack.experiments.scenarios import COMM, swarm
from swarmtrack.experiments.sweep import save_table, sweep, sweep_table
from swarmtrack.viz.plots import CATEGORICAL

n_runs, seed = ([int(a) for a in sys.argv[1:]] + [100, 19][len(sys.argv) - 1 :])[:2]
base = Config(birth_spread=1000.0)
DRONES, TARGETS, LINKS = (2, 4, 8), (3, 6, 12), ("central", *COMM)
METRICS = ("ospa", "rmse", "false_tracks", "nees")
grid = {"n_drones": DRONES, "n_targets": TARGETS, "comm": LINKS}
cells = sweep(base, grid, n_runs, seed, build=lambda b, **p: swarm(b, **p))
save_table(sweep_table(cells), "docs/results/swarm_sweep.csv")

runs = {(p["n_drones"], p["n_targets"], p["comm"]): r for p, r in cells}
n_cmp = len(DRONES) * len(TARGETS) * len(COMM) * len(METRICS)
z = bonferroni_z(n_cmp)
diffs = []
for nd in DRONES:
    for nt in TARGETS:
        for link in COMM:
            d = paired_diff(runs[(nd, nt, "central")], runs[(nd, nt, link)])
            for m in METRICS:
                mean, ci, n = d[m]
                diffs.append(
                    {
                        "n_drones": nd,
                        "n_targets": nt,
                        "comm": link,
                        "metric": m,
                        "diff": mean,
                        "ci": ci,
                        "ci_bonf": ci * z / 1.96,
                        "n": n,
                    }
                )
save_table(diffs, "docs/results/swarm_sweep_diffs.csv")
meta = {
    "command": "uv run python " + " ".join(sys.argv),
    "git": git_revision(),
    "seed": seed,
    "n_runs": n_runs,
    "grid": {k: list(v) for k, v in grid.items()},
    "comm_levels": {k: list(v) for k, v in COMM.items()},
    "n_comparisons": n_cmp,
    "base_config": config_to_dict(base),
}
with open("docs/results/swarm_sweep.json", "w") as f:
    json.dump(meta, f, indent=2)

# Figure: OSPA and false tracks vs. number of drones, one panel per number of targets
summary = {(p["n_drones"], p["n_targets"], p["comm"]): r for p, r in cells}
fig, axes = plt.subplots(2, 3, figsize=(11, 6.2), sharex=True)
styles = {"central": dict(color="#666666", ls="--")}
styles |= {link: dict(color=c, ls="-") for link, c in zip(COMM, CATEGORICAL, strict=True)}
for col, nt in enumerate(TARGETS):
    for row, (metric, label) in enumerate(
        (("ospa", "mean OSPA [m]"), ("false_tracks", "false tracks per step"))
    ):
        ax = axes[row, col]
        for link in LINKS:
            stats = [mean_ci([r[metric] for r in summary[(nd, nt, link)]]) for nd in DRONES]
            ax.errorbar(
                DRONES,
                [s[0] for s in stats],
                yerr=[s[1] for s in stats],
                lw=2,
                marker="o",
                ms=6,
                capsize=0,
                **styles[link],
            )
            if col == len(TARGETS) - 1:
                ax.annotate(
                    link,
                    (DRONES[-1], stats[-1][0]),
                    xytext=(6, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=8,
                    color="#191919",
                )
        ax.set_xscale("log", base=2)
        ax.set_xticks(DRONES, [str(d) for d in DRONES])
        ax.grid(color="#e5e5e5", lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        if col == 0:
            ax.set_ylabel(label)
        if row == 0:
            ax.set_title(f"{nt} targets", fontsize=10)
        if row == 1:
            ax.set_xlabel("drones")
fig.suptitle(
    f"Swarm sweep: centralized (dashed) vs. decentralized links "
    f"({n_runs} runs per cell, seed {seed}; 95% CI)",
    fontsize=10,
)
fig.tight_layout()
fig.savefig("docs/figures/swarm_sweep.png", dpi=150)
print("wrote docs/results/swarm_sweep*.csv/json and docs/figures/swarm_sweep.png")
