"""T15: swarm-scale Monte Carlo: drones x targets x communication quality.

Scenario: experiments/scenarios.py::swarm (a surveillance radar plus n drones with one
precise beam each, information-driven). Comm: "central" (one tracker, reference) or
decentralized with CI fusion over "perfect" (range inf, no dropout), "medium" (10 km,
20% dropout) or "poor" (6 km, 50% dropout) links. All cells share the seeds; paired
differences decentralized - central per (drones, targets), Bonferroni over all of them.

Usage: uv run python examples/sweep_swarm.py [n_runs] [seed] [--plot]   defaults: 100, 19
  --plot: only redraw the figure from docs/results/swarm_sweep.csv.
Writes docs/results/swarm_sweep{,_diffs}.csv, swarm_sweep.json and
docs/figures/swarm_sweep.png.
"""

import csv
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from swarmtrack.experiments.compare import bonferroni_z, paired_diff
from swarmtrack.experiments.results import config_to_dict, git_revision
from swarmtrack.experiments.runner import Config
from swarmtrack.experiments.scenarios import COMM, swarm
from swarmtrack.experiments.sweep import save_table, sweep, sweep_table
from swarmtrack.viz.plots import CATEGORICAL

PLOT_ONLY = "--plot" in sys.argv  # redraw the figure from the saved CSV
argv = [a for a in sys.argv[1:] if a != "--plot"]
n_runs, seed = ([int(a) for a in argv] + [100, 19][len(argv) :])[:2]
base = Config(birth_spread=1000.0)
DRONES, TARGETS, LINKS = (2, 4, 8), (3, 6, 12), ("central", *COMM)
METRICS = ("ospa", "rmse", "false_tracks", "nees")
grid = {"n_drones": DRONES, "n_targets": TARGETS, "comm": LINKS}


def run():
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


def plot():
    """OSPA and false tracks vs. number of drones, one panel per number of targets."""
    with open("docs/results/swarm_sweep.csv") as f:
        rows = list(csv.DictReader(f))
    meta = json.load(open("docs/results/swarm_sweep.json"))
    stat = {
        (int(r["n_drones"]), int(r["n_targets"]), r["comm"], r["metric"]): (
            float(r["mean"]),
            float(r["ci"]),
        )
        for r in rows
    }
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.6), sharex=True)
    styles = {"central": dict(color="#666666", ls="--", label="centralized")}
    for link, c in zip(COMM, CATEGORICAL, strict=False):
        rng, drop = COMM[link]
        rng = "inf" if rng == float("inf") else f"{rng / 1000:.0f} km"
        styles[link] = dict(color=c, ls="-", label=f"{link} links (range {rng}, dropout {drop:g})")
    for col, nt in enumerate(TARGETS):
        for row, (metric, label) in enumerate(
            (("ospa", "mean OSPA [m]"), ("false_tracks", "false tracks per step"))
        ):
            ax = axes[row, col]
            for link in LINKS:
                st = [stat[(nd, nt, link, metric)] for nd in DRONES]
                ax.errorbar(
                    DRONES,
                    [s[0] for s in st],
                    yerr=[s[1] for s in st],
                    lw=2,
                    marker="o",
                    ms=6,
                    capsize=0,
                    **styles[link],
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
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=8)
    fig.suptitle(
        f"Swarm sweep, decentralized nodes vs. one central tracker "
        f"({meta['n_runs']} runs per cell, seed {meta['seed']}; 95% CI)",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig("docs/figures/swarm_sweep.png", dpi=150)
    print("wrote docs/figures/swarm_sweep.png")


if not PLOT_ONLY:
    run()
plot()
