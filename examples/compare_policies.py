"""T12b: beam-pointing policies for steerable sensors, paired on the same seeds.

Scenario configs/beams.toml: a surveillance radar scanning every 5 steps starts tracks;
two precise steerable radars (one beam each) refine them. Policies: hungarian, auction,
greedy (all maximizing expected information gain), random, nearest, round_robin.
Paired differences to hungarian, Bonferroni over 5 pairs x all metrics.
Figure: mean OSPA and mean trace(P_pos) per policy with 95% CIs.

Usage: uv run python examples/compare_policies.py [n_runs] [seed]   defaults: 200, 14
Writes docs/results/policies_*.{csv,json} and docs/figures/policies.png.
"""

import sys
from dataclasses import replace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from swarmtrack.experiments.compare import multi_study
from swarmtrack.experiments.config_io import load_config
from swarmtrack.experiments.results import load_results
from swarmtrack.experiments.runner import mean_ci
from swarmtrack.viz.plots import CATEGORICAL

n_runs, seed = ([int(a) for a in sys.argv[1:]] + [200, 14][len(sys.argv) - 1 :])[:2]
cfg = load_config("configs/beams.toml")
# the policies of T12b; "learned" and "lookahead" came later and have their own studies
POLICIES = ("hungarian", "auction", "greedy", "random", "nearest", "round_robin")
configs = {p: replace(cfg, policy=p) for p in POLICIES}
pairs = [("hungarian", p) for p in POLICIES if p != "hungarian"]
multi_study(configs, pairs, n_runs, seed, "docs/results/policies")
runs = {p: load_results(f"docs/results/policies_{p}")[0] for p in POLICIES}

# Two panels (different units), one dot + 95% CI per policy, sorted by OSPA
stats = {p: {k: mean_ci([r[k] for r in runs[p]]) for k in ("ospa", "trace_p")} for p in POLICIES}
order = sorted(POLICIES, key=lambda p: stats[p]["ospa"][0], reverse=True)
fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
for ax, (key, label) in zip(
    axes,
    (("ospa", "mean OSPA [m]"), ("trace_p", "mean trace of position covariance [m²]")),
    strict=True,
):
    for y, p in enumerate(order):
        m, ci = stats[p][key][:2]
        ax.errorbar(
            m,
            y,
            xerr=ci,
            fmt="o",
            ms=8,
            lw=2,
            capsize=0,
            color=CATEGORICAL[0],
            markeredgecolor="white",
            markeredgewidth=1,
        )
    ax.set_xlabel(label)
    ax.grid(axis="x", color="#e5e5e5", lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
axes[1].set_xscale("log")
axes[0].set_yticks(range(len(order)), order)
fig.suptitle(f"Beam-pointing policies ({n_runs} paired runs, seed {seed}; 95% CI)", fontsize=10)
fig.tight_layout()
fig.savefig("docs/figures/policies.png", dpi=150)
print("wrote docs/figures/policies.png")
