"""T07: JPDA and the likelihood-ratio GNN cost vs. GNN (d^2), paired on the same seeds.

Part 1 (acceptance grid): baseline scenario, clutter_rate in {3, 10, 30, 60};
  gnn (d^2), gnn_lr, jpda; Bonferroni over the whole grid. Figures: paired differences to
  GNN (OSPA, false tracks) vs. clutter.
Part 2 (crowded): 8 targets, sigma_r 60 m, sigma_ang 20 mrad, 30 clutter points per
  scan, where gates overlap: gnn, gnn_lr, gnn_nll, jpda, and Pd mismatch for jpda and
  gnn_lr (tracker Pd 0.45 and 0.99 against the true 0.9).

Usage: uv run python examples/compare_jpda.py [n_grid] [seed_grid] [n_crowded] [seed_crowded]
  defaults: 200, 11, 1000, 12
"""

import sys
from dataclasses import replace

from swarmtrack.experiments.compare import multi_study, paired_diff
from swarmtrack.experiments.config_io import load_config
from swarmtrack.experiments.results import load_results
from swarmtrack.viz import plots

args = [int(a) for a in sys.argv[1:]] + [200, 11, 1000, 12][len(sys.argv) - 1 :]
n_grid, seed_grid, n_crowded, seed_crowded = args
METRICS = ("ospa", "rmse", "id_switches", "continuity", "false_tracks", "nees", "jpda_fallback")
base = load_config("configs/baseline.toml")

CLUTTER = (3.0, 10.0, 30.0, 60.0)
pairs = [("gnn", "jpda"), ("gnn", "gnn_lr")]
n_family = len(CLUTTER) * len(pairs) * 8  # 8 metrics per pair
for c in CLUTTER:
    cfg = replace(base, clutter_rate=c)
    configs = {
        "gnn": cfg,
        "gnn_lr": replace(cfg, gnn_cost="lr"),
        "jpda": replace(cfg, association="jpda"),
    }
    print(f"=== clutter_rate {c:g}")
    prefix = f"docs/results/jpda_clutter{c:g}"
    multi_study(configs, pairs, n_grid, seed_grid, prefix, metrics=METRICS, n_comparisons=n_family)

# Figure: paired difference to GNN (d^2) per clutter level, with 95% CIs
diffs = []
for c in CLUTTER:
    ref = load_results(f"docs/results/jpda_clutter{c:g}_gnn")[0]
    for name in ("gnn_lr", "jpda"):
        other = load_results(f"docs/results/jpda_clutter{c:g}_{name}")[0]
        for k in ("ospa", "false_tracks"):
            m, ci, _ = paired_diff(ref, other)[k]
            diffs.append(
                {"clutter": c, "method": f"{name} - gnn", "metric": k, "mean": m, "ci": ci}
            )
colors = {"gnn_lr - gnn": plots.CATEGORICAL[1], "jpda - gnn": plots.CATEGORICAL[2]}
for metric, label in (
    ("ospa", "OSPA difference [m]"),
    ("false_tracks", "false-track difference per step"),
):
    ax = plots.lines(
        diffs,
        "clutter",
        "method",
        metric,
        colors=colors,
        ylabel=label,
        title=f"{label} vs. GNN (d²), paired ({n_grid} runs, seed {seed_grid})",
    )
    ax.axhline(0.0, color=plots.TEXT_2, linewidth=1)
    ax.set_xlabel("clutter points per scan")
    plots.save(ax.figure, f"docs/figures/jpda_clutter_{metric}.png")

print("=== crowded scenario")
crowd = replace(base, n_targets=8, sigma_r=60.0, sigma_ang=0.02, clutter_rate=30.0)
configs = {
    "gnn": crowd,
    "gnn_lr": replace(crowd, gnn_cost="lr"),
    "gnn_nll": replace(crowd, gnn_cost="nll"),
    "jpda": replace(crowd, association="jpda"),
    "jpda_pd0.45": replace(crowd, association="jpda", tracker_pd=0.45),
    "jpda_pd0.99": replace(crowd, association="jpda", tracker_pd=0.99),
    "gnn_lr_pd0.45": replace(crowd, gnn_cost="lr", tracker_pd=0.45),
}
multi_study(
    configs,
    [
        ("gnn", "jpda"),
        ("gnn", "gnn_lr"),
        ("gnn", "gnn_nll"),
        ("jpda", "jpda_pd0.45"),
        ("jpda", "jpda_pd0.99"),
        ("gnn_lr", "gnn_lr_pd0.45"),
    ],
    n_crowded,
    seed_crowded,
    "docs/results/jpda_crowded",
    metrics=METRICS,
)
