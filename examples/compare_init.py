"""Paired comparison of two-point vs. single-point track initialization.

Usage: uv run python examples/compare_init.py [n_runs] [seed]
Writes docs/results/init_<scenario>_{single,two_point}.{csv,json}.
"""

import sys
from dataclasses import replace

from scipy.stats import norm

from swarmtrack.experiments.compare import paired
from swarmtrack.experiments.results import save_results
from swarmtrack.experiments.runner import Config

n_runs = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0

scenarios = {"default": Config(), "clutter30": Config(clutter_rate=30.0)}
n_comparisons = len(scenarios) * 7  # 7 metrics per scenario
z_bonf = norm.ppf(1 - 0.025 / n_comparisons)

for name, cfg_single in scenarios.items():
    cfg_two = replace(cfg_single, init="two_point")
    runs_a, runs_b, diff = paired(cfg_single, cfg_two, n_runs, seed, n_jobs=-1)
    diff_json = {k: {"mean": m, "ci95": c, "n": n} for k, (m, c, n) in diff.items()}
    save_results(f"docs/results/init_{name}_single", runs_a, cfg_single, seed)
    save_results(
        f"docs/results/init_{name}_two_point",
        runs_b,
        cfg_two,
        seed,
        extra={
            "paired_diff_two_point_minus_single": diff_json,
            "bonferroni_z": z_bonf,
            "n_comparisons": n_comparisons,
        },
    )
    print(f"{name}: two_point - single, {n_runs} paired runs, seed {seed}")
    for key, (mean, ci, n) in diff.items():
        ci_b = ci * z_bonf / 1.96
        flag = "*" if abs(mean) > ci_b else " "
        print(f"  {key:20s} {mean:+8.3f} ± {ci:.3f}  (Bonferroni ± {ci_b:.3f}){flag} n={n}")
print(f"* = Bonferroni-corrected 95% CI excludes 0 ({n_comparisons} comparisons, z={z_bonf:.2f}).")
print("RMSE counts only truth-track pairs matched within 100 m.")
