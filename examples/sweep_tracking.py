"""Sweep n_confirm x max_miss_confirmed on the default config (exploratory).

Usage: uv run python examples/sweep_tracking.py [n_runs] [seed]
Writes docs/results/sweep_nconfirm_maxmiss.{csv,json} and docs/figures/sweep_*.png.
Differences are paired against the default cell (n_confirm=3, max_miss_confirmed=5),
with Bonferroni-corrected CIs over all other cells x metrics.
"""

import json
import sys
from pathlib import Path

from swarmtrack.experiments.results import config_to_dict, git_revision
from swarmtrack.experiments.runner import Config
from swarmtrack.experiments.sweep import save_table, sweep, sweep_table
from swarmtrack.viz import plots

n_runs = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 2
grid = {"n_confirm": [2, 3, 4, 5], "max_miss_confirmed": [3, 5, 8, 12]}
reference = {"n_confirm": 3, "max_miss_confirmed": 5}
base = Config()

rows = sweep_table(sweep(base, grid, n_runs, seed), reference=reference)
out = Path("docs/results/sweep_nconfirm_maxmiss")
save_table(rows, out.with_suffix(".csv"))
meta = {
    "command": " ".join(["python", *sys.argv]),
    "git": git_revision(),
    "seed": seed,
    "n_runs": n_runs,
    "grid": grid,
    "reference": reference,
    "base_config": config_to_dict(base),
    "note": "exploratory; claim differences only where |diff| > diff_ci_bonf",
}
out.with_suffix(".json").write_text(json.dumps(meta, indent=2))

fig_dir = Path("docs/figures")
fig_dir.mkdir(parents=True, exist_ok=True)
titles = {
    "ospa": "Mean OSPA [m] (lower is better)",
    "id_switches": "ID switches per run (lower is better)",
    "continuity": "Continuity (higher is better)",
    "false_tracks": "False confirmed tracks per step",
}
for metric, title in titles.items():
    full = f"{title}, {n_runs} runs, seed {seed}"
    plots.save(
        plots.heatmap(
            rows,
            "max_miss_confirmed",
            "n_confirm",
            metric,
            title=full,
            fmt="{:.3f}" if metric != "ospa" else "{:.2f}",
        ),
        fig_dir / f"sweep_{metric}_heatmap.png",
    )
    plots.save(
        plots.lines(rows, "max_miss_confirmed", "n_confirm", metric, title=full),
        fig_dir / f"sweep_{metric}_lines.png",
    )

print(f"{'nc':>3} {'mm':>3} | metric               mean ± ci        diff vs (3,5) ± Bonferroni")
for r in rows:
    if r["metric"] in titles:
        flag = "*" if abs(r["diff"]) > r["diff_ci_bonf"] else " "
        print(
            f"{r['n_confirm']:>3} {r['max_miss_confirmed']:>3} | {r['metric']:15s} "
            f"{r['mean']:8.3f} ± {r['ci']:.3f}   {r['diff']:+8.3f} ± {r['diff_ci_bonf']:.3f}{flag}"
        )
