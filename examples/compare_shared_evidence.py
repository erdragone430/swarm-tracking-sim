"""Sharing look outcomes and unconfirmed tracks between nodes (review item 3).

Scenario: configs/drones.toml (a surveillance radar node, two drone nodes with one beam
each), dropout 0. Variants: central; decentralized with neither message, look outcomes
only, unconfirmed tracks only, both. 200 paired runs on one seed. Reported: OSPA and its
parts, confirmation delay, NEES, and the share of beam time aimed at clutter tracks
(predicted position over 100 m from every live target) or idle. Differences b - a;
Bonferroni over all pairs x metrics.

Usage: uv run python examples/compare_shared_evidence.py [n_runs] [seed] [n_jobs]
  defaults: 200, 34, -3. Writes docs/results/shared_evidence{.json,_<variant>.{csv,json}}.
"""

import json
import sys
from dataclasses import replace

from swarmtrack.experiments.compare import bonferroni_z, paired_diff
from swarmtrack.experiments.config_io import load_config
from swarmtrack.experiments.results import command_line, git_revision, save_results
from swarmtrack.experiments.runner import DecentralizedConfig, mean_ci, run_many

args = [int(a) for a in sys.argv[1:]]
n_runs, seed, n_jobs = (args + [200, 34, -3][len(args) :])[:3]
out = "docs/results/shared_evidence"
base = replace(load_config("configs/drones.toml"), diagnostics=True)


def dec(looks, tentative):
    d = DecentralizedConfig(share_looks=looks, share_tentative=tentative)
    return replace(base, decentralized=d)


CONFIGS = {
    "central": base,
    "neither": dec(False, False),
    "looks": dec(True, False),
    "tentative": dec(False, True),
    "both": dec(True, True),
}
PAIRS = [("neither", v) for v in ("looks", "tentative", "both")]
PAIRS += [("looks", "both"), ("tentative", "both")]
PAIRS += [("central", v) for v in ("neither", "looks", "tentative", "both")]
METRICS = ("ospa", "ospa_loc", "ospa_cut", "ospa_miss", "ospa_false", "false_tracks")
METRICS += ("confirmation_delay", "continuity", "nees", "beams_clutter", "beams_idle")

runs = {}
for name, cfg in CONFIGS.items():
    runs[name] = run_many(cfg, n_runs, seed, n_jobs)
    save_results(f"{out}_{name}", runs[name], cfg, seed)
runs = {name: [{m: r[m] for m in METRICS} for r in rs] for name, rs in runs.items()}

n_cmp = len(PAIRS) * len(METRICS)
z = bonferroni_z(n_cmp)
means = {
    name: {
        m: dict(zip(("mean", "ci95", "n"), mean_ci([r[m] for r in rs]), strict=True))
        for m in METRICS
    }
    for name, rs in runs.items()
}
print(f"{n_runs} runs, seed {seed}\n{'metric':20s}" + "".join(f"{n:>17s}" for n in CONFIGS))
for m in METRICS:
    cells = [f"{means[n][m]['mean']:9.3f} ± {means[n][m]['ci95']:.3f}" for n in CONFIGS]
    print(f"{m:20s}" + "".join(f"{c:>17s}" for c in cells))
table = []
for a, b in PAIRS:
    print(f"{b} - {a}")
    for m, (mean, ci, n) in paired_diff(runs[a], runs[b]).items():
        row = {"a": a, "b": b, "metric": m, "mean": mean, "ci95": ci, "n": n}
        table.append(row | {"ci95_bonferroni": ci * z / 1.96})
        flag = "*" if abs(mean) > ci * z / 1.96 else ""
        print(f"  {m:20s} {mean:+8.3f} ± {ci:.3f} {flag}")
print(f"* = Bonferroni-corrected 95% CI excludes 0 ({n_cmp} comparisons).")
with open(f"{out}.json", "w") as f:
    meta = {"command": command_line(), "git": git_revision(), "seed": seed, "n_runs": n_runs}
    json.dump(meta | {"n_comparisons": n_cmp, "means": means, "pairs": table}, f, indent=1)
