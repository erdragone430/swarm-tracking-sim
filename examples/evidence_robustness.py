"""Does evidence sharing still match the central tracker when the links are imperfect?

Scenario: configs/drones.toml. Two studies, each paired over runs on one seed.
  links: central, neither message and both, for perfect links, dropout 0.2 and 0.5
         (infinite range), and a range of 10, 8 and 6 km (no dropout). The drones start
         8.0 km from the radar node and 11.3 km from each other: 10 km cuts only the
         drone-drone link; 8 and 6 km cut every link, for the whole run (a cut-off drone has
         no tracks, so it never flies closer). Central has every measurement and does not
         depend on the links.
  rule:  both messages with and without the re-acceptance rule (a node that dropped a
         neighbour's track takes it back only after a new hit), at dropout 0 and 0.5.
Differences b - a; Bonferroni over all pairs x metrics of the study.

Usage: uv run python examples/evidence_robustness.py links|rule [n_runs] [seed] [n_jobs]
  defaults: 200, 36 (links) or 37 (rule), -3.
Writes docs/results/evidence_<study>{.json,_<config>.{csv,json}}.
"""

import json
import sys
from dataclasses import replace

from swarmtrack.experiments.compare import bonferroni_z, paired_diff
from swarmtrack.experiments.config_io import load_config
from swarmtrack.experiments.results import command_line, git_revision, save_results
from swarmtrack.experiments.runner import DecentralizedConfig, mean_ci, run_many

study = sys.argv[1]
args = [int(a) for a in sys.argv[2:]]
n_runs, seed, n_jobs = (args + [200, {"links": 36, "rule": 37}[study], -3][len(args) :])[:3]
base = replace(load_config("configs/drones.toml"), diagnostics=True)
METRICS = ("ospa", "ospa_loc", "ospa_cut", "ospa_miss", "ospa_false", "confirmation_delay")
METRICS += ("nees", "beams_clutter", "beams_idle", "isolated_frac_drones", "never_connected")


def dec(share=True, **kw):
    d = DecentralizedConfig(share_looks=share, share_tentative=share, **kw)
    return replace(base, decentralized=d)


if study == "links":
    links = {
        "perfect": {},
        "drop20": {"dropout": 0.2},
        "drop50": {"dropout": 0.5},
        "range10": {"comm_range": 10_000.0},
        "range8": {"comm_range": 8_000.0},
        "range6": {"comm_range": 6_000.0},
    }
    configs, pairs = {"central": base}, []
    for name, kw in links.items():
        a, b = f"{name}_neither", f"{name}_both"
        configs |= {a: dec(False, **kw), b: dec(True, **kw)}
        pairs += [("central", a), ("central", b), (a, b)]
        if name != "perfect":
            pairs += [("perfect_neither", a), ("perfect_both", b)]
else:
    configs, pairs = {}, []
    for name, p in (("perfect", 0.0), ("drop50", 0.5)):
        a, b = f"{name}_rule", f"{name}_no_rule"
        configs |= {a: dec(dropout=p), b: dec(dropout=p, reaccept_needs_hit=False)}
        pairs.append((a, b))

out = f"docs/results/evidence_{study}"
runs = {}
for name, cfg in configs.items():
    rs = run_many(cfg, n_runs, seed, n_jobs)
    save_results(f"{out}_{name}", rs, cfg, seed)
    # the central tracker has no links, so its isolation metrics are NaN
    runs[name] = [{m: r.get(m, float("nan")) for m in METRICS} for r in rs]

n_cmp = len(pairs) * len(METRICS)
z = bonferroni_z(n_cmp)
means = {}
print(f"{n_runs} runs, seed {seed}")
for name, rs in runs.items():
    stats = {m: mean_ci([r[m] for r in rs]) for m in METRICS}
    means[name] = {m: {"mean": a, "ci95": c, "n": n} for m, (a, c, n) in stats.items() if n}
    print(
        name,
        *(f"{m} {v['mean']:.3f} ± {v['ci95']:.3f}" for m, v in means[name].items()),
        sep="\n  ",
    )
table = []
for a, b in pairs:
    print(f"{b} - {a}")
    for m, (mean, ci, n) in paired_diff(runs[a], runs[b]).items():
        if n == 0:
            continue
        row = {"a": a, "b": b, "metric": m, "mean": mean, "ci95": ci, "n": n}
        table.append(row | {"ci95_bonferroni": ci * z / 1.96})
        print(f"  {m:20s} {mean:+8.3f} ± {ci:.3f} {'*' if abs(mean) > ci * z / 1.96 else ''}")
print(f"* = Bonferroni-corrected 95% CI excludes 0 ({n_cmp} comparisons).")
with open(f"{out}.json", "w") as f:
    meta = {"command": command_line(), "git": git_revision(), "seed": seed, "n_runs": n_runs}
    json.dump(meta | {"n_comparisons": n_cmp, "means": means, "pairs": table}, f, indent=1)
