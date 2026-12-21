"""T08: tracker step time vs. number of targets, reference loops vs. the fast path.

One run per cell (seed 0, 40 steps, 30 clutter points per scan, birth spread 2 km),
single process. Reports the mean wall time per scan step and checks that both paths
give identical metrics. Also profiles the fast path at the largest size.

Usage: uv run python examples/bench_scaling.py [sizes]   (default "10,50,100,300")
Writes docs/results/scaling_bench.{csv,json}.
"""

import cProfile
import csv
import io
import json
import pstats
import sys
import time
from dataclasses import replace

from swarmtrack.experiments.results import git_revision
from swarmtrack.experiments.runner import Config, run_once

sizes = [int(n) for n in (sys.argv[1] if len(sys.argv) > 1 else "10,50,100,300").split(",")]
rows = []
for n in sizes:
    cfg = Config(n_targets=n, n_steps=40, clutter_rate=30.0, birth_spread=2000.0)
    res = {}
    for name, c in (("reference", cfg), ("fast", replace(cfg, fast=True))):
        t0 = time.perf_counter()
        res[name] = run_once(c, 0)
        res[name + "_s"] = (time.perf_counter() - t0) / (cfg.n_steps + 1)
    same = all(
        abs(res["fast"][k] - res["reference"][k]) <= 1e-9 * max(1, abs(res["reference"][k]))
        for k in res["reference"]
    )
    rows.append(
        {
            "n_targets": n,
            "reference_ms_per_step": 1e3 * res["reference_s"],
            "fast_ms_per_step": 1e3 * res["fast_s"],
            "speedup": res["reference_s"] / res["fast_s"],
            "identical_metrics": same,
        }
    )
    print(rows[-1], flush=True)

rev = git_revision()
with open("docs/results/scaling_bench.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=[*rows[0], "git"])
    w.writeheader()
    w.writerows({**r, "git": rev} for r in rows)
meta = {"command": "uv run python " + " ".join(sys.argv), "git": rev, "seed": 0, "rows": rows}
with open("docs/results/scaling_bench.json", "w") as f:
    json.dump(meta, f, indent=2)

prof = cProfile.Profile()
big = Config(n_targets=sizes[-1], n_steps=40, clutter_rate=30.0, birth_spread=2000.0, fast=True)
prof.runcall(run_once, big, 0)
out = io.StringIO()
pstats.Stats(prof, stream=out).sort_stats("tottime").print_stats(12)
print(out.getvalue())
