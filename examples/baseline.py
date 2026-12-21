"""Reference run of the default configuration.

Usage: uv run python examples/baseline.py [n_runs] [seed]
Writes docs/results/baseline_<init>.{csv,json} for the default (two-point) and the
pre-T02d single-point initialization.
"""

import sys

from swarmtrack.experiments.results import save_results
from swarmtrack.experiments.runner import Config, run_many, summarize

n_runs = int(sys.argv[1]) if len(sys.argv) > 1 else 200
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
for cfg in (Config(), Config(init="single")):
    runs = run_many(cfg, n_runs, seed, n_jobs=-1)
    save_results(f"docs/results/baseline_{cfg.init}", runs, cfg, seed)
    print(f"init={cfg.init}, {n_runs} runs, seed {seed}")
    for key, (mean, ci) in summarize(runs).items():
        print(f"  {key:20s} {mean:8.3f} ± {ci:.3f}")
print("RMSE counts only truth-track pairs matched within 100 m.")
