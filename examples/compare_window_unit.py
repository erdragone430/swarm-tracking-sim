"""share_window / max_stale in steps (current) vs. in each node's own scan periods.

Review item 2. In configs/drones.toml the surveillance radar scans every 5 steps, so with
a 3-step share window it shares its tracks in only 3 steps out of 5. "scans" turns the
window into 3 of the node's own scans (15 steps for the radar, 3 for the drones) and
max_stale into 10 scans. Paired runs, b - a = scans - steps, at dropout 0 and 0.5.

Usage: uv run python examples/compare_window_unit.py [n_runs] [seed] [n_jobs]
  defaults: 200, 31, 9. Writes docs/results/window_unit_*.{csv,json}.
"""

import sys
from dataclasses import replace

from swarmtrack.experiments.compare import paired_study
from swarmtrack.experiments.config_io import load_config
from swarmtrack.experiments.runner import DecentralizedConfig

args = [int(a) for a in sys.argv[1:]] + [200, 31, 9][len(sys.argv) - 1 :]
n_runs, seed, n_jobs = args[:3]

base = replace(load_config("configs/drones.toml"), diagnostics=True)
cases = {
    f"drones_d{str(p).replace('.', '')}": tuple(
        replace(base, decentralized=DecentralizedConfig(dropout=p, window_unit=u))
        for u in ("steps", "scans")
    )
    for p in (0.0, 0.5)
}
paired_study(cases, n_runs, seed, "docs/results/window_unit", ("steps", "scans"), n_jobs)
