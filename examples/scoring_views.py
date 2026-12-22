"""How a decentralized run is scored (review item 4).

The primary score stays the node average (each node's own picture, averaged over
nodes). This study adds: the best node (lowest OSPA in the run), and node-steps split
into connected (at least one neighbour that step) and isolated (none). Isolated
node-steps are instrumented: confirmed tracks held, and the fraction holding any.
Scenario: experiments/scenarios.py::swarm with 6 targets, 2/4/8 drones, perfect /
medium / poor links, plus the centralized tracker on the same seeds (paired).

Usage: uv run python examples/scoring_views.py [n_runs] [seed] [n_jobs]
  defaults: 100, 32, 9. Writes docs/results/scoring_views{.csv,.json} and per-cell runs
  docs/results/scoring_views_<drones>_<comm>.{csv,json}.
"""

import csv
import json
import sys

import numpy as np

from swarmtrack.experiments.compare import bonferroni_z
from swarmtrack.experiments.results import git_revision, save_results
from swarmtrack.experiments.runner import Config, mean_ci, run_many
from swarmtrack.experiments.scenarios import COMM, swarm

args = [int(a) for a in sys.argv[1:]] + [100, 32, 9][len(sys.argv) - 1 :]
n_runs, seed, n_jobs = args[:3]
out = "docs/results/scoring_views"
base = Config(birth_spread=1000.0, diagnostics=True)
DRONES, N_TARGETS = (2, 4, 8), 6
# paired differences vs. central: node average and best node, per decentralized cell
z = bonferroni_z(len(DRONES) * len(COMM) * 2)

rows = []
for nd in DRONES:
    cells = {}
    for comm in ("central", *COMM):
        cfg = swarm(base, n_drones=nd, n_targets=N_TARGETS, comm=comm)
        cells[comm] = run_many(cfg, n_runs, seed, n_jobs)
        save_results(f"{out}_{nd}_{comm}", cells[comm], cfg, seed)
    central = np.array([r["ospa"] for r in cells["central"]])
    for comm in COMM:
        runs = cells[comm]
        row = {"n_drones": nd, "comm": comm, "central_ospa": central.mean()}
        for key in (
            "ospa",
            "ospa_best",
            "ospa_connected",
            "ospa_isolated",
            "isolated_frac",
            "tracks_connected",
            "tracks_isolated",
            "isolated_with_tracks",
            "isolated_frac_drones",
            "tracks_isolated_drones",
            "isolated_with_tracks_drones",
            "never_connected",
            "tracks_never_connected",
        ):
            m, c, n = mean_ci([r[key] for r in runs])
            row |= {key: m, f"{key}_ci": c, f"{key}_n": n}
        for key in ("ospa", "ospa_best"):
            m, c, _ = mean_ci(np.array([r[key] for r in runs]) - central)
            row |= {f"{key}_minus_central": m, f"{key}_minus_central_ci": c}
            row[f"{key}_minus_central_ci_bonf"] = c * z / 1.96
        rows.append(row)
        print(
            f"{nd} drones {comm:8s} central {row['central_ospa']:6.2f}  "
            f"avg {row['ospa']:6.2f} ({row['ospa_minus_central']:+.2f} ± "
            f"{row['ospa_minus_central_ci']:.2f})  best {row['ospa_best']:6.2f} "
            f"({row['ospa_best_minus_central']:+.2f} ± {row['ospa_best_minus_central_ci']:.2f})  "
            f"conn {row['ospa_connected']:6.2f}  iso {row['ospa_isolated']:6.2f} "
            f"[{row['isolated_frac']:.3f} of node-steps; tracks {row['tracks_isolated']:.3f}, "
            f"any {row['isolated_with_tracks']:.4f}; drones: {row['isolated_frac_drones']:.3f} "
            f"isolated, tracks {row['tracks_isolated_drones']:.3f}, "
            f"any {row['isolated_with_tracks_drones']:.4f}; never connected "
            f"{row['never_connected']:.2f}/run holding {row['tracks_never_connected']:.3f}]",
            flush=True,
        )
with open(f"{out}.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
with open(f"{out}.json", "w") as f:
    meta = {"command": "uv run python " + " ".join(sys.argv), "git": git_revision()}
    meta |= {"seed": seed, "n_runs": n_runs, "n_comparisons": len(DRONES) * len(COMM) * 2}
    json.dump(meta | {"rows": rows}, f, indent=1)
