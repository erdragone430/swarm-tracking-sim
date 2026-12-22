"""T16 variant (b): beam assignment under partial information.

Each drone knows only the gain rows of the drones within communication range and picks
its own beam. Methods: local greedy (own best track), neighbourhood Hungarian (optimal
for the neighbourhood, keep own row) and a network trained to reproduce the *global*
Hungarian choices from the neighbourhood alone. Value: each track counts once
(decision/local.py::joint_value); gap = 1 - value / global optimum.

Data: centralized swarm scenario, Hungarian policy in the loop, drone positions recorded.
Train: 8 drones x 12 targets and 16 x 24, ranges 5 and 9 km, tuning seed 1000.
Test: fresh seed; the training settings plus an unseen 12 x 18 at 7 km. Each run's
mean gap is one sample; paired differences between methods over runs.

Usage: uv run python examples/local_assignment_study.py [train_runs] [test_runs] [test_seed]
  defaults: 4, 20, 22. Writes models/local_assignment_gnn.pt and
  docs/results/local_assignment.{csv,json}.
"""

import json
import sys
import time

import numpy as np
import torch
from joblib import Parallel, delayed

from swarmtrack.decision import learned
from swarmtrack.decision.local import (
    joint_value,
    local_greedy,
    local_hungarian,
    local_instances,
    local_learned,
    neighbourhoods,
)
from swarmtrack.experiments.compare import bonferroni_z
from swarmtrack.experiments.results import git_revision
from swarmtrack.experiments.runner import Config, mean_ci
from swarmtrack.experiments.scenarios import swarm
from swarmtrack.experiments.sweep import save_table

args = [int(a) for a in sys.argv[1:]]
train_runs, test_runs, test_seed = (args + [4, 20, 22][len(args) :])[:3]
TRAIN_SEED, TORCH_SEED, EPOCHS = 1000, 0, 20
base = Config(birth_spread=1000.0)
TRAIN = [((8, 12), 5000.0), ((8, 12), 9000.0), ((16, 24), 5000.0), ((16, 24), 9000.0)]
TEST = TRAIN + [((12, 18), 7000.0)]
MODEL = "models/local_assignment_gnn.pt"


def cfg(size):
    return swarm(base, *size, "central")


t0 = time.time()
train_set = []
for size in sorted({s for s, _ in TRAIN}):
    inst = learned.make_dataset([cfg(size)], train_runs, TRAIN_SEED, positions=True)
    for s, r in TRAIN:
        if s == size:
            train_set += local_instances([x for x in inst if x[0].size], r)
print(f"{len(train_set)} training sub-problems ({time.time() - t0:.0f} s)", flush=True)
torch.set_num_threads(8)
model = learned.build_model(seed=TORCH_SEED)
t0 = time.time()
losses = learned.train(model, train_set, epochs=EPOCHS, seed=TORCH_SEED, log=print)
train_s = time.time() - t0
model.eval()
learned.save(model, MODEL)


def run_gaps(size, comm_range, ss):
    """Mean gap per method over the decision steps of one run."""
    m = learned.load(MODEL)
    gaps = {"local greedy": [], "neighbourhood hungarian": [], "local learned": []}
    for G, D, X in learned.record_instances(cfg(size), ss, positions=True):
        opt = joint_value(G, learned.label(G))
        if opt <= 0:
            continue
        N = neighbourhoods(X, comm_range)
        gaps["local greedy"].append(1 - joint_value(G, local_greedy(G)) / opt)
        gaps["neighbourhood hungarian"].append(1 - joint_value(G, local_hungarian(G, N)) / opt)
        gaps["local learned"].append(1 - joint_value(G, local_learned(m, G, D, N)) / opt)
    return {k: float(np.mean(v)) for k, v in gaps.items()}


seeds = np.random.SeedSequence(test_seed).spawn(test_runs)
PAIRS = [("neighbourhood hungarian", "local learned"), ("local greedy", "local learned")]
z = bonferroni_z(len(TEST) * len(PAIRS))
rows = []
for size, r in TEST:
    runs = Parallel(n_jobs=-3)(delayed(run_gaps)(size, r, ss) for ss in seeds)
    tag = f"{size[0]}x{size[1]} @ {r / 1000:.0f} km" + ("" if (size, r) in TRAIN else " (unseen)")
    for method in runs[0]:
        mean, ci, n = mean_ci([g[method] for g in runs])
        rows.append(
            {
                "setting": tag,
                "drones": size[0],
                "targets": size[1],
                "range_m": r,
                "kind": "gap",
                "method": method,
                "mean": mean,
                "ci": ci,
                "ci_bonf": "",
                "n_runs": n,
            }
        )
        print(f"{tag:22s} {method:24s} gap {mean:.4f} ± {ci:.4f}", flush=True)
    for a, b in PAIRS:
        mean, ci, n = mean_ci([g[b] - g[a] for g in runs])
        rows.append(
            {
                "setting": tag,
                "drones": size[0],
                "targets": size[1],
                "range_m": r,
                "kind": "paired diff",
                "method": f"{b} - {a}",
                "mean": mean,
                "ci": ci,
                "ci_bonf": ci * z / 1.96,
                "n_runs": n,
            }
        )
        print(
            f"{tag:22s} {b} - {a}: {mean:+.4f} ± {ci:.4f} (Bonferroni ± {ci * z / 1.96:.4f})",
            flush=True,
        )

save_table(rows, "docs/results/local_assignment.csv")
meta = {
    "command": "uv run python " + " ".join(sys.argv),
    "git": git_revision(),
    "train_seed": TRAIN_SEED,
    "torch_seed": TORCH_SEED,
    "test_seed": test_seed,
    "train_runs": train_runs,
    "test_runs": test_runs,
    "train": TRAIN,
    "test": TEST,
    "epochs": EPOCHS,
    "n_train_subproblems": len(train_set),
    "train_seconds": train_s,
    "losses": losses,
    "torch": torch.__version__,
    "n_comparisons": len(TEST) * len(PAIRS),
    "rows": rows,
}
with open("docs/results/local_assignment.json", "w") as f:
    json.dump(meta, f, indent=2)
