"""T16: train the assignment GNN by imitating Hungarian, then measure it.

Data: gain matrices of the centralized swarm scenario (experiments/scenarios.py::swarm,
Hungarian policy in the loop). Training sizes: 2 or 4 drones (one beam each) x 3, 6
or 12 targets, runs from tuning seed 1000. Test: fresh seed, same sizes plus unseen
smaller (1 drone) and larger (8 and 16 drones, 24 targets) ones.
Optimality gap = 1 - value / optimal value over instances with a positive optimum.

Usage: uv run python examples/train_assignment_gnn.py [train_runs] [test_runs] [test_seed]
  defaults: 10, 5, 20. Writes models/assignment_gnn.pt and
  docs/results/gnn_assignment.{csv,json}.
"""

import json
import sys
import time

import numpy as np
import torch

from swarmtrack.decision import learned
from swarmtrack.decision.assignment import auction, greedy, hungarian
from swarmtrack.experiments.results import git_revision
from swarmtrack.experiments.runner import Config, mean_ci
from swarmtrack.experiments.scenarios import swarm
from swarmtrack.experiments.sweep import save_table

train_runs, test_runs, test_seed = (
    [int(a) for a in sys.argv[1:]] + [10, 5, 20][len(sys.argv) - 1 :]
)[:3]
TRAIN_SEED, TORCH_SEED, EPOCHS = 1000, 0, 30
base = Config(birth_spread=1000.0)
TRAIN = [(d, t) for d in (2, 4) for t in (3, 6, 12)]
TEST = {"train sizes": TRAIN, "smaller": [(1, 2), (1, 6)], "larger": [(8, 24), (16, 24)]}


def cfgs(sizes):
    return [swarm(base, d, t, "central") for d, t in sizes]


t0 = time.time()
train_set = learned.make_dataset(cfgs(TRAIN), train_runs, TRAIN_SEED)
print(f"{len(train_set)} training instances ({time.time() - t0:.0f} s)", flush=True)
torch.set_num_threads(8)
model = learned.build_model(seed=TORCH_SEED)
t0 = time.time()
losses = learned.train(model, train_set, epochs=EPOCHS, seed=TORCH_SEED, log=print)
train_s = time.time() - t0
model.eval()
learned.save(model, "models/assignment_gnn.pt")
torch.set_num_threads(1)  # runtimes below are single-threaded


def value(G, pairs):
    return sum(G[i, j] for i, j in pairs if G[i, j] > 0)


METHODS = {
    "hungarian": lambda G, D: hungarian(G),
    "auction": lambda G, D: auction(G, 1e-3),
    "greedy": lambda G, D: greedy(G),
    "gnn+hungarian": lambda G, D: learned.decode(learned.scores(model, G, D), G),
    "gnn+greedy": lambda G, D: learned.decode(learned.scores(model, G, D), G, "greedy"),
}
rows = []
for group, sizes in TEST.items():
    for (d, t), cfg in zip(sizes, cfgs(sizes), strict=True):
        inst = [x for x in learned.make_dataset([cfg], test_runs, test_seed) if x[0].size]
        opt = np.array([value(G, hungarian(G)) for G, _ in inst])
        keep = opt > 0
        for name, solve in METHODS.items():
            vals, times = [], []
            for G, D in inst:
                t1 = time.perf_counter()
                pairs = solve(G, D)
                times.append(time.perf_counter() - t1)
                vals.append(value(G, pairs))
            gap = 1 - np.array(vals)[keep] / opt[keep]
            m, ci, n = mean_ci(gap)
            rows.append(
                {
                    "group": group,
                    "drones": d,
                    "targets": t,
                    "method": name,
                    "gap": m,
                    "gap_ci": ci,
                    "exact": float(np.mean(gap < 1e-9)),
                    "n_instances": n,
                    "median_us": 1e6 * float(np.median(times)),
                }
            )
            r = rows[-1]
            print(
                f"{group:11s} {d:2d}x{t:2d} {name:14s} gap {m:.4f} ± {ci:.4f}  "
                f"exact {r['exact']:.3f}  {r['median_us']:.0f} us  (n={n})",
                flush=True,
            )

save_table(rows, "docs/results/gnn_assignment.csv")
meta = {
    "command": "uv run python " + " ".join(sys.argv),
    "git": git_revision(),
    "train_seed": TRAIN_SEED,
    "torch_seed": TORCH_SEED,
    "test_seed": test_seed,
    "train_runs": train_runs,
    "test_runs": test_runs,
    "train_sizes": TRAIN,
    "test_sizes": TEST,
    "epochs": EPOCHS,
    "n_train_instances": len(train_set),
    "train_seconds": train_s,
    "losses": losses,
    "torch": torch.__version__,
    "n_parameters": sum(p.numel() for p in model.parameters()),
    "rows": rows,
}
with open("docs/results/gnn_assignment.json", "w") as f:
    json.dump(meta, f, indent=2)
