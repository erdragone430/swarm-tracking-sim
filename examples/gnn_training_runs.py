"""T16 follow-up: how much does the v2 assignment GNN depend on its training run?

The training recipe seeds the data order but not the weight initialization, so two runs
of examples/train_assignment_gnn_v2.py give different models. This script trains
``n_models`` more v2 models with the same data and recipe, initialization and data
order seeded with 1..n_models, and tests them on the same fresh instances as the two
saved models (models/assignment_gnn.pt = v1, models/assignment_gnn_v2.pt = v2), on the
single-drone sizes and 16 x 24. One torch thread per model; no timings. The extra
models are not saved.

Usage: uv run python examples/gnn_training_runs.py n_models test_runs test_seed n_jobs
Writes docs/results/gnn_training_runs.json.
"""

import json
import sys

import numpy as np
import torch
from joblib import Parallel, delayed

from swarmtrack.decision import learned
from swarmtrack.decision.assignment import hungarian
from swarmtrack.experiments.results import git_revision
from swarmtrack.experiments.runner import Config, mean_ci
from swarmtrack.experiments.scenarios import swarm

n_models, test_runs, test_seed, n_jobs = [int(a) for a in sys.argv[1:5]]
TRAIN_SEED, EPOCHS = 1000, 30
base = Config(birth_spread=1000.0)
TRAIN = [(d, t) for d in (2, 4) for t in (3, 6, 12)]
TEST = [(1, 2), (1, 6), (16, 24)]


def cfg(size):
    return swarm(base, *size, "central")


def train_one(k, data):
    torch.set_num_threads(1)
    torch.manual_seed(k)
    model = learned.build_model(features="v2")
    losses = learned.train(model, data, epochs=EPOCHS, seed=k)
    return model.eval(), losses[-1]


train_set = learned.make_dataset([cfg(s) for s in TRAIN], 10, TRAIN_SEED, n_jobs)
trained = Parallel(n_jobs=n_jobs)(delayed(train_one)(k, train_set) for k in range(1, n_models + 1))
models = {
    "v1 (saved)": learned.load("models/assignment_gnn.pt"),
    "v2 (saved)": learned.load("models/assignment_gnn_v2.pt"),
    **{f"v2 seed {k}": m for k, (m, _) in enumerate(trained, 1)},
}


def value(G, pairs):
    return sum(G[i, j] for i, j in pairs if G[i, j] > 0)


results = {}
for size in TEST:
    inst = learned.make_dataset([cfg(size)], test_runs, test_seed, n_jobs)
    inst = [(G, D) for G, D in inst if G.size and value(G, hungarian(G)) > 0]
    opt = np.array([value(G, hungarian(G)) for G, _ in inst])
    tag = f"{size[0]}x{size[1]}"
    results[tag] = {}
    for name, m in models.items():
        gap = (
            1
            - np.array([value(G, learned.decode(learned.scores(m, G, D), G)) for G, D in inst])
            / opt
        )
        mean, ci, n = mean_ci(gap)
        results[tag][name] = {"gap": mean, "ci95": ci, "n_instances": n}
        print(f"{tag:6s} {name:12s} gap {mean:.4f} ± {ci:.4f} (n={n})", flush=True)
out = {
    "command": "uv run python " + " ".join(sys.argv),
    "git": git_revision(),
    "train_seed": TRAIN_SEED,
    "init_and_order_seeds": list(range(1, n_models + 1)),
    "test_seed": test_seed,
    "test_runs": test_runs,
    "epochs": EPOCHS,
    "final_losses": {f"v2 seed {k}": loss for k, (_, loss) in enumerate(trained, 1)},
    "torch": torch.__version__,
    "results": results,
}
with open("docs/results/gnn_training_runs.json", "w") as f:
    json.dump(out, f, indent=2)
