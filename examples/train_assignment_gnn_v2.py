"""T16 follow-up: a second assignment GNN with the single-drone feature fixed.

The original model (models/assignment_gnn.pt, feature set "v1") uses "gain / column
maximum", which is constantly 1 with one drone and caused the single-drone failure.
Model v2 replaces it by the gain's margin over the best other slot
(decision/learned.py::column_margin); everything else is the original recipe: same
training sizes, runs and tuning seed 1000, 30 epochs, torch seed 0.

Test: both models on the same fresh instances (common random numbers), all sizes of
examples/train_assignment_gnn.py. Gap per instance as in the original table; the
paired difference v2 - v1 uses each run's mean gap as one sample (Bonferroni over the
sizes). No timings (the machine was shared).

Usage: uv run python examples/train_assignment_gnn_v2.py train_runs test_runs test_seed n_jobs
Writes models/assignment_gnn_v2.pt and docs/results/gnn_assignment_v2.{csv,json}.
"""

import json
import sys

import numpy as np
import torch
from joblib import Parallel, delayed

from swarmtrack.decision import learned
from swarmtrack.decision.assignment import greedy, hungarian
from swarmtrack.experiments.compare import bonferroni_z
from swarmtrack.experiments.results import git_revision
from swarmtrack.experiments.runner import Config, mean_ci
from swarmtrack.experiments.scenarios import swarm
from swarmtrack.experiments.sweep import save_table

train_runs, test_runs, test_seed, n_jobs = [int(a) for a in sys.argv[1:5]]
TRAIN_SEED, TORCH_SEED, EPOCHS = 1000, 0, 30
ORIGINAL, V2 = "models/assignment_gnn.pt", "models/assignment_gnn_v2.pt"
base = Config(birth_spread=1000.0)
TRAIN = [(d, t) for d in (2, 4) for t in (3, 6, 12)]
TEST = {"train sizes": TRAIN, "smaller": [(1, 2), (1, 6)], "larger": [(8, 24), (16, 24)]}


def cfg(size):
    return swarm(base, *size, "central")


train_set = learned.make_dataset([cfg(s) for s in TRAIN], train_runs, TRAIN_SEED, n_jobs)
print(f"{len(train_set)} training instances", flush=True)
torch.set_num_threads(n_jobs)
model = learned.build_model(features="v2", seed=TORCH_SEED)
losses = learned.train(model, train_set, epochs=EPOCHS, seed=TORCH_SEED, log=print)
model.eval()
learned.save(model, V2)
models = {"gnn v1": learned.load(ORIGINAL), "gnn v2": learned.load(V2)}
assert models["gnn v1"].features == "v1" and models["gnn v2"].features == "v2"


def value(G, pairs):
    return sum(G[i, j] for i, j in pairs if G[i, j] > 0)


def gnn(m):
    return lambda G, D: learned.decode(learned.scores(m, G, D), G)


METHODS = {"greedy": lambda G, D: greedy(G), **{name: gnn(m) for name, m in models.items()}}
seeds = np.random.SeedSequence(test_seed).spawn(test_runs)
n_sizes = sum(len(s) for s in TEST.values())
z = bonferroni_z(n_sizes)
rows = []
for group, sizes in TEST.items():
    for d, t in sizes:
        runs = Parallel(n_jobs=n_jobs)(
            delayed(learned.record_instances)(cfg((d, t)), ss) for ss in seeds
        )
        gaps = {name: [] for name in METHODS}  # per run: gaps of its instances
        for inst in runs:
            inst = [(G, D) for G, D in inst if G.size and value(G, hungarian(G)) > 0]
            opt = np.array([value(G, hungarian(G)) for G, _ in inst])
            for name, solve in METHODS.items():
                gaps[name].append(1 - np.array([value(G, solve(G, D)) for G, D in inst]) / opt)
        for name, per_run in gaps.items():
            g = np.concatenate(per_run)
            m, ci, n = mean_ci(g)
            rows.append(
                {
                    "group": group,
                    "drones": d,
                    "targets": t,
                    "method": name,
                    "gap": m,
                    "gap_ci": ci,
                    "exact": float(np.mean(g < 1e-9)),
                    "n_instances": n,
                    "ci_bonf": "",
                    "n_runs": len(per_run),
                }
            )
            print(f"{group:11s} {d:2d}x{t:2d} {name:7s} gap {m:.4f} ± {ci:.4f} (n={n})")
        diff = [
            np.mean(b) - np.mean(a) for a, b in zip(gaps["gnn v1"], gaps["gnn v2"], strict=True)
        ]
        m, ci, n = mean_ci(diff)
        rows.append(
            {
                "group": group,
                "drones": d,
                "targets": t,
                "method": "gnn v2 - gnn v1 (per-run means)",
                "gap": m,
                "gap_ci": ci,
                "exact": "",
                "n_instances": sum(len(g) for g in gaps["gnn v1"]),
                "ci_bonf": ci * z / 1.96,
                "n_runs": n,
            }
        )
        print(f"{group:11s} {d:2d}x{t:2d} v2 - v1 {m:+.4f} ± {ci:.4f} (Bonf ± {ci * z / 1.96:.4f})")

save_table(rows, "docs/results/gnn_assignment_v2.csv")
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
    "models": {"gnn v1": ORIGINAL, "gnn v2": V2},
    "n_train_instances": len(train_set),
    "losses": losses,
    "torch": torch.__version__,
    "n_comparisons": n_sizes,
    "rows": rows,
}
with open("docs/results/gnn_assignment_v2.json", "w") as f:
    json.dump(meta, f, indent=2)
