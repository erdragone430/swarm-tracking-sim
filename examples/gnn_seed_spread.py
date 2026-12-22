"""How much do the T16 results depend on the training seed?

Trains the original network (feature set v1) with five training seeds, which fix the
initial weights and the data order, for both T16 recipes and otherwise unchanged:
  assignment  examples/train_assignment_gnn.py (2 or 4 drones, 30 epochs);
  local       examples/local_assignment_study.py (partial information, 20 epochs).
Training data come from tuning seed 1000. All models are tested on the same runs of one
fresh seed, next to the saved models (which predate seeded initialization). One sample
per run: its mean optimality gap; differences to the baseline are paired over runs.
Baselines: greedy (assignment), neighbourhood Hungarian (local). The spread over trainings
is the mean, SD, minimum and maximum of the five per-model means.

Usage: uv run python examples/gnn_seed_spread.py [test_runs] [test_seed] [n_jobs] [--smoke]
  defaults: 40, 35, 10. Writes docs/results/gnn_seed_spread.json; --smoke is a tiny
  check that writes to results/ (not versioned). The models are kept in results/ too.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from joblib import Parallel, delayed

from swarmtrack.decision import learned, local
from swarmtrack.decision.assignment import greedy, hungarian
from swarmtrack.experiments.compare import bonferroni_z
from swarmtrack.experiments.results import command_line, git_revision
from swarmtrack.experiments.runner import Config, mean_ci
from swarmtrack.experiments.scenarios import swarm

SMOKE = "--smoke" in sys.argv
args = [int(a) for a in sys.argv[1:] if a != "--smoke"]
test_runs, test_seed, n_jobs = (args + [40, 35, 10][len(args) :])[:3]
TRAIN_SEED, SEEDS = 1000, (1, 2, 3, 4, 5)
EPOCHS = {"assignment": 1, "local": 1} if SMOKE else {"assignment": 30, "local": 20}
TRAIN_RUNS = {"assignment": 1, "local": 1} if SMOKE else {"assignment": 10, "local": 4}
SAVED = {"assignment": "models/assignment_gnn.pt", "local": "models/local_assignment_gnn.pt"}
TRAIN_SIZES = [(d, t) for d in (2, 4) for t in (3, 6, 12)]
SIZES = [(1, 2), (1, 6), *TRAIN_SIZES, (8, 24), (16, 24)]
LOCAL_TRAIN = [((8, 12), 5000.0), ((8, 12), 9000.0), ((16, 24), 5000.0), ((16, 24), 9000.0)]
LOCAL = [*LOCAL_TRAIN, ((12, 18), 7000.0)]
revision = git_revision()  # of the code that runs, before the long part


def cfg(size):
    return swarm(Config(birth_spread=1000.0), *size, "central")


def training_data(recipe):
    if recipe == "assignment":
        cfgs = [cfg(s) for s in TRAIN_SIZES]
        return learned.make_dataset(cfgs, TRAIN_RUNS[recipe], TRAIN_SEED, n_jobs)
    data = []
    for size in sorted({s for s, _ in LOCAL_TRAIN}):
        inst = learned.make_dataset(
            [cfg(size)], TRAIN_RUNS[recipe], TRAIN_SEED, n_jobs, positions=True
        )
        for s, r in LOCAL_TRAIN:
            if s == size:
                data += local.local_instances([x for x in inst if x[0].size], r)
    return data


def train_one(recipe, seed, data):
    torch.set_num_threads(1)
    model = learned.build_model(seed=seed)
    losses = learned.train(model, data, epochs=EPOCHS[recipe], seed=seed)
    Path("results/gnn_seed_spread").mkdir(parents=True, exist_ok=True)
    learned.save(model, f"results/gnn_seed_spread/{recipe}_{seed}.pt")
    return losses[-1]


def models(recipe):
    paths = {f"seed {s}": f"results/gnn_seed_spread/{recipe}_{s}.pt" for s in SEEDS}
    return {k: learned.load(p) for k, p in ({"saved": SAVED[recipe]} | paths).items()}


def value(G, pairs):
    return sum(G[i, j] for i, j in pairs if G[i, j] > 0)


def gaps_assignment(size, _, ss):
    nets, gaps = models("assignment"), {}
    for G, D in learned.record_instances(cfg(size), ss):
        opt = value(G, hungarian(G)) if G.size else 0.0
        if opt <= 0:
            continue
        gaps.setdefault("baseline", []).append(1 - value(G, greedy(G)) / opt)
        for k, m in nets.items():
            pairs = learned.decode(learned.scores(m, G, D), G)
            gaps.setdefault(k, []).append(1 - value(G, pairs) / opt)
    return {k: float(np.mean(v)) for k, v in gaps.items()}


def gaps_local(size, comm_range, ss):
    nets, gaps = models("local"), {}
    for G, D, X in learned.record_instances(cfg(size), ss, positions=True):
        opt = local.joint_value(G, learned.label(G)) if G.size else 0.0
        if opt <= 0:
            continue
        N = local.neighbourhoods(X, comm_range)
        base = local.joint_value(G, local.local_hungarian(G, N))
        gaps.setdefault("baseline", []).append(1 - base / opt)
        for k, m in nets.items():
            v = local.joint_value(G, local.local_learned(m, G, D, N))
            gaps.setdefault(k, []).append(1 - v / opt)
    return {k: float(np.mean(v)) for k, v in gaps.items()}


parallel = Parallel(n_jobs=n_jobs)
jobs = []
for recipe in ("local", "assignment"):  # the longer trainings first
    data = training_data(recipe)
    print(f"{recipe}: {len(data)} training instances", flush=True)
    jobs += [delayed(train_one)(recipe, s, data) for s in SEEDS]
losses = parallel(jobs)
print("final losses (local, assignment):", np.round(losses, 4), flush=True)

runs_seeds = np.random.SeedSequence(test_seed).spawn(test_runs)
settings = [("assignment", s, None) for s in SIZES] + [("local", s, r) for s, r in LOCAL]
fn = {"assignment": gaps_assignment, "local": gaps_local}
flat = parallel(delayed(fn[c])(s, r, ss) for c, s, r in settings for ss in runs_seeds)
z = bonferroni_z(len(settings) * len(SEEDS))
rows = []
for i, (recipe, size, r) in enumerate(settings):
    runs = [g for g in flat[i * test_runs : (i + 1) * test_runs] if g]
    tag = f"{size[0]}x{size[1]}" + (f" @ {r / 1000:.0f} km" if r else "")
    row = {"recipe": recipe, "setting": tag, "n_runs": len(runs), "gap": {}, "vs_baseline": {}}
    for k in runs[0]:
        m, c, _ = mean_ci([g[k] for g in runs])
        row["gap"][k] = {"mean": m, "ci95": c}
        if k != "baseline":
            m, c, _ = mean_ci([g[k] - g["baseline"] for g in runs])
            row["vs_baseline"][k] = {"mean": m, "ci95": c, "ci95_bonferroni": c * z / 1.96}
    diffs = [row["vs_baseline"][f"seed {s}"] for s in SEEDS]
    for name, v in (
        ("gap", [row["gap"][f"seed {s}"]["mean"] for s in SEEDS]),
        ("vs_baseline", [d["mean"] for d in diffs]),
    ):
        stats = {"mean": np.mean(v), "sd": np.std(v, ddof=1), "min": min(v), "max": max(v)}
        row[f"{name}_over_trainings"] = {k: float(x) for k, x in stats.items()}
    row["trainings_better"] = sum(d["mean"] < -d["ci95_bonferroni"] for d in diffs)
    row["trainings_worse"] = sum(d["mean"] > d["ci95_bonferroni"] for d in diffs)
    rows.append(row)
    g, d = row["gap_over_trainings"], row["vs_baseline_over_trainings"]
    print(
        f"{recipe:10s} {tag:13s} baseline {100 * row['gap']['baseline']['mean']:6.2f}%  "
        f"saved {100 * row['gap']['saved']['mean']:6.2f}%  trainings {100 * g['mean']:6.2f}% "
        f"[{100 * g['min']:.2f}, {100 * g['max']:.2f}]  vs baseline {100 * d['mean']:+6.2f} "
        f"[{100 * d['min']:+.2f}, {100 * d['max']:+.2f}]  better/worse "
        f"{row['trainings_better']}/{row['trainings_worse']} of {len(SEEDS)}",
        flush=True,
    )
meta = {"command": command_line(), "git": revision, "train_seed": TRAIN_SEED}
meta |= {"training_seeds": SEEDS, "test_seed": test_seed, "test_runs": test_runs}
meta |= {"train_runs": TRAIN_RUNS, "epochs": EPOCHS, "torch": torch.__version__}
meta |= {"final_losses_local_then_assignment": losses, "saved_models": SAVED}
meta |= {"n_comparisons": len(settings) * len(SEEDS), "rows": rows}
out = "results/gnn_seed_spread_smoke.json" if SMOKE else "docs/results/gnn_seed_spread.json"
with open(out, "w") as f:
    json.dump(meta, f, indent=1)
