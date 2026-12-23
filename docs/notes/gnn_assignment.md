# Learned beam assignment (T16)

**Question.** Can a small graph neural network learn to assign beams to tracks as well as
the Hungarian algorithm, generalize to swarm sizes it has not seen, and is there a
setting where learning has a real advantage?

PyTorch is optional: `uv sync --group ml` (CPU wheels). Code: `decision/learned.py`;
policy `"learned"` with `Config.learned_model`. (Note: "GNN" elsewhere in this repo,
in `association/gnn.py`, means *global nearest neighbour*; here it means *graph neural network*.)

## The problem it learns
Every scan step, each drone beam (a "slot") is pointed at one track. The value of
slot i looking at track j is the expected information gain G[i, j] (see
[sensor_management.md](sensor_management.md)). The best joint choice, with at most one
slot per track, is a linear assignment problem, which the Hungarian algorithm solves
exactly in O(n³).

## Model
A bipartite graph with slots on one side and tracks on the other; every (slot, track)
pair is an edge. Edge features: gain, gain divided by its row maximum and by its
column maximum, a visibility flag, distance (in units of 10 km) and the gain's rank in
its row (ties share a rank).

Each layer updates every edge embedding from itself and the mean and max over its row
(the other tracks of the same slot) and its column (the other slots looking at the same
track). This makes the model **permutation-equivariant** (reordering slots or tracks
reorders the output in the same way; tested) and lets it run on any size.
3 layers, 32 hidden units, 22 050 parameters.

Output: each slot scores every track plus an "idle" option. **Decoding** turns scores
into a valid assignment (each track at most one slot), by Hungarian on the scores (with
a private idle column per slot) or greedily. A network output is therefore always a
legal action; the question is only how good.

**Training:** supervised imitation. Per slot, cross-entropy over (tracks + idle)
against the Hungarian label. Data: 5109 gain matrices recorded from closed-loop runs of
the centralized swarm scenario (see [swarm_scaling.md](swarm_scaling.md)) with the
Hungarian policy, 2 or 4 drones × 3, 6 or 12 targets, 10 runs per size on tuning seed
1000. Adam, lr 3e-3 with cosine decay, 30 epochs, torch seed 0 (13 min on 8 threads).

Command: `uv run python examples/train_assignment_gnn.py 10 5 20` →
`models/assignment_gnn.pt`, `docs/results/gnn_assignment.{csv,json}`.

## Results: optimality gap
Gap = 1 − (total gain of the method) / (optimal total gain), over the decision steps
of 5 fresh runs per size (seed 20; 349–455 instances per size). Mean ± 95% CI, the
fraction solved exactly, and the median time per decision (single thread):

| sizes (drones × targets) | greedy | GNN + Hungarian decode | GNN exact | GNN time | Hungarian time |
|---|---|---|---|---|---|
| 2 × 6 (trained) | 1.34 ± 0.34% | 0.38 ± 0.35% | 96% | 947 µs | 6 µs |
| 2 × 12 (trained) | 0.85 ± 0.26% | 0.22 ± 0.14% | 94% | 960 µs | 6 µs |
| 4 × 3 (trained) | 1.27 ± 0.33% | **2.36 ± 0.80%** | 84% | 935 µs | 6 µs |
| 4 × 12 (trained) | 1.48 ± 0.25% | 1.06 ± 0.36% | 74% | 977 µs | 7 µs |
| 1 × 2 (unseen, smaller) | 0 | **7.44 ± 1.44%** | 71% | 885 µs | 5 µs |
| 1 × 6 (unseen, smaller) | 0 | **3.74 ± 0.82%** | 72% | 901 µs | 5 µs |
| 8 × 24 (unseen, larger) | 2.49 ± 0.24% | 1.57 ± 0.28% | 25% | 1107 µs | 12 µs |
| 16 × 24 (unseen, larger) | 2.99 ± 0.25% | 3.12 ± 0.43% | 6% | 1324 µs | 21 µs |

(All sizes, and auction and GNN + greedy decode, are in the CSV. The ε-auction is
within 1e-3 nats of optimal everywhere, as its theory guarantees.)

**Closed loop** (`uv run python examples/compare_learned_policy.py 100 21`; 100 paired
runs, seed 21; Bonferroni over 24 comparisons):

| size | learned − Hungarian OSPA | trace(P) | greedy − Hungarian OSPA |
|---|---|---|---|
| 4 × 6 (trained) | +0.15 ± 0.20 m (ns) | +1.98 ± 0.87 m²\* | +0.13 ± 0.20 m (ns) |
| 8 × 24 (unseen) | **+0.61 ± 0.20 m\*** | +2.79 ± 0.65 m²\* | +0.34 ± 0.16 m\* |

## What this shows
1. **The network does not beat the Hungarian algorithm, and could not.** Hungarian is
   exact, and here it is also 60–180× faster (scipy's C implementation on matrices of at
   most 16 × 24). A learned solver for a polynomial problem only pays off where the exact
   solver is too slow or cannot run, e.g. far larger problems or partial information.
2. **It learns most of the structure.** At 5 of the 6 training sizes it is closer to
   optimal than greedy (not at 4 × 3), and in the closed loop at a training size it is indistinguishable from
   Hungarian.
3. **Generalization is uneven.** Larger unseen sizes degrade gracefully (8 × 24 still beats
   greedy in gap; 16 × 24 matches it). **A single drone is the failure case**: 3.7–7.4%
   gap on a problem greedy solves exactly. Diagnosis (tuning seeds): the network picks the
   wrong track, not "idle". With one row, "gain ÷ column maximum" equals 1 for every
   visible track, a value never seen in training (always ≥ 2 drones), and the network
   leans on that feature. Training sizes must cover the edge cases, or features must stay
   informative at every size. A second model with the feature replaced is below; it does
   not reliably fix the single drone.
4. **Small static gaps become closed-loop costs.** The 1.6% gap at 8 × 24 shows up as
   +0.61 m OSPA, about twice greedy's cost, so better-than-greedy in gap is not
   better-than-greedy in the loop.

## Second model (v2): the single-drone feature replaced
Feature set "v2" (`learned.edge_features(..., "v2")`, opt-in; a saved model records its
feature set) replaces "gain ÷ column maximum" by the gain's **margin over the best other
slot** on that track (`learned.column_margin`). With one drone it equals the gain, so it
is no longer constant; with several it says by how much this slot is the best one for
the track. The model is otherwise the original: same architecture, training sizes, data
(tuning seed 1000), 30 epochs, torch seed 0 for the data order. It is saved as
`models/assignment_gnn_v2.pt`; the `learned` policy still defaults to nothing and uses
whichever file `Config.learned_model` names.

How the fix was chosen (tuning seeds only: training data from seed 1000, validation on
seed 1001): dropping the column feature made the single drone worse; adding one-drone
sizes to the training data solved it, but by training on the case rather than fixing the
feature; the margin kept the training sizes as they were and improved the single drone
there, so it became v2.

**Test** (`uv run python examples/train_assignment_gnn_v2.py 10 20 51 4` →
`docs/results/gnn_assignment_v2.{csv,json}`): the original model and v2 on the same
instances of 20 fresh runs per size (seed 51, 1255–1812 instances per size). Gap per
instance (mean ± 95% CI); the paired difference uses each run's mean gap as one sample,
Bonferroni over the 10 sizes. No timings (the machine was shared).

| sizes (drones × targets) | greedy | original (v1) | v2 | v2 − v1, points (Bonferroni ±) |
|---|---|---|---|---|
| 2 × 3 (trained) | 1.80 ± 0.27% | 0.11 ± 0.07% | 0.13 ± 0.15% | +0.04 (± 0.24) |
| 2 × 6 (trained) | 1.19 ± 0.16% | 0.23 ± 0.13% | 0.27 ± 0.16% | +0.03 (± 0.26) |
| 2 × 12 (trained) | 1.10 ± 0.15% | 0.30 ± 0.12% | 0.25 ± 0.12% | −0.06 (± 0.17) |
| 4 × 3 (trained) | 1.46 ± 0.21% | 2.13 ± 0.45% | 1.55 ± 0.41% | −0.51 (± 0.85) |
| 4 × 6 (trained) | 1.93 ± 0.18% | 1.48 ± 0.26% | 1.04 ± 0.25% | −0.45 (± 0.53) |
| 4 × 12 (trained) | 1.50 ± 0.13% | 1.20 ± 0.20% | 1.07 ± 0.22% | −0.14 (± 0.44) |
| 1 × 2 (unseen) | 0 | 4.88 ± 0.64% | 3.97 ± 0.85% | −0.77 (± 1.94) |
| 1 × 6 (unseen) | 0 | 4.35 ± 0.47% | **29.09 ± 1.43%** | **+25.24 (± 5.94)\*** |
| 8 × 24 (unseen) | 2.30 ± 0.11% | 1.72 ± 0.19% | 1.77 ± 0.20% | +0.05 (± 0.54) |
| 16 × 24 (unseen) | 3.05 ± 0.13% | 3.32 ± 0.25% | **1.51 ± 0.14%** | **−1.80 (± 0.64)\*** |

(\* = the Bonferroni interval excludes 0.)

The saved v2 model is no better with one drone and two targets and far worse with six,
the opposite of what the tuning run suggested. It is better at 16 × 24, the largest
unseen size, where it also beats greedy.

**Is that the feature or the training run?** The recipe seeded the data order but not the
weight initialization then, so every training gave a different model. Four more v2 models,
initialization and data order seeded 1–4, on the same fresh instances as both saved
models (`uv run python examples/gnn_training_runs.py 4 20 62 4` →
`docs/results/gnn_training_runs.json`; 20 runs per size, seed 62, 1348–1819 instances;
the extra models are not saved):

| model | 1 × 2 | 1 × 6 | 16 × 24 |
|---|---|---|---|
| original (v1, saved) | 6.90 ± 0.70% | 4.00 ± 0.45% | 3.11 ± 0.24% |
| v2, saved | 4.36 ± 0.84% | 27.05 ± 1.40% | 1.54 ± 0.17% |
| v2, seed 1 | 0.15 ± 0.09% | 0.68 ± 0.16% | 1.77 ± 0.12% |
| v2, seed 2 | 0.01 ± 0.01% | 0.85 ± 0.12% | 1.27 ± 0.14% |
| v2, seed 3 | 2.83 ± 0.66% | 11.95 ± 0.88% | 2.64 ± 0.19% |
| v2, seed 4 | 0.26 ± 0.17% | 2.50 ± 0.35% | 1.30 ± 0.14% |

1. **The variation is between training runs.** With the same data and recipe, the 1 × 6
   gap ranges from 0.7% to 27%. On a size never seen in training, the network's
   behaviour is not pinned down by the data, and the saved v2 model happens to be the
   worst of the five.
2. **The feature fix helps on average, but not reliably.** At 1 × 2 all five v2 models
   beat the original; at 1 × 6 three of five do. A model that must handle one drone
   should be trained on one-drone instances (on the tuning seed that removed the error),
   or checked on that size before use.
3. **16 × 24 improves in every run** over the saved original model (1.3–2.6% vs. 3.1%),
   possibly because the margin describes competition between many drones better than the
   ratio to the column maximum. See point 4.
4. **The original model is also a single draw**, and this comparison used only that one.
   Five trainings of the original network (next section) range from 0.4% to 42% at 1 × 2,
   1.9% to 16% at 1 × 6 and 1.7% to 6.3% at 16 × 24 on another test seed. The ranges of the
   two feature sets overlap at every size, so points 2 and 3 are suggestive, not
   established: the feature's effect was never tested over trainings on common test runs.

## Five training seeds of the original network
`uv run python examples/gnn_seed_spread.py 40 35 10` → `docs/results/gnn_seed_spread.json`.
Both recipes of this note (the assignment network and the partial-information network of
variant (b) below), unchanged except that the training seed 1–5 now also fixes the initial
weights. Training data: tuning seed 1000. Test: the same 40 runs per setting for all models,
seed 35; one sample per run (its mean gap); differences to the baseline are paired over
runs, Bonferroni over 75 comparisons (15 settings × 5 trainings). "Saved" is the model in
`models/`, which predates seeded initialization.

| setting | baseline | saved | five trainings: mean ± SD [min, max] | better / worse |
|---|---|---|---|---|
| | *greedy* | | | |
| 1 × 2 | 0.00% | 6.15% | 15.53 ± 15.97% [0.36, 41.94] | 0 / 5 |
| 1 × 6 | 0.00% | 4.01% | 8.39 ± 6.04% [1.86, 15.91] | 0 / 5 |
| 2 × 3 | 1.39% | 0.20% | 0.19 ± 0.07% [0.11, 0.26] | 5 / 0 |
| 2 × 6 | 1.33% | 0.26% | 0.21 ± 0.08% [0.14, 0.33] | 5 / 0 |
| 2 × 12 | 1.06% | 0.28% | 0.24 ± 0.09% [0.18, 0.39] | 5 / 0 |
| 4 × 3 | 1.32% | 1.18% | 1.30 ± 0.21% [0.97, 1.49] | 0 / 0 |
| 4 × 6 | 1.93% | 1.35% | 1.51 ± 0.23% [1.25, 1.89] | 0 / 0 |
| 4 × 12 | 1.75% | 1.05% | 1.10 ± 0.17% [0.96, 1.38] | 4 / 0 |
| 8 × 24 | 2.57% | 1.78% | 1.55 ± 0.21% [1.27, 1.82] | 5 / 0 |
| 16 × 24 | 3.21% | 3.38% | 3.45 ± 1.78% [1.69, 6.26] | 2 / 1 |
| **neighbours only** | *nbhd Hungarian* | | | |
| 8 × 12, 5 km | 14.12% | 15.79% | 14.49 ± 0.85% [13.22, 15.60] | 0 / 0 |
| 8 × 12, 9 km | 5.36% | 14.85% | 13.71 ± 0.25% [13.41, 14.07] | 0 / 5 |
| 16 × 24, 5 km | 15.38% | 13.15% | 12.00 ± 0.58% [11.11, 12.66] | 5 / 0 |
| 16 × 24, 9 km | 5.04% | 10.78% | 10.19 ± 0.41% [9.62, 10.66] | 0 / 5 |
| 12 × 18, 7 km | 10.05% | 12.62% | 11.86 ± 0.65% [10.77, 12.50] | 0 / 4 |

(Better / worse: trainings whose Bonferroni interval against the baseline excludes 0.)

1. **The 16-drone, 5 km win does not depend on the training run.** All five trainings beat
   the neighbourhood Hungarian, by 2.7 to 4.3 points, more than the saved model
   (−2.2 ± 0.9). It is still one setting out of five: with 9 km range every training loses
   (by 4.6 to 8.7 points), and at 8 × 12 and 5 km no training differs significantly.
2. **The single drone is unreliable.** Every training is worse than greedy, which is exact
   there, and the gap at 1 × 2 ranges from 0.4% to 42%: a factor of 100 from the training
   seed alone. The saved model (6.2%) is neither the best nor the worst.
3. **The spread is small where the network was trained** (SD at most 0.23 points on the
   training sizes) and large where it was not (1.8 points at 16 × 24, 6 to 16 with one drone).
   At 8 × 24 it stays small and all five beat greedy; at 16 × 24 two beat greedy, one loses.
4. **At 4 × 3 and 4 × 6 no training is significantly better than greedy** over runs, so
   "closer to optimal than greedy" holds for four of the six training sizes.

## Variant (b): deciding with partial information
Here exact solving is not available: each drone sees only the gain rows of the drones
within communication range (one exchange per step, no iteration) and must pick its own
beam (`decision/local.py`). Drones that pick the same track waste a beam; the value of
the joint choice counts each track once. Gap = 1 − value / global optimum.

Methods:
- **local greedy:** own best track, ignoring everyone else;
- **neighbourhood Hungarian:** the optimal assignment of the neighbourhood, keeping one's own row;
- **local learned:** the same network architecture, trained on neighbourhood sub-problems
  to reproduce the *global* Hungarian choice, decoded on the neighbourhood. It can learn
  statistical regularities about drones it cannot see.

Training: 8 drones × 12 targets and 16 × 24 at 5 and 9 km range (ring spacing 4.6 km for 8
drones), 4 runs each on tuning seed 1000 (17 360 sub-problems), 20 epochs, torch seed 0.
Test: 20 fresh runs per setting (seed 22); each run's mean gap is one sample, so CIs are
over runs, not correlated decisions. Bonferroni over 10 comparisons.

Command: `uv run python examples/local_assignment_study.py 4 20 22` (35 min) →
`models/local_assignment_gnn.pt`, `docs/results/local_assignment.{csv,json}`.

| setting | local greedy | neighbourhood Hungarian | local learned | learned − nbhd Hungarian |
|---|---|---|---|---|
| 8 × 12, 5 km | 38.3 ± 2.0% | 13.8 ± 1.2% | 15.1 ± 1.6% | +1.3 ± 1.3 (ns) |
| 8 × 12, 9 km | 38.3 ± 2.0% | 5.1 ± 0.6% | 15.0 ± 1.9% | **+9.9 ± 1.8\*** |
| 16 × 24, 5 km | 52.2 ± 1.3% | 15.8 ± 0.8% | 13.2 ± 1.4% | **−2.6 ± 1.1\*** |
| 16 × 24, 9 km | 52.2 ± 1.3% | 5.5 ± 0.3% | 10.2 ± 1.3% | **+4.7 ± 1.2\*** |
| 12 × 18, 7 km (unseen) | 46.7 ± 1.6% | 10.1 ± 0.8% | 13.8 ± 1.8% | **+3.7 ± 1.5\*** |

(Differences in percentage points; \* = the Bonferroni interval excludes 0.)

1. **Coordination is what matters.** Uncoordinated drones lose 38–52% of the achievable
   information gain to duplicate looks. One exchange with the neighbours recovers most
   of it.
2. **Learning helps only where the neighbourhood sees too little.** With the smallest
   neighbourhoods relative to the swarm (16 drones, 5 km), the network beats the exact
   neighbourhood solution by 2.6 points: it has learned to leave tracks that unseen
   drones are likely to take. With larger neighbourhoods, the exact local solution is
   already close to the global one, and the network's approximation error dominates. It
   loses by 4.7–9.9 points, and by 3.7 on the unseen size.
3. **The win replicates.** Re-tested with the same model on a fresh seed
   (`uv run python examples/retest_local_assignment.py 40 50 4` →
   `docs/results/local_assignment_retest.json`; 40 runs, seed 50; one comparison):
   neighbourhood Hungarian 15.4 ± 0.5%, local learned 13.2 ± 1.0%, local greedy
   53.1 ± 0.9%; learned − neighbourhood Hungarian **−2.2 ± 1.0 points**. It remains the
   only setting where the network wins, and it holds for all five training seeds above.
4. A natural hybrid, not tried: use the network only when the neighbourhood is small,
   or feed its scores into the neighbourhood Hungarian.

These are static assignment experiments on decisions recorded from the centralized loop;
the decentralized closed loop of [decentralized_fusion.md](decentralized_fusion.md) does
not use them yet (each node there already decides its own beams from its own picture,
which is the local greedy row of this table).

## Why not distil a lookahead planner (variant a)
The plan was to have the network imitate a multi-step planner that is too slow to run
online. I built that planner first (`decision/lookahead.py`, policy `"lookahead"`:
candidates from each slot's best tracks, each rolled out H steps on covariances alone,
minimizing the summed ln det P). On the beams scenario (40 paired runs, tuning seed
1000) it was **not** better than the one-step Hungarian policy: OSPA +0.14 ± 0.28 m (H = 3),
+0.22 ± 0.26 m (H = 5), +0.28 ± 0.32 m (H = 10). With beams plentiful relative to tracks,
the myopic gain is already close to the best this cost model can see, and a teacher
with no advantage is not worth distilling. (An exploratory result, not a reported
study; a stronger teacher could change it.)

## Limitations
- Imitation learning trains on states the Hungarian policy visits; when the network
  drives, it visits slightly different ones (no DAgger-style correction).
- The closed-loop comparison and the saved v2 test each use a single trained model.
- One architecture and one set of hyperparameters, chosen before training; no search.
- **The saved models predate seeded initialization.** `build_model(seed=...)` now fixes
  the initial weights, so the same seed gives the same model on the same machine and
  thread count. The files in `models/` were trained before that, when only the data order
  was seeded: retraining does not reproduce them, and each is a single draw. They are kept
  because the published results were measured with them. Results on sizes outside training
  vary between training runs (see the v2 section).
- No closed-loop test of v2 (only static gaps).
- CPU only; the timing compares a PyTorch forward pass in Python with compiled scipy.
