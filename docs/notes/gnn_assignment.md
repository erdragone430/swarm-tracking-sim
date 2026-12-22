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
| 8 × 24 (unseen) | **+0.61 ± 0.21 m\*** | +2.79 ± 0.65 m²\* | +0.34 ± 0.16 m\* |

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
   informative at every size.
4. **Small static gaps become closed-loop costs.** The 1.6% gap at 8 × 24 shows up as
   +0.61 m OSPA, about twice greedy's cost, so better-than-greedy in gap is not
   better-than-greedy in the loop.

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
- One architecture and one set of hyperparameters, chosen before training; no search.
- CPU only; the timing compares a PyTorch forward pass in Python with compiled scipy.
