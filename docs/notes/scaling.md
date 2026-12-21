# Scaling to many targets

**Code:** `src/swarmtrack/association/fast.py` (`batch_gate`, `KDTreePregate`, `component_assignment`), `TwoPointInitiator(fast=True)`, `match_truth_to_tracks(fast=True)`; switched on together with `Config.fast = True`. Benchmark: `examples/bench_scaling.py`, `tests/bench/`.

## What it is
The tracker's inner loops grow with tracks × measurements: gating computes a Mahalanobis distance for every pair, the two-point initiator computes an implied speed for every candidate × free measurement, and the evaluation matches every truth to every track. The fast path removes the Python loops in all three, and skips most pairs before computing anything.

## Techniques
- **Vectorized gating.** One Cholesky factorization of S per track, then all residuals at once: $d^2_j = y_j^\top S^{-1} y_j$ via `cho_solve` and `einsum`, instead of one `solve` per measurement.
- **KD-tree pre-gate.** Measurements are converted to Cartesian positions once per scan and put in a `cKDTree`. A measurement can only be in a track's gate if its position lies within a ball around the predicted position, with radius $\text{margin}\cdot\sqrt{\gamma\,\lambda_{\max}(J S J^\top)}$, where J is the Jacobian of `to_cartesian` at the predicted measurement. The margin (1.5) covers the nonlinearity of the polar-to-Cartesian map. `test_kdtree_pregate_is_superset` checks that the pre-gate never drops a pair the exact gate accepts. Only sensors with `to_cartesian` (radars) use it.
- **Assignment per component.** Hungarian is cubic. Solving each connected component of the gate graph separately gives the same assignment as the dense problem (`test_component_assignment_equals_dense`), at a fraction of the cost when the components are small.
- **Vectorized speeds and matching.** One broadcast `norm` instead of nested loops.

## Reference vs. fast
The loops stay the **default and the reference**. The fast path is equal up to rounding, *not* bitwise: `norm(axis=-1)` and a per-vector `norm` differ in the last bit. Keeping it opt-in keeps every earlier result bitwise reproducible. Parity tests check identical behaviour: the same track IDs and statuses, the same truth matches at every scan, and states equal to 1e-9 relative, on 4 scenarios × 50 seeds (`slow` marker; 5 seeds in the default suite).

## Measured
One run per size, seed 0, 40 steps, 30 clutter points per scan, birth spread 2 km, single process (`uv run python examples/bench_scaling.py`, git c03e24f, `docs/results/scaling_bench.{csv,json}`). Identical metrics in every cell.

| targets | reference [ms/step] | fast [ms/step] | speed-up |
|---|---|---|---|
| 10 | 27.0 | 10.6 | 2.6× |
| 50 | 103.1 | 25.5 | 4.0× |
| 100 | 282.1 | 48.3 | 5.8× |
| 300 | 1906.7 | 136.9 | **13.9×** |

An earlier run of the same script (git 47d0ad8) gave 14.2× at 300 targets; single-run timings vary by a few percent.

The speed-up grows with size because the reference is quadratic in the pair loops, while the fast path does near-linear work after the KD-tree. A first version without the vectorized matching reached only 5.35× at 300 targets. The profile showed that the *evaluation* (truth-to-track matching), not the tracker, took 18 of 26 s.

What remains (profile at 300 targets): the per-track pre-gate radius (a numerical Jacobian and `eigvalsh` per track), `to_cartesian` per measurement, and the per-track EKF calls. Batching all tracks into one array would be the next step, and C++ (T09) after that.

## JPDA clusters and loopy belief propagation
Exact JPDA enumerates joint events per gate cluster, so the question is whether clusters grow with the number of targets (instrumented runs, fast path, clutter 30, seed 0):

| targets | birth spread | clusters with > 1 track | largest cluster (tracks) | largest event bound | fallbacks |
|---|---|---|---|---|---|
| 100 | 2 km | 0.2% | 2 | 6 | 0 |
| 300 | 2 km | 0.4% | 2 | 9 | 0 |
| 300 | 800 m | 5.6% | 7 | 1792 | 0 |

Clusters stay small even with 300 targets packed into 800 m. The bound stays below the cap of 10 000 and exact enumeration stays affordable. **Loopy belief propagation** (approximate marginals, linear cost per iteration) was planned as an optional comparison "if clusters grow enough to justify it". They don't here, so it was not built. It becomes worthwhile when the largest event bounds approach the cap, e.g. with much noisier sensors or formation flight.

## Failure modes
- **Pre-gate margin.** For a sensor with stronger nonlinearity (very close range, large angle errors), 1.5 may be too small. The superset test only covers the radar geometry here.
- **Ties.** Assignments could differ from the reference only if two costs tie to the last bit; this never happened in the parity runs.
- **The default is still slow.** `Config.fast` must be set explicitly for large studies.
