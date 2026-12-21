# C++ acceleration (batched gating kernel)

**Code:** `cpp/` (the optional package `swarmtrack-cpp`: `src/gate.cpp`, built with nanobind and scikit-build-core), `src/swarmtrack/association/kernels.py` (backends and fallback). Benchmark: `examples/bench_kernels.py`, `tests/bench/`.

## What it is
One function, `gate_all(Z, z_pred, S, angle)`, gates **all tracks against all measurements in one call**. It returns the squared Mahalanobis distances $d^2_{tm} = y_{tm}^\top S_t^{-1} y_{tm}$ (T × M) and $\ln|2\pi S_t|$ per track, which is everything the GNN costs (d², NLL, LR) and the JPDA likelihoods need. Per track it factors $S_t = L L^\top$ (Cholesky) once, then for each measurement it solves $L w = y$ by forward substitution, so that $d^2 = \|w\|^2$. Angle components of the residual are wrapped to [−π, π) exactly as `wrap_angle` does, including the sign convention of numpy's floor-mod.

The scope is wider than the planned per-pair gating kernel: after T08, the per-pair cost was no longer the bottleneck, the per-call overhead was.

## Backends
| name | what | when |
|---|---|---|
| `python` | per-track loop over `gating.gate` | reference for parity tests |
| `numpy` | batched `cholesky` + batched `solve` over (T, n, M) | always available |
| `cpp` | the nanobind extension | if `swarmtrack_cpp` imports |
| `auto` | `cpp` if available, else `numpy` | |

Numba is a benchmark-only comparison (`examples/bench_kernels.py`, dependency group `bench`); the package does not use it.

Install the extension with `uv sync --group cpp` (needs a C++17 compiler and CMake). Without it, `HAVE_CPP` is False and `auto` falls back to NumPy, so the package installs and the tests pass with no compiler. CI runs both configurations. Tracker use is opt-in: `Config.gate_kernel` (default `None`, the per-track path, so all committed results stay bitwise reproducible).

## Parity
Against the Python loop: relative and absolute tolerance 1e-12 for d² and ln|2πS|. Test cases: random problems with azimuths straddling ±π; 2-D camera-like, 3-D with no angle, 3-D with two angles; empty measurement sets. Every benchmark size is checked again before timing. In the tracker, `run_once` with either kernel (alone or with `fast=True`) gives the same track IDs, statuses and matches at every scan, and identical metrics.

## Measured
Kernel alone: T tracks × (T + 30) measurements, 3-D, best of 20 calls (3 for Python), single thread (`uv run python examples/bench_kernels.py`, git 87e3b3b, `docs/results/kernel_bench.{csv,json}`):

| tracks | Python [ms] | NumPy [ms] | Numba [ms] | C++ [ms] | C++ vs NumPy |
|---|---|---|---|---|---|
| 10 | 13.2 | 0.161 | 0.030 | 0.022 | 7.3× |
| 30 | 59.1 | 0.411 | 0.096 | 0.061 | 6.8× |
| 100 | 423 | 2.35 | 0.620 | 0.361 | 6.5× |
| 300 | 3227 | 21.2 | 4.61 | 2.76 | 7.7× |
| 1000 | 33967 | 195 | 48.9 | 32.6 | 6.0× |

End to end, `run_once` at 300 targets (one run, seed 0, 40 steps, clutter 30, spread 2 km; `docs/results/kernel_bench_e2e.csv`), identical metrics in all three:

| configuration | ms per scan |
|---|---|
| fast path (T08) | 137.7 |
| fast + NumPy batched kernel | 79.6 |
| fast + C++ batched kernel | 70.4 |

Two earlier runs of the same script gave 78.9 vs. 76.5 and 78.4 vs. 71.7 ms (NumPy vs. C++), so the C++ advantage end to end is 3–12% depending on the run.

## Reading the result honestly
- On the kernel alone, C++ is 6–7.5× faster than NumPy and ~1.6× faster than Numba. NumPy pays for temporaries (the T × M × n residual array) and for dispatch on tiny 3 × 3 matrices.
- **End to end, C++ gains little over NumPy: 3–12%** across three single runs. Batching is what helps, and both kernels get it: one call instead of T calls cuts the fast path from 137 to 70–80 ms per scan. After that, gating costs ~3 ms (C++) or ~21 ms (NumPy) of a ~75 ms scan. The rest is per-track Python work: predicting the measurement for each track, the EKF update, initiation and bookkeeping.
- The kernel computes all T × M pairs, without the KD-tree pre-gate. At 1000 tracks that is 1 M pairs in 31 ms in C++. With many more measurements, pre-gating inside the kernel would be the next step.
- A faster tracker would therefore need the filters themselves in batched form (all tracks' predict/update as arrays), not a faster gate.

## Failure modes
- A non-positive-definite S raises (`RuntimeError` from C++, `LinAlgError` from NumPy); the per-track path would raise in `cho_factor`/`solve` too.
- The extension is built for the interpreter it was installed with; a stale build after a Python upgrade fails to import and silently falls back to NumPy. `kernels.HAVE_CPP` reports which backend is active.
