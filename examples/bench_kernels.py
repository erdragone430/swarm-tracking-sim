"""T09: batched gating kernel, pure Python / NumPy / Numba / C++, 10 to 1000 tracks.

Kernel timing: T tracks against M = T + 30 measurements (radar-like, 3-D, azimuth
wrapped), best of `repeat` calls after one warm-up (which also JIT-compiles Numba).
Every backend is checked against the Python reference to 1e-12 first.
End-to-end: run_once at 300 targets (seed 0, 40 steps, clutter 30, spread 2 km) with
the T08 fast path, with and without the batched kernel.

Usage: uv sync --group cpp --group bench; uv run python examples/bench_kernels.py
Writes docs/results/kernel_bench.{csv,json} and docs/results/kernel_bench_e2e.csv.
"""

import csv
import json
import sys
import time
from dataclasses import replace

import numba
import numpy as np

from swarmtrack.association import kernels
from swarmtrack.experiments.results import git_revision
from swarmtrack.experiments.runner import Config, run_once

assert kernels.HAVE_CPP, "build the extension first: uv sync --group cpp"


@numba.njit(cache=True)
def _gate_all_numba(Z, z_pred, S, angle):
    # Same algorithm as cpp/src/gate.cpp (Numba is used for this benchmark only)
    T, M, n = z_pred.shape[0], Z.shape[0], Z.shape[1]
    d2 = np.empty((T, M))
    log_det = np.empty(T)
    y = np.empty(n)
    for t in range(T):
        L = np.linalg.cholesky(S[t])
        ld = n * np.log(2 * np.pi)
        for i in range(n):
            ld += 2.0 * np.log(L[i, i])
        log_det[t] = ld
        for m in range(M):
            acc = 0.0
            for i in range(n):
                r = Z[m, i] - z_pred[t, i]
                if angle[i]:
                    r = (r + np.pi) % (2 * np.pi) - np.pi
                for k in range(i):
                    r -= L[i, k] * y[k]
                y[i] = r / L[i, i]
                acc += y[i] * y[i]
            d2[t, m] = acc
    return d2, log_det


def gate_all_numba(Z, z_pred, S, angle_idx):
    angle = np.zeros(z_pred.shape[1], dtype=np.bool_)
    angle[list(angle_idx)] = True
    return _gate_all_numba(Z, z_pred, S, angle)


def problem(T, seed=0):
    rng = np.random.default_rng(seed)
    scale = np.array([3000.0, np.pi, 0.3])
    z_pred = rng.uniform(-1, 1, (T, 3)) * scale
    Z = rng.uniform(-1, 1, (T + 30, 3)) * scale
    A = rng.normal(0, 1, (T, 3, 3)) * [[30.0], [0.003], [0.003]]
    S = A @ A.transpose(0, 2, 1) + np.diag([400.0, 1e-6, 1e-6])
    return Z, z_pred, S, (1,)


def best_time(fn, args, repeat):
    fn(*args)  # warm-up (Numba JIT)
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn(*args)
        times.append(time.perf_counter() - t0)
    return min(times)


backends = {
    "python": kernels.gate_all_python,
    "numpy": kernels.gate_all_numpy,
    "numba": gate_all_numba,
    "cpp": kernels.gate_all_cpp,
}
rows = []
for T in (10, 30, 100, 300, 1000):
    args = problem(T)
    d_ref, ld_ref = kernels.gate_all_python(*args)
    row = {"n_tracks": T, "n_meas": T + 30}
    for name, fn in backends.items():
        d, ld = fn(*args)
        np.testing.assert_allclose(d, d_ref, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(ld, ld_ref, rtol=1e-12, atol=1e-12)
        repeat = 3 if name == "python" else 20
        row[f"{name}_ms"] = 1e3 * best_time(fn, args, repeat)
    for name in ("numpy", "numba", "cpp"):
        row[f"{name}_speedup_vs_python"] = row["python_ms"] / row[f"{name}_ms"]
    row["cpp_speedup_vs_numpy"] = row["numpy_ms"] / row["cpp_ms"]
    rows.append(row)
    print({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}, flush=True)

rev = git_revision()
with open("docs/results/kernel_bench.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=[*rows[0], "git"])
    w.writeheader()
    w.writerows({**r, "git": rev} for r in rows)

cfg = Config(n_targets=300, n_steps=40, clutter_rate=30.0, birth_spread=2000.0, fast=True)
e2e, ref = [], None
for label, c in (
    ("fast (T08)", cfg),
    ("fast + numpy kernel", replace(cfg, gate_kernel="numpy")),
    ("fast + cpp kernel", replace(cfg, gate_kernel="cpp")),
):
    t0 = time.perf_counter()
    m = run_once(c, 0)
    ms = 1e3 * (time.perf_counter() - t0) / (cfg.n_steps + 1)
    ref = ref or m
    same = all(abs(m[k] - ref[k]) <= 1e-9 * max(1, abs(ref[k])) for k in ref)
    e2e.append({"config": label, "ms_per_step": ms, "identical_metrics": same, "git": rev})
    print(e2e[-1], flush=True)
with open("docs/results/kernel_bench_e2e.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(e2e[0]))
    w.writeheader()
    w.writerows(e2e)
meta = {
    "command": "uv run python " + " ".join(sys.argv),
    "git": rev,
    "seed": 0,
    "kernel": rows,
    "end_to_end": e2e,
}
with open("docs/results/kernel_bench.json", "w") as f:
    json.dump(meta, f, indent=2)
