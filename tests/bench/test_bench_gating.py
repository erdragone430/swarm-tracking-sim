"""Benchmarks (run with: uv run pytest -m bench). Full table: examples/bench_scaling.py."""

import time
from dataclasses import replace

import pytest

from swarmtrack.experiments.runner import Config, run_once


@pytest.mark.bench
def test_fast_path_is_faster_at_100_targets():
    cfg = Config(n_targets=100, n_steps=40, clutter_rate=30.0, birth_spread=2000.0)
    times = {}
    for name, c in (("reference", cfg), ("fast", replace(cfg, fast=True))):
        t0 = time.perf_counter()
        run_once(c, 0)
        times[name] = time.perf_counter() - t0
    print(times)
    assert times["fast"] < times["reference"]


@pytest.mark.bench
def test_batched_kernels_beat_the_loop_at_300_tracks():
    import numpy as np

    from swarmtrack.association import kernels

    rng = np.random.default_rng(0)
    Z, z_pred = rng.normal(0, 1, (330, 3)), rng.normal(0, 1, (300, 3))
    S = np.stack([np.eye(3)] * 300)
    times = {}
    for name in ["python", "numpy"] + (["cpp"] if kernels.HAVE_CPP else []):
        fn = kernels.BACKENDS[name]
        fn(Z, z_pred, S, (1,))
        t0 = time.perf_counter()
        fn(Z, z_pred, S, (1,))
        times[name] = time.perf_counter() - t0
    print(times)
    assert times["numpy"] < times["python"]
    if "cpp" in times:
        assert times["cpp"] < times["numpy"]
