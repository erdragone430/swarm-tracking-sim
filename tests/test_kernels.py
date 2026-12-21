import importlib
import sys

import numpy as np
import pytest

from swarmtrack.association import kernels

needs_cpp = pytest.mark.skipif(not kernels.HAVE_CPP, reason="C++ extension not built")


def _problem(seed, T=40, M=70, n=3, angle_idx=(1,)):
    """Random tracks and measurements, with azimuths straddling the +-pi seam."""
    rng = np.random.default_rng(seed)
    z_pred = rng.normal(0, 1, (T, n)) * [1000.0, 1.0, 0.3][:n]
    Z = rng.normal(0, 1, (M, n)) * [1000.0, 1.0, 0.3][:n]
    for i in angle_idx:
        z_pred[: T // 2, i] = np.pi - rng.uniform(0, 0.01, T // 2)
        Z[: M // 2, i] = -np.pi + rng.uniform(0, 0.01, M // 2)
    A = rng.normal(0, 1, (T, n, n))
    S = A @ A.transpose(0, 2, 1) + np.eye(n) * [400.0, 1e-4, 1e-4][:n]
    return Z, z_pred, S, angle_idx


def _check(fn, seed, **kw):
    Z, z_pred, S, idx = _problem(seed, **kw)
    d_ref, ld_ref = kernels.gate_all_python(Z, z_pred, S, idx)
    d, ld = fn(Z, z_pred, S, idx)
    np.testing.assert_allclose(d, d_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(ld, ld_ref, rtol=1e-12, atol=1e-12)
    return d_ref


@pytest.mark.parametrize("seed", range(5))
def test_numpy_parity_gate(seed):
    d = _check(kernels.gate_all_numpy, seed)
    assert (d < 11.34).any()  # some pairs in the gate, so the check is not vacuous


@needs_cpp
@pytest.mark.parametrize("seed", range(5))
def test_cpp_parity_gate(seed):
    _check(kernels.gate_all_cpp, seed)


@needs_cpp
@pytest.mark.parametrize("n, idx", [(2, (0,)), (3, ()), (3, (1, 2))])
def test_cpp_parity_cost(n, idx):
    """d2 + ln|2 pi S| (the NLL cost) for camera-like, no-angle and two-angle cases."""
    Z, z_pred, S, _ = _problem(7, n=n, angle_idx=idx)
    d_ref, ld_ref = kernels.gate_all_python(Z, z_pred, S, idx)
    d, ld = kernels.gate_all_cpp(Z, z_pred, S, idx)
    np.testing.assert_allclose(d + ld[:, None], d_ref + ld_ref[:, None], rtol=1e-12)


@needs_cpp
def test_cpp_empty_inputs():
    d, ld = kernels.gate_all_cpp(
        np.empty((0, 3)), np.zeros((2, 3)), np.stack([np.eye(3)] * 2), (1,)
    )
    assert d.shape == (2, 0) and ld.shape == (2,)


def test_fallback_when_ext_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "swarmtrack_cpp", None)  # import now fails
    reloaded = importlib.reload(kernels)
    try:
        assert reloaded.HAVE_CPP is False
        assert reloaded.resolve("auto") is reloaded.gate_all_numpy
        with pytest.raises(ImportError):
            reloaded.gate_all_cpp(*_problem(0)[:3], (1,))
    finally:
        monkeypatch.undo()
        importlib.reload(kernels)


def test_unknown_backend():
    with pytest.raises(ValueError):
        kernels.resolve("fortran")


@pytest.mark.parametrize("backend", ["numpy", pytest.param("cpp", marks=needs_cpp)])
@pytest.mark.parametrize("fast", [False, True])
def test_run_once_with_kernel_gives_same_metrics(backend, fast):
    from dataclasses import replace

    from swarmtrack.experiments.runner import Config, simulate

    cfg = Config(n_steps=40, clutter_rate=30.0, n_targets=6, fast=fast)
    for seed in range(3):
        m_ref, h_ref = simulate(cfg, seed, record=True)
        m, h = simulate(replace(cfg, gate_kernel=backend), seed, record=True)
        for a, b in zip(h_ref, h, strict=True):
            assert [x[:2] for x in a["tracks"]] == [x[:2] for x in b["tracks"]]
            assert a["match"] == b["match"]
        for k in m_ref:
            assert m[k] == pytest.approx(m_ref[k], rel=1e-9, nan_ok=True)
