import numpy as np
import pytest

from swarmtrack.association.fast import KDTreePregate, batch_gate, component_assignment
from swarmtrack.association.gating import gate
from swarmtrack.association.gnn import associate
from swarmtrack.estimation.ekf import ExtendedKalmanFilter
from swarmtrack.sensing.radar_sensor import RadarSensor

GAMMA = 11.34


def _scene(seed, n_tracks=30, n_meas=60, spread=3000.0):
    """Random predicted tracks (EKF) and measurements near them plus clutter."""
    rng = np.random.default_rng(seed)
    sensor = RadarSensor(20.0, 0.005, 0.005, clutter_rate=n_meas / 3)
    centre = np.array([4000.0, 3000.0, 1500.0])
    tracks = []
    for _ in range(n_tracks):
        x = np.concatenate([centre + rng.normal(0, spread, 3), rng.normal(0, 50, 3)])
        x[2] = abs(x[2]) + 200.0
        P = np.diag(rng.uniform(20, 150, 6) ** 2)
        tracks.append(ExtendedKalmanFilter(x, P))
    Z = [sensor.measure(t.x, rng) for t in tracks[: 2 * n_meas // 3]]
    Z += list(sensor.clutter(rng))
    return sensor, tracks, np.array(Z)


@pytest.mark.parametrize("seed", range(5))
def test_batch_gate_equals_loop(seed):
    sensor, tracks, Z = _scene(seed)
    for t in tracks:
        z_pred, S = t.predict_measurement(sensor)
        d_ref, m_ref = gate(Z, z_pred, S, GAMMA, sensor.angle_idx)
        d_fast, m_fast = batch_gate(Z, z_pred, S, GAMMA, sensor.angle_idx)
        np.testing.assert_allclose(d_fast, d_ref, rtol=1e-9)
        assert np.array_equal(m_fast, m_ref)


@pytest.mark.parametrize("seed", range(5))
def test_kdtree_pregate_is_superset(seed):
    sensor, tracks, Z = _scene(seed, spread=800.0)
    pre = KDTreePregate(sensor, Z)
    n_gated = 0
    for t in tracks:
        z_pred, S = t.predict_measurement(sensor)
        _, m_ref = gate(Z, z_pred, S, GAMMA, sensor.angle_idx)
        cand = set(pre.candidates(z_pred, S, GAMMA).tolist())
        assert set(np.flatnonzero(m_ref).tolist()) <= cand
        n_gated += m_ref.sum()
        _, m_fast = batch_gate(Z, z_pred, S, GAMMA, sensor.angle_idx, sorted(cand))
        assert np.array_equal(m_fast, m_ref)
    assert n_gated > 0  # the check is not vacuous


@pytest.mark.parametrize("seed", range(10))
def test_component_assignment_equals_dense(seed):
    rng = np.random.default_rng(seed)
    T, M = 25, 40
    cost = rng.uniform(0, 11, (T, M))
    mask = rng.random((T, M)) < 0.08
    assert component_assignment(cost, mask) == (lambda r: (sorted(r[0]), r[1], r[2]))(
        associate(cost, mask)
    )


CAMERA = dict(
    kind="camera", position=(8000.0, -2000.0, 0.0), boresight=(1.97, 0.23), sigma_ang=0.001
)


def _parity_configs():
    from swarmtrack.experiments.runner import Config, SensorConfig

    return [
        Config(n_steps=40, clutter_rate=30.0),
        Config(n_steps=40, init="single", gnn_cost="nll"),
        Config(n_steps=40, n_targets=20, birth_spread=1500.0, clutter_rate=10.0),
        Config(n_steps=40, sensors=(SensorConfig(), SensorConfig(**CAMERA))),
    ]


def _check_parity(cfg, seeds):
    """Same associations at every scan: same track ids and statuses, states equal up to
    rounding, identical metrics."""
    from dataclasses import replace

    from swarmtrack.experiments.runner import simulate

    for seed in seeds:
        m_ref, h_ref = simulate(cfg, seed, record=True)
        m_fast, h_fast = simulate(replace(cfg, fast=True), seed, record=True)
        for a, b in zip(h_ref, h_fast, strict=True):
            assert [(i, s) for i, s, _, _ in a["tracks"]] == [(i, s) for i, s, _, _ in b["tracks"]]
            for (_, _, xa, _), (_, _, xb, _) in zip(a["tracks"], b["tracks"], strict=True):
                np.testing.assert_allclose(xa, xb, rtol=1e-9, atol=1e-6)
            assert a["match"] == b["match"]
        assert m_ref.keys() == m_fast.keys()
        for k in m_ref:
            assert m_fast[k] == pytest.approx(m_ref[k], rel=1e-9, nan_ok=True)


@pytest.mark.parametrize("cfg_idx", range(4))
def test_fast_tracker_matches_reference_quick(cfg_idx):
    _check_parity(_parity_configs()[cfg_idx], range(5))


@pytest.mark.slow
@pytest.mark.parametrize("cfg_idx", range(4))
def test_fast_tracker_matches_reference_50_runs(cfg_idx):
    _check_parity(_parity_configs()[cfg_idx], range(50))
