import itertools

import numpy as np
import pytest

from swarmtrack.association.gnn import associate_with_miss
from swarmtrack.association.jpda import gate_clusters, jpda_betas, pda_update
from swarmtrack.estimation.ekf import ExtendedKalmanFilter
from swarmtrack.estimation.ukf import UnscentedKalmanFilter
from swarmtrack.experiments.runner import Config, run_once
from swarmtrack.sensing.radar_sensor import RadarSensor

SENSOR = RadarSensor(20.0, 0.005, 0.005, pd=0.9, clutter_rate=3.0)
X0 = np.array([4000.0, 3000.0, 1500.0, 60.0, 40.0, 0.0])
P0 = np.diag([50.0**2] * 3 + [20.0**2] * 3)


def _random_problem(rng, T=2, M=3):
    log_g = rng.normal(-10.0, 2.0, (T, M))
    mask = rng.random((T, M)) < 0.7
    return log_g, mask


def _bruteforce(log_g, mask, pd, lam, pg=0.99):
    """Enumerate every joint event over all tracks and measurements (no clusters)."""
    T, M = mask.shape
    beta = np.zeros((T, 1 + M))
    total = 0.0
    for e in itertools.product(*[[-1, *range(M)] for _ in range(T)]):
        used = [j for j in e if j >= 0]
        if len(used) != len(set(used)) or any(j >= 0 and not mask[i, j] for i, j in enumerate(e)):
            continue
        w = np.prod(
            [(1 - pd * pg) if j < 0 else pd * np.exp(log_g[i, j]) / lam for i, j in enumerate(e)]
        )
        total += w
        for i, j in enumerate(e):
            beta[i, 1 + j if j >= 0 else 0] += w
    return beta / total


@pytest.mark.parametrize("seed", range(20))
def test_jpda_matches_bruteforce_small(seed):
    log_g, mask = _random_problem(np.random.default_rng(seed))
    beta, _, n_fallback = jpda_betas(log_g, mask, 0.9, 1e-4)
    np.testing.assert_allclose(beta, _bruteforce(log_g, mask, 0.9, 1e-4), atol=1e-12)
    assert n_fallback == 0


@pytest.mark.parametrize("seed", range(10))
def test_jpda_betas_sum_to_one(seed):
    rng = np.random.default_rng(100 + seed)
    log_g, mask = _random_problem(rng, T=5, M=6)
    beta, _, _ = jpda_betas(log_g, mask, 0.8, 1e-5)
    np.testing.assert_allclose(beta.sum(axis=1), 1.0)
    assert np.all(beta >= 0) and np.all(beta[:, 1:].sum(axis=0) <= 1 + 1e-12)
    assert np.all(beta[:, 1:][~mask] == 0)


def test_gate_clusters():
    mask = np.array([[1, 0, 0], [1, 1, 0], [0, 0, 0], [0, 0, 1]], dtype=bool)
    got = sorted(gate_clusters(mask))
    assert got == [([0, 1], [0, 1]), ([2], []), ([3], [2])]


@pytest.mark.parametrize("filt", [ExtendedKalmanFilter, UnscentedKalmanFilter])
def test_jpda_single_meas_equals_kf(filt):
    rng = np.random.default_rng(0)
    z = SENSOR.measure(X0, rng)
    a, b = filt(X0, P0), filt(X0, P0)
    z_pred, S = a.predict_measurement(SENSOR)
    y = z - z_pred
    log_g = np.array(
        [[-0.5 * y @ np.linalg.solve(S, y) - 0.5 * np.linalg.slogdet(2 * np.pi * S)[1]]]
    )
    beta, _, _ = jpda_betas(log_g, np.ones((1, 1), bool), pd=1.0, clutter_density=0.0)
    np.testing.assert_allclose(beta, [[0.0, 1.0]])
    pda_update(a, SENSOR, z[None, :], beta[0])
    b.update(z, SENSOR)
    np.testing.assert_allclose(a.x, b.x, rtol=1e-12, atol=1e-9)
    np.testing.assert_allclose(a.P, b.P, rtol=1e-9, atol=1e-9)


def test_pda_missed_only_leaves_track_unchanged():
    f = ExtendedKalmanFilter(X0, P0)
    pda_update(f, SENSOR, np.empty((0, 3)), np.array([1.0]))
    np.testing.assert_array_equal(f.x, X0)


def test_pda_two_measurements_inflates_covariance():
    rng = np.random.default_rng(1)
    Z = np.array([SENSOR.measure(X0, rng), SENSOR.measure(X0 + [80, 0, 0, 0, 0, 0], rng)])
    one, two = ExtendedKalmanFilter(X0, P0), ExtendedKalmanFilter(X0, P0)
    pda_update(one, SENSOR, Z[:1], np.array([0.0, 1.0]))
    pda_update(two, SENSOR, Z, np.array([0.0, 0.5, 0.5]))
    assert np.trace(two.P[:3, :3]) > np.trace(one.P[:3, :3])  # spread of the hypotheses


def test_cap_falls_back_to_gnn():
    rng = np.random.default_rng(3)
    log_g, _ = _random_problem(rng, T=4, M=4)
    mask = np.ones((4, 4), bool)  # 5^4 = 625 events bound
    beta, n_c, n_f = jpda_betas(log_g, mask, 0.9, 1e-4, cap=100)
    assert (n_c, n_f) == (1, 1)
    assert set(np.unique(beta)) <= {0.0, 1.0}  # hard GNN decisions
    np.testing.assert_allclose(beta.sum(axis=1), 1.0)


def test_lr_assignment_prefers_miss_over_a_bad_pair():
    cost = np.array([[-3.0, 2.0], [5.0, 4.0]])  # only pair (0, 0) beats "missed"
    pairs, free_t, free_m = associate_with_miss(cost, np.ones((2, 2), bool))
    assert pairs == [(0, 0)] and free_t == [1] and free_m == [1]


@pytest.mark.parametrize(
    "kw", [{"association": "jpda"}, {"gnn_cost": "lr"}, {"association": "jpda", "tracker_pd": 0.45}]
)
def test_run_once_jpda_and_lr_end_to_end(kw):
    r = run_once(Config(n_steps=40, clutter_rate=10.0, **kw), 0)
    assert np.isfinite(r["ospa"]) and 0.0 <= r["jpda_fallback"] <= 1.0
    if kw.get("association") == "jpda":
        assert r != run_once(Config(n_steps=40, clutter_rate=10.0), 0)


def test_jpda_with_imm_raises_clearly():
    from swarmtrack.estimation.imm import ImmConfig

    with pytest.raises(ValueError, match="IMM"):
        run_once(Config(n_steps=40, association="jpda", imm=ImmConfig()), 0)
