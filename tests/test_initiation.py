import numpy as np
import pytest

from swarmtrack.estimation.ekf import ExtendedKalmanFilter
from swarmtrack.estimation.models import cv_F, cv_Q
from swarmtrack.experiments.runner import Config, run_once
from swarmtrack.metrics.consistency import nees
from swarmtrack.sensing.radar_sensor import RadarSensor
from swarmtrack.tracking.initiation import (
    TwoPointInitiator,
    cartesian_cov,
    two_point_state,
    velocity_process_var,
)
from swarmtrack.tracking.tracker import Tracker
from swarmtrack.world.targets import simulate_cv_target

SENSOR = RadarSensor(20.0, 0.005, 0.005)
X0 = np.array([4000.0, 3000.0, 1500.0, 60.0, 40.0, -5.0])


def test_two_point_velocity_exact_noise_free():
    init = TwoPointInitiator(SENSOR, dt=1.0, q=0.5)
    truth = simulate_cv_target(X0, 1.0, 2, 0.0, np.random.default_rng(0))  # q=0: exact CV
    assert init.step(np.array([SENSOR.h(truth[0])])) == []
    ((x, P),) = init.step(np.array([SENSOR.h(truth[1])]))
    np.testing.assert_allclose(x, truth[1], atol=1e-6)


def test_two_point_covariance_symmetric_pd():
    rng = np.random.default_rng(1)
    R1, R2 = (cartesian_cov(SENSOR, SENSOR.measure(X0, rng)) for _ in range(2))
    _, P = two_point_state(X0[:3], R1, X0[:3] + 60, R2, 1.0, velocity_process_var(1, 1.0, 0.5))
    np.testing.assert_allclose(P, P.T)
    assert np.all(np.linalg.eigvalsh(P) > 0)


def test_velocity_process_var_single_step():
    assert velocity_process_var(1, 2.0, 0.5) == pytest.approx(0.5 * 4.0 / 4)


def test_cartesian_cov_matches_monte_carlo():
    rng = np.random.default_rng(2)
    z0 = SENSOR.h(X0)
    pts = np.array(
        [
            SENSOR.to_cartesian(z0 + np.sqrt(np.diag(SENSOR.R)) * rng.standard_normal(3))
            for _ in range(20000)
        ]
    )
    np.testing.assert_allclose(np.cov(pts.T), cartesian_cov(SENSOR, z0), rtol=0.05, atol=5.0)


@pytest.mark.parametrize("n_steps", [1, 2])
def test_two_point_nees_consistent(n_steps):
    """Over many draws, NEES of the two-point state is about 6 when process noise is
    included, and clearly larger without it when q is large."""
    # q large enough that the process term (q dt^2 / 4 = 1000 m^2/s^2 for one step) is
    # comparable to the measurement term (R1 + R2) / dt^2 ~ 1e3 m^2/s^2
    q, dt, rng = 4000.0, 1.0, np.random.default_rng(3)
    with_q, without_q = [], []
    for _ in range(3000):
        truth = simulate_cv_target(X0, dt, n_steps, q, rng)
        z1, z2 = SENSOR.measure(truth[0], rng), SENSOR.measure(truth[-1], rng)
        p1, p2 = SENSOR.to_cartesian(z1), SENSOR.to_cartesian(z2)
        R1, R2 = cartesian_cov(SENSOR, z1), cartesian_cov(SENSOR, z2)
        x, P = two_point_state(p1, R1, p2, R2, n_steps * dt, velocity_process_var(n_steps, dt, q))
        x0, P0 = two_point_state(p1, R1, p2, R2, n_steps * dt)
        with_q.append(nees(truth[-1], x, P))
        without_q.append(nees(truth[-1], x0, P0))
    assert 5.6 < np.mean(with_q) < 6.4
    assert np.mean(without_q) > 7.0


def test_candidate_pairs_after_one_missed_scan():
    init = TwoPointInitiator(SENSOR, dt=1.0, q=0.0, max_age=2)
    truth = simulate_cv_target(X0, 1.0, 3, 0.0, np.random.default_rng(0))
    init.step(np.array([SENSOR.h(truth[0])]))
    assert init.step(np.empty((0, 3))) == []  # missed detection
    ((x, _),) = init.step(np.array([SENSOR.h(truth[2])]))
    np.testing.assert_allclose(x[3:], X0[3:], atol=1e-6)  # velocity over a 2-step gap


def test_candidate_expires():
    init = TwoPointInitiator(SENSOR, dt=1.0, q=0.0, max_age=2)
    truth = simulate_cv_target(X0, 1.0, 3, 0.0, np.random.default_rng(0))
    init.step(np.array([SENSOR.h(truth[0])]))
    init.step(np.empty((0, 3)))
    init.step(np.empty((0, 3)))
    assert init.step(np.array([SENSOR.h(truth[3])])) == []  # too late: new candidate instead
    assert len(init.candidates) == 1


def test_velocity_gate_rejects_far_pair():
    init = TwoPointInitiator(SENSOR, dt=1.0, q=0.0, v_max=200.0)
    init.step(np.array([SENSOR.h(X0)]))
    far = X0.copy()
    far[:3] += [300.0, 0.0, 0.0]  # implies 300 m/s
    assert init.step(np.array([SENSOR.h(far)])) == []


def test_tracker_two_point_single_target_end_to_end():
    rng = np.random.default_rng(4)
    truth = simulate_cv_target(X0, 1.0, 10, 0.5, rng)
    tracker = Tracker(
        SENSOR,
        cv_F(1.0),
        cv_Q(1.0, 0.5),
        ExtendedKalmanFilter,
        gamma=11.34,
        P0=np.eye(6),
        initiator=TwoPointInitiator(SENSOR, 1.0, 0.5),
    )
    for k in range(11):
        tracker.step(np.array([SENSOR.measure(truth[k], rng)]))
    (track,) = tracker.confirmed()
    assert track.hits == 11  # 2 from initiation + 9 updates
    assert np.linalg.norm(track.kf.x[3:] - truth[10, 3:]) < 15.0


def test_run_once_two_point_end_to_end():
    r = run_once(Config(n_steps=40, init="two_point"), 0)
    assert np.isfinite(r["ospa"]) and r["continuity"] > 0.5


def test_unknown_init_raises():
    with pytest.raises(ValueError, match="unknown init"):
        run_once(Config(n_steps=40, init="three_point"), 0)
