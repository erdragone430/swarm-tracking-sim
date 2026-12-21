import numpy as np
import pytest

from swarmtrack.estimation.ekf import ExtendedKalmanFilter
from swarmtrack.estimation.imm import (
    ImmConfig,
    IMMFilter,
    LinearModel,
    PaddedSensor,
    ct7_f,
    ct7_jacobian,
    make_imm_factory,
)
from swarmtrack.estimation.models import ct_F, cv_F, cv_Q
from swarmtrack.estimation.ukf import UnscentedKalmanFilter
from swarmtrack.experiments.config_io import config_from_dict
from swarmtrack.experiments.runner import Config, run_once
from swarmtrack.sensing.radar_sensor import RadarSensor
from swarmtrack.world.targets import ManeuverConfig

SENSOR = RadarSensor(20.0, 0.005, 0.005)
X0 = np.array([4000.0, 3000.0, 1500.0, 60.0, 40.0, 0.0])
P0 = np.diag([50.0**2] * 3 + [20.0**2] * 3)


def _turn_truth(omega, n, rng, q=0.0):
    xs = [X0]
    for _ in range(n):
        a = np.sqrt(q) * rng.standard_normal(3)
        xs.append(ct_F(1.0, omega) @ xs[-1] + np.concatenate([a / 2, a]))
    return np.array(xs)


def test_imm_single_mode_equals_ekf():
    rng = np.random.default_rng(0)
    F, Q = cv_F(1.0), cv_Q(1.0, 0.5)
    imm = IMMFilter(X0, P0, [LinearModel(F, Q)], [[1.0]], ExtendedKalmanFilter, [1.0])
    ekf = ExtendedKalmanFilter(X0, P0)
    truth = _turn_truth(0.0, 20, rng, q=0.5)
    for k in range(1, 21):
        imm.predict()
        ekf.predict(F, Q)
        z = SENSOR.measure(truth[k], rng)
        imm.update(z, SENSOR)
        ekf.update(z, SENSOR)
    np.testing.assert_allclose(imm.x, ekf.x, rtol=0, atol=1e-9)
    np.testing.assert_allclose(imm.P, ekf.P, rtol=1e-10)


def test_imm_identical_modes_equal_single_filter():
    F, Q = cv_F(1.0), cv_Q(1.0, 0.5)
    PI = [[0.9, 0.1], [0.1, 0.9]]
    imm = IMMFilter(X0, P0, [LinearModel(F, Q)] * 2, PI, ExtendedKalmanFilter, [0.5, 0.5])
    ekf = ExtendedKalmanFilter(X0, P0)
    rng = np.random.default_rng(1)
    for _ in range(10):
        imm.predict()
        ekf.predict(F, Q)
        z = SENSOR.measure(ekf.x + rng.normal(0, 30, 6), rng)
        imm.update(z, SENSOR)
        ekf.update(z, SENSOR)
    np.testing.assert_allclose(imm.x, ekf.x, atol=1e-8)
    np.testing.assert_allclose(imm.mu, [0.5, 0.5])


@pytest.mark.parametrize("estimate_omega", [False, True])
def test_imm_mode_probs_sum_to_one(estimate_omega):
    f = make_imm_factory(ImmConfig(estimate_omega=estimate_omega), 1.0, ExtendedKalmanFilter)(
        X0, P0
    )
    rng = np.random.default_rng(2)
    truth = _turn_truth(0.1, 15, rng)
    for k in range(1, 16):
        f.predict()
        assert np.isclose(f.mu.sum(), 1.0)
        f.update(SENSOR.measure(truth[k], rng), SENSOR)
        assert np.isclose(f.mu.sum(), 1.0) and np.all(f.mu >= 0)


@pytest.mark.parametrize("omega, mode", [(0.1, 1), (-0.1, 2), (0.0, 0)])
def test_imm_a_picks_the_right_mode(omega, mode):
    f = make_imm_factory(ImmConfig(), 1.0, ExtendedKalmanFilter)(X0, P0)
    rng = np.random.default_rng(3)
    truth = _turn_truth(omega, 40, rng)
    for k in range(1, 41):
        f.predict()
        f.update(SENSOR.measure(truth[k], rng), SENSOR)
    assert int(np.argmax(f.mu)) == mode and f.mu[mode] > 0.6


@pytest.mark.parametrize("omega", [0.0, 1e-7, -2e-4, 0.08, -0.15, 0.6])
def test_ct7_jacobian_matches_finite_differences(omega):
    x = np.concatenate([X0 + [0, 0, 0, 3.0, -7.0, 1.0], [omega]])
    J = ct7_jacobian(x, 1.0)
    h = 1e-6
    J_fd = np.column_stack(
        [(ct7_f(x + h * e, 1.0) - ct7_f(x - h * e, 1.0)) / (2 * h) for e in np.eye(7)]
    )
    np.testing.assert_allclose(J, J_fd, atol=1e-6)


def test_ct7_matches_ct_F_and_is_continuous_at_series_switch():
    for omega in (0.0, 0.05, -0.12):
        x = np.concatenate([X0, [omega]])
        np.testing.assert_allclose(ct7_f(x, 1.0)[:6], ct_F(1.0, omega) @ X0, atol=1e-9)
    lo = ct7_f(np.concatenate([X0, [0.999e-3]]), 1.0)
    hi = ct7_f(np.concatenate([X0, [1.001e-3]]), 1.0)
    assert np.max(np.abs(lo - hi)[:6]) < 1e-3  # smooth: change of omega by 2e-6 only


def test_padded_sensor_jacobian():
    H = PaddedSensor(SENSOR, 7).jacobian(np.concatenate([X0, [0.1]]))
    assert H.shape == (3, 7) and np.all(H[:, 6] == 0)
    np.testing.assert_allclose(H[:, :6], SENSOR.jacobian(X0))


@pytest.mark.parametrize("base", [ExtendedKalmanFilter, UnscentedKalmanFilter])
def test_imm_b_estimates_turn_rate(base):
    cfg = ImmConfig(estimate_omega=True, sigma_omega=0.01, omega0_std=0.1)
    f = make_imm_factory(cfg, 1.0, base)(X0, P0)
    rng = np.random.default_rng(4)
    truth = _turn_truth(0.08, 40, rng)
    for k in range(1, 41):
        f.predict()
        f.update(SENSOR.measure(truth[k], rng), SENSOR)
    ct_mode = f.filters[1]
    assert abs(ct_mode.x[6] - 0.08) < 0.02
    assert f.mu[1] > 0.6


def test_imm_config_from_toml_dict():
    cfg = config_from_dict({"imm": {"omegas": [0.05, -0.05], "p_stay": 0.9}})
    assert cfg.imm == ImmConfig(omegas=(0.05, -0.05), p_stay=0.9)


@pytest.mark.parametrize("estimate_omega", [False, True])
def test_run_once_with_imm_end_to_end(estimate_omega):
    cfg = Config(
        n_steps=40, maneuver=ManeuverConfig(), imm=ImmConfig(estimate_omega=estimate_omega)
    )
    r = run_once(cfg, 0)
    assert np.isfinite(r["ospa"]) and np.isfinite(r["nees"])


@pytest.mark.parametrize("omega", [0.0, 0.1])
def test_ct_omega_predict_ekf_and_ukf_agree_for_small_covariance(omega):
    from swarmtrack.estimation.imm import CTOmegaModel

    x = np.concatenate([X0, [omega]])
    P = np.diag([1.0] * 3 + [0.1] * 3 + [1e-6])
    model = CTOmegaModel(1.0, q=0.5, sigma_omega=0.01)
    e, u = ExtendedKalmanFilter(x, P), UnscentedKalmanFilter(x, P)
    model.predict(e)
    model.predict(u)
    np.testing.assert_allclose(u.x, e.x, atol=1e-3)
    np.testing.assert_allclose(u.P, e.P, rtol=1e-3, atol=1e-6)
