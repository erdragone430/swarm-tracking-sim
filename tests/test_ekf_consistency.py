import numpy as np
import pytest

from swarmtrack.core.rng import spawn_rngs
from swarmtrack.estimation.ekf import ExtendedKalmanFilter
from swarmtrack.estimation.ukf import UnscentedKalmanFilter
from swarmtrack.estimation.models import cv_F, cv_Q
from swarmtrack.metrics.consistency import nees, nis
from swarmtrack.sensing.radar_sensor import RadarSensor
from swarmtrack.world.targets import simulate_cv_target

DT, N_STEPS, N_RUNS = 1.0, 100, 200
Q_TRUE = 0.5


def run_monte_carlo(q_filter, seed=0, pos_mean=(4000, 3000, 1500),
                    vel_mean=(60, 40, 0), sigma_ang=0.005, filter_cls=ExtendedKalmanFilter,
                    n_runs=N_RUNS):
    sensor = RadarSensor(20.0, sigma_ang, sigma_ang)      # 20 m, 5 mrad, 5 mrad
    F, Q_f = cv_F(DT), cv_Q(DT, q_filter)
    P0 = np.diag([50.0**2] * 3 + [20.0**2] * 3)
    nees_all, nis_all = [], []

    for rng in spawn_rngs(seed, n_runs):
        pos = rng.normal(pos_mean, 0.07 * pos_mean[0])
        vel = rng.normal(vel_mean, 10)
        x0 = np.concatenate([pos, vel])
        truth = simulate_cv_target(x0, DT, N_STEPS, Q_TRUE, rng)
        x_init = x0 + np.sqrt(np.diag(P0)) * rng.standard_normal(6)
        kf = filter_cls(x_init, P0)
        for k in range(1, N_STEPS + 1):
            kf.predict(F, Q_f)
            z = sensor.measure(truth[k], rng)
            y, S = kf.update(z, sensor)
            nees_all.append(nees(truth[k], kf.x, kf.P))
            nis_all.append(nis(y, S))
    return np.mean(nees_all), np.mean(nis_all)


def test_ekf_is_consistent():
    mean_nees, mean_nis = run_monte_carlo(Q_TRUE)
    assert 5.5 < mean_nees < 6.5
    assert 2.8 < mean_nis < 3.2


def test_ekf_wrong_noise_model_is_detected():
    mean_nees, _ = run_monte_carlo(Q_TRUE / 100)
    assert mean_nees > 20

def _ukf_vs_ekf_close_to_radar(n_runs):
    kw = dict(pos_mean=(200, 100, 50), vel_mean=(6, 4, 0), n_runs=n_runs)
    nees_ekf, _ = run_monte_carlo(Q_TRUE, filter_cls=ExtendedKalmanFilter, **kw)
    nees_ukf, _ = run_monte_carlo(Q_TRUE, filter_cls=UnscentedKalmanFilter, **kw)
    assert nees_ukf < nees_ekf
    assert nees_ukf < 9


@pytest.mark.slow
def test_ukf_beats_ekf_close_to_radar():
    _ukf_vs_ekf_close_to_radar(N_RUNS)


def test_ukf_beats_ekf_close_to_radar_quick():
    _ukf_vs_ekf_close_to_radar(40)
