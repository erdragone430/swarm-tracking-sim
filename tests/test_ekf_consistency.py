import numpy as np

from swarmtrack.core.rng import spawn_rngs
from swarmtrack.estimation.ekf import ExtendedKalmanFilter
from swarmtrack.estimation.models import cv_F, cv_Q
from swarmtrack.metrics.consistency import nees, nis
from swarmtrack.sensing.radar_sensor import RadarSensor
from swarmtrack.world.targets import simulate_cv_target

DT, N_STEPS, N_RUNS = 1.0, 100, 200
Q_TRUE = 0.5


def run_monte_carlo(q_filter, seed=0):
    sensor = RadarSensor(20.0, 0.005, 0.005)      # 20 m, 5 mrad, 5 mrad
    F, Q_f = cv_F(DT), cv_Q(DT, q_filter)
    P0 = np.diag([50.0**2] * 3 + [20.0**2] * 3)
    nees_all, nis_all = [], []

    for rng in spawn_rngs(seed, N_RUNS):
        pos = rng.normal([4000, 3000, 1500], 300)
        vel = rng.normal([60, 40, 0], 10)
        x0 = np.concatenate([pos, vel])
        truth = simulate_cv_target(x0, DT, N_STEPS, Q_TRUE, rng)
        x_init = x0 + np.sqrt(np.diag(P0)) * rng.standard_normal(6)
        kf = ExtendedKalmanFilter(x_init, P0)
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
