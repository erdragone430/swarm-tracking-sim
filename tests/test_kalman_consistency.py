import numpy as np

from swarmtrack.core.rng import spawn_rngs
from swarmtrack.estimation.kalman import KalmanFilter
from swarmtrack.estimation.models import cv_F, cv_Q
from swarmtrack.metrics.consistency import nees, nis
from swarmtrack.sensing.position_sensor import PositionSensor
from swarmtrack.world.targets import simulate_cv_target

DT, N_STEPS, N_RUNS = 1.0, 100, 200
Q_TRUE, SIGMA = 0.5, 20.0


def run_monte_carlo(q_filter, seed=0):
    sensor = PositionSensor(SIGMA)
    F, Q_f = cv_F(DT), cv_Q(DT, q_filter)
    P0 = np.diag([SIGMA**2] * 3 + [50.0**2] * 3)
    nees_all, nis_all = [], []

    for rng in spawn_rngs(seed, N_RUNS):
        x0 = np.concatenate([rng.normal(0, 1000, 3), rng.normal(0, 50, 3)])
        truth = simulate_cv_target(x0, DT, N_STEPS, Q_TRUE, rng)
        x_init = x0 + np.sqrt(np.diag(P0)) * rng.standard_normal(6)
        kf = KalmanFilter(x_init, P0)
        for k in range(1, N_STEPS + 1):
            kf.predict(F, Q_f)
            z = sensor.measure(truth[k], rng)
            y, S = kf.update(z, sensor.H, sensor.R)
            nees_all.append(nees(truth[k], kf.x, kf.P))
            nis_all.append(nis(y, S))
    return np.mean(nees_all), np.mean(nis_all)


def test_filter_is_consistent():
    mean_nees, mean_nis = run_monte_carlo(q_filter=Q_TRUE)
    assert 5.6 < mean_nees < 6.4
    assert 2.8 < mean_nis < 3.2


def test_wrong_noise_model_is_detected():
    mean_nees, _ = run_monte_carlo(q_filter=Q_TRUE / 100)
    assert mean_nees > 8
