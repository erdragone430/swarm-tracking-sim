import numpy as np

from swarmtrack.estimation.kalman import KalmanFilter
from swarmtrack.estimation.models import cv_F, cv_Q
from swarmtrack.sensing.position_sensor import PositionSensor
from swarmtrack.world.targets import simulate_cv_target

dt, n, q, sigma = 1.0, 200, 0.5, 20.0
rng = np.random.default_rng(42)

# Ground truth
x0 = np.array([0, 0, 1000, 120, 40, 0.0])
truth = simulate_cv_target(x0, dt, n, q, rng)

# Sensor and filter
sensor = PositionSensor(sigma)
P0 = np.diag([sigma**2] * 3 + [50.0**2] * 3)
kf = KalmanFilter(x0 + np.sqrt(np.diag(P0)) * rng.standard_normal(6), P0)
F, Q = cv_F(dt), cv_Q(dt, q)

err_meas, err_kf, err_vel = [], [], []
for k in range(1, n + 1):
    kf.predict(F, Q)
    z = sensor.measure(truth[k], rng)
    kf.update(z, sensor.H, sensor.R)
    if k > 20:  # skip the initial transient
        err_meas.append(np.linalg.norm(z - truth[k, :3]))
        err_kf.append(np.linalg.norm(kf.x[:3] - truth[k, :3]))
        err_vel.append(np.linalg.norm(kf.x[3:] - truth[k, 3:]))


def rms(e):
    return np.sqrt(np.mean(np.square(e)))


print(f"position RMSE, raw measurement : {rms(err_meas):6.2f} m")
print(f"position RMSE, Kalman filter   : {rms(err_kf):6.2f} m")
print(f"velocity RMSE, Kalman filter   : {rms(err_vel):6.2f} m/s")
