import numpy as np

from swarmtrack.estimation.ekf import ExtendedKalmanFilter
from swarmtrack.estimation.ukf import UnscentedKalmanFilter
from swarmtrack.sensing.radar_sensor import RadarSensor

sensor = RadarSensor(20.0, 0.005, 0.005)
x0 = np.array([4000.0, 3000.0, 1500.0, 60.0, 40.0, 0.0])
P0 = np.diag([50.0**2] * 3 + [100.0**2] * 3)


ekf = ExtendedKalmanFilter(x0, P0)
ukf = UnscentedKalmanFilter(x0, P0)

print(ekf.predict_measurement(sensor))
print(ukf.predict_measurement(sensor))
