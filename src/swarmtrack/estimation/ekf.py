import numpy as np

from swarmtrack.core.angles import wrap_components
from swarmtrack.estimation.kalman import KalmanFilter


class ExtendedKalmanFilter(KalmanFilter):
    def update(self, z, sensor):
        H = sensor.jacobian(self.x)
        y = z - sensor.h(self.x)
        wrap_components(y, sensor.angle_idx)
        S = H @ self.P @ H.T + sensor.R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        A = np.eye(len(self.x)) - K @ H
        self.P = A @ self.P @ A.T + K @ sensor.R @ K.T
        return y, S

    def predict_measurement(self, sensor):
        H = sensor.jacobian(self.x)
        return sensor.h(self.x), H @ self.P @ H.T + sensor.R
