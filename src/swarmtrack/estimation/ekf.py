import numpy as np

from swarmtrack.core.angles import wrap_components
from swarmtrack.estimation.kalman import KalmanFilter


class ExtendedKalmanFilter(KalmanFilter):
    def gain(self, sensor):
        """Predicted measurement, innovation covariance S and Kalman gain K."""
        H = sensor.jacobian(self.x)
        S = H @ self.P @ H.T + sensor.R
        K = self.P @ H.T @ np.linalg.inv(S)
        return sensor.h(self.x), S, K

    def update(self, z, sensor):
        H = sensor.jacobian(self.x)
        z_pred, S, K = self.gain(sensor)
        y = z - z_pred
        wrap_components(y, sensor.angle_idx)
        self.x = self.x + K @ y
        A = np.eye(len(self.x)) - K @ H
        self.P = A @ self.P @ A.T + K @ sensor.R @ K.T
        return y, S

    def predict_measurement(self, sensor):
        H = sensor.jacobian(self.x)
        return sensor.h(self.x), H @ self.P @ H.T + sensor.R
