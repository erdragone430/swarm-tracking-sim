import numpy as np

from swarmtrack.core.angles import wrap_components
from swarmtrack.estimation.kalman import KalmanFilter


class UnscentedKalmanFilter(KalmanFilter):
    def __init__(self, x0, P0, alpha=1.0, beta=2.0, kappa=0.0):
        super().__init__(x0, P0)
        self.lam, self.Wm, self.Wc = ut_weights(len(x0), alpha, beta, kappa)

    def update(self, z, sensor):
        z_mean, S, K = self.gain(sensor)
        y = z - z_mean
        wrap_components(y, sensor.angle_idx)
        self.x = self.x + K @ y
        self.P = self.P - K @ S @ K.T
        return y, S

    def gain(self, sensor):
        """Predicted measurement, innovation covariance S and gain K (unscented)."""
        X = sigma_points(self.x, self.P, self.lam)
        Z = np.array([sensor.h(p) for p in X])

        d = Z - Z[0]
        wrap_components(d, sensor.angle_idx)
        z_mean = Z[0] + self.Wm @ d
        wrap_components(z_mean, sensor.angle_idx)

        dz = Z - z_mean
        wrap_components(dz, sensor.angle_idx)
        dx = X - self.x

        S = (dz.T * self.Wc) @ dz + sensor.R
        Pxz = (dx.T * self.Wc) @ dz
        K = Pxz @ np.linalg.inv(S)
        return z_mean, S, K

    def predict_measurement(self, sensor):
        X = sigma_points(self.x, self.P, self.lam)
        Z = np.array([sensor.h(p) for p in X])

        d0 = Z - Z[0]
        wrap_components(d0, sensor.angle_idx)
        z_pred = Z[0] + self.Wm @ d0
        wrap_components(z_pred, sensor.angle_idx)

        dz = Z - z_pred
        wrap_components(dz, sensor.angle_idx)
        S = (dz.T * self.Wc) @ dz + sensor.R
        return z_pred, S


def sigma_points(x, P, lam=0.0):
    n = len(x)
    L = np.linalg.cholesky((n + lam) * P)
    points = np.empty((2 * n + 1, n))
    points[0] = x
    for i in range(n):
        points[i + 1] = x + L[:, i]
        points[n + i + 1] = x - L[:, i]
    return points


def ut_weights(n, alpha=1.0, beta=2.0, kappa=0.0):
    lam = alpha**2 * (n + kappa) - n
    w = 1.0 / (2 * (n + lam))
    Wm = np.full(2 * n + 1, w)
    Wc = np.full(2 * n + 1, w)
    Wm[0] = lam / (n + lam)
    Wc[0] = Wm[0] + (1 - alpha**2 + beta)
    return lam, Wm, Wc
