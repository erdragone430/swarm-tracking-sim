import numpy as np

from swarmtrack.core.angles import wrap_angle
from swarmtrack.estimation.kalman import KalmanFilter


class UnscentedKalmanFilter(KalmanFilter):
    def __init__(self, x0, P0, alpha=1.0, beta=2.0, kappa=0.0):
        super().__init__(x0, P0)
        self.lam, self.Wm, self.Wc = ut_weights(len(x0), alpha, beta, kappa)

    def update(self, z, sensor):
        X = sigma_points(self.x, self.P, self.lam)
        Z = np.array([sensor.h(p) for p in X])

        d = Z - Z[0]
        d[:, 1] = wrap_angle(d[:, 1])
        z_mean = Z[0] + self.Wm @ d
        z_mean[1] = wrap_angle(z_mean[1])

        dz = Z - z_mean
        dz[:, 1] = wrap_angle(dz[:, 1])
        dx = X - self.x

        S = (dz.T * self.Wc) @ dz + sensor.R
        Pxz = (dx.T * self.Wc) @ dz
        K = Pxz @ np.linalg.inv(S)

        y = z - z_mean
        y[1] = wrap_angle(y[1])
        self.x = self.x + K @ y
        self.P = self.P - K @ S @ K.T
        return y, S

    def predict_measurement(self, sensor):
        X = sigma_points(self.x, self.P, self.lam)
        Z = np.array([sensor.h(p) for p in X])

        d0 = Z - Z[0]
        d0[:, 1] = wrap_angle(d0[:, 1])
        z_pred = Z[0] + self.Wm @ d0
        z_pred[1] = wrap_angle(z_pred[1])

        dz = Z - z_pred
        dz[:, 1] = wrap_angle(dz[:, 1])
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


