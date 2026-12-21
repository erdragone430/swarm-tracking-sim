import numpy as np

from swarmtrack.core.angles import wrap_angle


def mahalanobis_sq(z, z_pred, S):
    y = z - z_pred
    y[1] = wrap_angle(y[1])
    return float(y.T @ np.linalg.solve(S, y))


def gate(Z, z_pred, S, gamma):
    """For each measure in Z (m, 3): d^2 mask correctenees"""
    d2 = np.array([mahalanobis_sq(z, z_pred, S) for z in Z])
    return d2, d2 < gamma
