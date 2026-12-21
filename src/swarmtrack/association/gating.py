import numpy as np

from swarmtrack.core.angles import wrap_components


def mahalanobis_sq(z, z_pred, S, angle_idx):
    y = wrap_components(z - z_pred, angle_idx)
    return float(y.T @ np.linalg.solve(S, y))


def gate(Z, z_pred, S, gamma, angle_idx):
    """Squared Mahalanobis distance of each measurement in Z (m, dim_z) and the mask d2 < gamma.

    angle_idx: measurement components that are angles (wrapped in the residual).
    """
    d2 = np.array([mahalanobis_sq(z, z_pred, S, angle_idx) for z in Z])
    return d2, d2 < gamma
