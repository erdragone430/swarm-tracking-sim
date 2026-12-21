"""Fast gating and assignment for many targets (see docs/notes/scaling.md).

The loops in ``gating.py`` / ``gnn.py`` stay the reference implementation; the tests
check that these give the same gate decisions and assignments.
"""

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from swarmtrack.association.jpda import gate_clusters
from swarmtrack.core.angles import wrap_components


def batch_gate(Z, z_pred, S, gamma, angle_idx, candidates=None):
    """Squared Mahalanobis distances of all measurements to one track, vectorized.

    Same result as ``gating.gate`` (up to rounding). ``candidates``: optional indices of
    the measurements to evaluate (e.g. from a KD-tree pre-gate); the others get
    d2 = inf and are outside the gate.
    """
    M = len(Z)
    d2 = np.full(M, np.inf)
    idx = np.arange(M) if candidates is None else np.asarray(candidates, int)
    if len(idx):
        Y = wrap_components(Z[idx] - z_pred, angle_idx)
        d2[idx] = np.einsum("ij,ij->i", Y, cho_solve(cho_factor(S), Y.T).T)
    return d2, d2 < gamma


class KDTreePregate:
    """Candidate measurements per track from a KD-tree on Cartesian measurement positions.

    A measurement can only be inside a track's gate if its Cartesian position lies
    within a ball around the predicted position. The radius comes from the gate in
    Cartesian space: sqrt(gamma * largest eigenvalue of J S J^T), with J the Jacobian
    of ``sensor.to_cartesian`` at the predicted measurement, times a safety ``margin``
    for the nonlinearity (the tests check the pre-gate never drops a gated pair).
    """

    def __init__(self, sensor, Z, margin=1.5):
        self.sensor, self.margin = sensor, margin
        self.points = np.array([sensor.to_cartesian(z) for z in Z]).reshape(-1, 3)
        self.tree = cKDTree(self.points) if len(Z) else None

    def candidates(self, z_pred, S, gamma, eps=1e-6):
        if self.tree is None:
            return np.empty(0, int)
        J = np.empty((3, len(z_pred)))
        for i in range(len(z_pred)):
            dz = np.zeros(len(z_pred))
            dz[i] = eps * max(1.0, abs(z_pred[i]))
            J[:, i] = (
                self.sensor.to_cartesian(z_pred + dz) - self.sensor.to_cartesian(z_pred - dz)
            ) / (2 * dz[i])
        radius = self.margin * np.sqrt(gamma * np.linalg.eigvalsh(J @ S @ J.T)[-1])
        return np.array(
            self.tree.query_ball_point(self.sensor.to_cartesian(z_pred), radius), dtype=int
        )


def component_assignment(cost, mask, big=1e6):
    """Like ``gnn.associate``, solved per connected component of the gate graph.

    Returns (pairs, free_tracks, free_measurements), pairs sorted by track.
    """
    T, M = mask.shape
    pairs = []
    for tracks, meas in gate_clusters(mask):
        if not meas:
            continue
        sub = np.where(mask[np.ix_(tracks, meas)], cost[np.ix_(tracks, meas)], big)
        for r, c in zip(*linear_sum_assignment(sub), strict=True):
            if mask[tracks[r], meas[c]]:
                pairs.append((tracks[r], meas[c]))
    pairs.sort()
    used_t, used_m = {i for i, _ in pairs}, {j for _, j in pairs}
    return pairs, [i for i in range(T) if i not in used_t], [j for j in range(M) if j not in used_m]
