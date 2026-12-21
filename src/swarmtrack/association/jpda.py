"""Joint Probabilistic Data Association, exact per gate cluster (see docs/notes/jpda.md).

Notation: T tracks, M measurements, ``mask[i, j]`` = measurement j is in track i's gate,
``log_g[i, j]`` = log N(y_ij; 0, S_i). A joint event assigns each track at most one
gated measurement (or none) and each measurement to at most one track (or clutter):

    P(event) ∝ prod_{assigned (i, j)} Pd g_ij / lambda * prod_{undetected i} (1 - Pd PG)

with lambda the clutter density in measurement space. beta[i, 1 + j] is the probability
that measurement j came from track i; beta[i, 0] that track i was not detected.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from swarmtrack.core.angles import wrap_components


def gate_clusters(mask):
    """Connected components of the bipartite gate graph: list of (tracks, measurements).

    Tracks with no gated measurement are singleton clusters with no measurements;
    measurements in no gate belong to no cluster.
    """
    T, M = mask.shape
    A = np.zeros((T + M, T + M), dtype=bool)
    A[:T, T:] = mask
    n, labels = connected_components(csr_matrix(A), directed=False)
    out = []
    for c in range(n):
        idx = np.flatnonzero(labels == c)
        tracks = [int(i) for i in idx if i < T]
        if tracks:
            out.append((tracks, [int(i) - T for i in idx if i >= T]))
    return out


def _events(tracks, options):
    """All joint events: tuples with, per track, a measurement index or -1 (missed)."""
    if not tracks:
        yield ()
        return
    for rest in _events(tracks[1:], options):
        used = set(rest)
        yield (-1, *rest)
        for j in options[tracks[0]]:
            if j not in used:
                yield (j, *rest)


def jpda_betas(log_g, mask, pd, clutter_density, pg=0.99, cap=10_000, fallback_cost=None):
    """Association probabilities beta (T x (1 + M)) by exact enumeration per cluster.

    A cluster whose event count could exceed ``cap`` (bound: prod_i (1 + gated_i)) is
    resolved by GNN instead (Hungarian on ``fallback_cost``, default -log_g), giving
    hard 0/1 betas. Returns (beta, n_clusters, n_fallbacks), counting only clusters
    that contain at least one measurement.
    """
    T, M = mask.shape
    beta = np.zeros((T, 1 + M))
    beta[:, 0] = 1.0
    lam = max(clutter_density, 1e-300)  # lambda = 0 would make clutter impossible
    log_lr = np.log(pd) + log_g - np.log(lam)  # one assignment vs. clutter
    log_miss = np.log(max(1.0 - pd * pg, 1e-300))
    cost = -log_g if fallback_cost is None else fallback_cost
    n_clusters = n_fallbacks = 0
    for tracks, meas in gate_clusters(mask):
        if not meas:
            continue
        n_clusters += 1
        options = {i: [j for j in meas if mask[i, j]] for i in tracks}
        if np.prod([1.0 + len(options[i]) for i in tracks]) > cap:
            n_fallbacks += 1
            sub = np.where(mask[np.ix_(tracks, meas)], cost[np.ix_(tracks, meas)], 1e9)
            for r, c in zip(*linear_sum_assignment(sub), strict=True):
                if sub[r, c] < 1e9:
                    beta[tracks[r], 0] = 0.0
                    beta[tracks[r], 1 + meas[c]] = 1.0
            continue
        events = list(_events(tracks, options))
        logw = np.array(
            [
                sum(log_miss if j < 0 else log_lr[i, j] for i, j in zip(tracks, e, strict=True))
                for e in events
            ]
        )
        w = np.exp(logw - logw.max())
        w /= w.sum()
        for e, p in zip(events, w, strict=True):
            for i, j in zip(tracks, e, strict=True):
                beta[i, 1 + j if j >= 0 else 0] += p
        beta[tracks, 0] -= 1.0  # undo the initial 1 for tracks in enumerated clusters
    return beta, n_clusters, n_fallbacks


def pda_update(kf, sensor, Z, beta_row):
    """Probabilistic data association update of one track.

    beta_row: (1 + M,) with beta_0 = probability of no detection. The innovation is the
    beta-weighted mean residual; the covariance blends the prior (if missed), the
    updated covariance (if detected) and the spread of the residuals.
    """
    js = np.flatnonzero(beta_row[1:] > 0)
    if len(js) == 0:
        return
    b = beta_row[1 + js]
    z_pred, S, K = kf.gain(sensor)
    Y = wrap_components(Z[js] - z_pred, sensor.angle_idx)
    y = b @ Y
    spread = (Y.T * b) @ Y - np.outer(y, y)
    b0 = beta_row[0]
    kf.x = kf.x + K @ y
    kf.P = b0 * kf.P + (1 - b0) * (kf.P - K @ S @ K.T) + K @ spread @ K.T
