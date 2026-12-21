import numpy as np
from scipy.optimize import linear_sum_assignment


def associate(cost, mask, big=1e6):
    """Minimum-cost one-to-one assignment restricted to gated pairs.

    cost, mask: arrays (T, M), e.g. squared Mahalanobis distances and the gate mask.
    Returns (pairs, free_tracks, free_measurements).
    """
    T, M = cost.shape
    cost = np.where(mask, cost, big)
    rows, cols = linear_sum_assignment(cost)

    pairs = [(i, j) for i, j in zip(rows, cols, strict=True) if mask[i, j]]
    used_t = {i for i, _ in pairs}
    used_m = {j for _, j in pairs}
    free_tracks = [i for i in range(T) if i not in used_t]
    free_meas = [j for j in range(M) if j not in used_m]
    return pairs, free_tracks, free_meas


def associate_with_miss(cost, mask, big=1e6):
    """Like ``associate``, but each track may also stay unassigned at cost 0.

    For a log-likelihood-ratio cost (negative = worth assigning): the problem is padded
    with one "missed" column per track, so a pair is only made if it beats leaving
    the track missed and the measurement as clutter.
    """
    T, M = cost.shape
    miss = np.full((T, T), big)
    np.fill_diagonal(miss, 0.0)
    rows, cols = linear_sum_assignment(np.hstack([np.where(mask, cost, big), miss]))
    pairs = [(i, j) for i, j in zip(rows, cols, strict=True) if j < M and mask[i, j]]
    used_t, used_m = {i for i, _ in pairs}, {j for _, j in pairs}
    return pairs, [i for i in range(T) if i not in used_t], [j for j in range(M) if j not in used_m]
