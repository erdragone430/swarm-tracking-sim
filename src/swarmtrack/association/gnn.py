import numpy as np
from scipy.optimize import linear_sum_assignment


def associate(d2, mask, big=1e6):
    """d2, mask: arrays (T, M). Returns (pairs, free_tracks, free_measurements)."""
    T, M = d2.shape
    cost = np.where(mask, d2, big)
    rows, cols = linear_sum_assignment(cost)

    pairs = [(i, j) for i, j in zip(rows, cols, strict=True) if mask[i, j]]
    used_t = {i for i, _ in pairs}
    used_m = {j for _, j in pairs}
    free_tracks = [i for i in range(T) if i not in used_t]
    free_meas = [j for j in range(M) if j not in used_m]
    return pairs, free_tracks, free_meas
