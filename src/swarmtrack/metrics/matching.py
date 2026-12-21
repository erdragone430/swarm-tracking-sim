import numpy as np
from scipy.optimize import linear_sum_assignment


def match_truth_to_tracks(truth, tracks, d_max=100.0, big=1e6, fast=False):
    """truth, tracks: dicts {id: position (3,)}. Returns {truth_id: track_id}.

    fast: vectorized distances (equal to the loop up to rounding); the loop is the
    reference and keeps earlier results bitwise reproducible.
    """
    if not truth or not tracks:
        return {}
    t_ids, k_ids = list(truth), list(tracks)
    if fast:
        A = np.array([truth[a] for a in t_ids])
        B = np.array([tracks[b] for b in k_ids])
        D = np.linalg.norm(A[:, None, :] - B[None, :, :], axis=2)
    else:
        D = np.array([[np.linalg.norm(truth[a] - tracks[b]) for b in k_ids] for a in t_ids])
    cost = np.where(D < d_max, D, big)
    rows, cols = linear_sum_assignment(cost)
    return {t_ids[i]: k_ids[j] for i, j in zip(rows, cols, strict=True) if D[i, j] < d_max}
