import numpy as np
from scipy.optimize import linear_sum_assignment


def match_truth_to_tracks(truth, tracks, d_max=100.0, big=1e6):
    """truth, tracks: dicts {id: position (3,)}. Returns {truth_id: track_id}."""
    if not truth or not tracks:
        return {}
    t_ids, k_ids = list(truth), list(tracks)
    D = np.array([[np.linalg.norm(truth[a] - tracks[b]) for b in k_ids]
                  for a in t_ids])
    cost = np.where(D < d_max, D, big)
    rows, cols = linear_sum_assignment(cost)
    return {t_ids[i]: k_ids[j] for i, j in zip(rows, cols) if D[i, j] < d_max}
