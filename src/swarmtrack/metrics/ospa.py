import numpy as np
from scipy.optimize import linear_sum_assignment


def ospa(X, Y, c=100.0, p=1):
    """X, Y: arrays (m, 3) and (n, 3) of positions."""
    return ospa_parts(X, Y, c, p)[0]


def ospa_parts(X, Y, c=100.0, p=1):
    """OSPA and its decomposition for p = 1: (total, {part: value}).

    X is the truth, Y the estimate. With p = 1 the total is the sum of four parts, each
    already divided by n = max(|X|, |Y|):
      loc    localization error of assigned pairs closer than c;
      cut    assigned pairs at or beyond c (a wrong track: a miss and a false track at once);
      miss   truths left unassigned (fewer tracks than targets), c each;
      false  tracks left unassigned (more tracks than targets), c each.
    For p != 1 the parts are not additive and are returned as NaN.
    """
    m, n = len(X), len(Y)
    nan = {"loc": np.nan, "cut": np.nan, "miss": np.nan, "false": np.nan}
    if m == 0 and n == 0:
        return 0.0, {"loc": 0.0, "cut": 0.0, "miss": 0.0, "false": 0.0}
    if m == 0 or n == 0:
        parts = {"loc": 0.0, "cut": 0.0, "miss": c * (m > 0), "false": c * (n > 0)}
        return c, parts if p == 1 else nan
    extra = "false" if n > m else "miss"
    if m > n:
        X, Y, m, n = Y, X, n, m

    D = np.linalg.norm(X[:, None, :] - Y[None, :, :], axis=2)
    D = np.minimum(D, c) ** p
    rows, cols = linear_sum_assignment(D)
    total = D[rows, cols].sum() + c**p * (n - m)
    out = (total / n) ** (1 / p)
    if p != 1:
        return out, nan
    d = D[rows, cols]
    parts = {"loc": d[d < c].sum() / n, "cut": c * np.sum(d >= c) / n, "miss": 0.0, "false": 0.0}
    parts[extra] = c * (n - m) / n
    return out, parts
