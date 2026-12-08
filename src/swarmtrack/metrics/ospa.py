import numpy as np
from scipy.optimize import linear_sum_assignment


def ospa(X, Y, c=100.0, p=1):
    """X, Y: arrays (m, 3) and (n, 3) of positions."""
    m, n = len(X), len(Y)
    if m == 0 and n == 0:
        return 0.0
    if m == 0 or n == 0:
        return c
    if m > n:
        X, Y, m, n = Y, X, n, m          

    D = np.linalg.norm(X[:, None, :] - Y[None, :, :], axis=2)
    D = np.minimum(D, c) ** p
    rows, cols = linear_sum_assignment(D)
    total = D[rows, cols].sum() + c**p * (n-m)
    return (total / n) ** (1 / p)
