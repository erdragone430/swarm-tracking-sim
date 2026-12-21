"""Rectangular assignment that maximizes total value: Hungarian, auction, greedy.

All take a value matrix V (n_rows, n_cols) and return a list of (row, col) pairs, at
most one per row and per column, with min(n_rows, n_cols) pairs. Callers drop pairs
whose value is not useful (e.g. zero gain). See docs/notes/auction.md.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment


def hungarian(V):
    """Optimal assignment (scipy's linear_sum_assignment, maximizing)."""
    rows, cols = linear_sum_assignment(np.asarray(V, float), maximize=True)
    return list(zip(rows.tolist(), cols.tolist(), strict=True))


def auction(V, eps=1e-3, max_iter=1_000_000):
    """Bertsekas' forward epsilon-auction; the total is within n * eps of the optimum,
    n = min(n_rows, n_cols).

    The smaller side bids (persons) for the larger side (objects). An unassigned person
    i bids for its best object j at value V[i, j] - p[j], raising p[j] by the margin over
    its second-best object plus eps, and takes j from its previous holder.
    """
    V = np.asarray(V, float)
    flip = V.shape[0] > V.shape[1]
    A = V.T if flip else V
    n, m = A.shape
    if n == 0:
        return []
    prices = np.zeros(m)
    owner = -np.ones(m, int)  # person holding each object
    holds = -np.ones(n, int)
    free = list(range(n))
    for _ in range(max_iter):
        if not free:
            break
        i = free.pop()
        values = A[i] - prices
        if m == 1:
            j, increment = 0, eps
        else:
            j1, j2 = np.argpartition(-values, 1)[:2]
            if values[j2] > values[j1]:
                j1, j2 = j2, j1
            j, increment = j1, values[j1] - values[j2] + eps
        prices[j] += increment
        if owner[j] >= 0:
            holds[owner[j]] = -1
            free.append(owner[j])
        owner[j], holds[i] = i, j
    else:
        raise RuntimeError("auction did not converge; increase eps or max_iter")
    pairs = [(i, int(holds[i])) for i in range(n)]
    return sorted((c, r) for r, c in pairs) if flip else pairs


def greedy(V):
    """Repeatedly take the largest remaining value; fast, not optimal."""
    V = np.asarray(V, float)
    order = np.dstack(np.unravel_index(np.argsort(-V, axis=None, kind="stable"), V.shape))[0]
    used_r, used_c, pairs = set(), set(), []
    for r, c in order:
        if r not in used_r and c not in used_c:
            pairs.append((int(r), int(c)))
            used_r.add(r)
            used_c.add(c)
            if len(pairs) == min(V.shape):
                break
    return sorted(pairs)
