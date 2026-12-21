"""Communication graph between swarm nodes (T14a; see docs/notes/decentralized_fusion.md)."""

import numpy as np


def comm_graph(positions, comm_range, dropout, rng):
    """Links available at one step: (N, N) symmetric bool matrix, False on the diagonal.

    Nodes i and j are linked if they are within ``comm_range`` [m] and the link survives
    an independent Bernoulli dropout with probability ``dropout`` (one draw per link and
    step). A uniform draw is made for every pair at every step, whatever the range, so
    the stream's consumption does not depend on geometry.
    """
    P = np.asarray(positions, float).reshape(-1, 3)
    n = len(P)
    u = rng.random((n, n))
    in_range = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=2) <= comm_range
    up = np.triu(in_range & (u >= dropout), k=1)
    return up | up.T


def neighbours(adjacency, i):
    return np.flatnonzero(adjacency[i]).tolist()
