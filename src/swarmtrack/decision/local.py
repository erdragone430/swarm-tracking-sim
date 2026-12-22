"""Beam assignment under partial information (T16 variant b; docs/notes/gnn_assignment.md).

Each drone decides its own beam knowing only the gain rows of the drones within
communication range (one exchange per step, no iteration). Drones may then pick the
same track; a duplicate look adds no value here (a simplification: a second look does
add a little information).
"""

import numpy as np

from swarmtrack.decision.assignment import hungarian


def neighbourhoods(X, comm_range):
    """For each slot, the sorted indices of the slots within ``comm_range`` (itself included)."""
    d = np.linalg.norm(X[:, None] - X[None], axis=-1)
    return [np.flatnonzero(row <= comm_range) for row in d]


def joint_value(G, choice):
    """Total gain of per-slot choices (track index or -1); each track counts once, at the
    best gain among the slots that chose it."""
    best = {}
    for i, j in enumerate(choice):
        if j >= 0 and G[i, j] > 0:
            best[j] = max(best.get(j, 0.0), G[i, j])
    return sum(best.values())


def _own_row(pairs, me, G_sub):
    return next((j for i, j in pairs if i == me and G_sub[i, j] > 0), -1)


def local_greedy(G):
    """Each slot takes its own best track, ignoring the others."""
    return np.where(G.max(axis=1) > 0, G.argmax(axis=1), -1)


def local_hungarian(G, nbrs):
    """Each slot solves the assignment over its neighbourhood and keeps its own row."""
    out = []
    for i, N in enumerate(nbrs):
        me = int(np.flatnonzero(N == i)[0])
        out.append(_own_row(hungarian(G[N]), me, G[N]))
    return np.array(out)


def local_learned(model, G, D, nbrs):
    """As local_hungarian, but decoding the network's scores on the neighbourhood."""
    from swarmtrack.decision import learned

    out = []
    for i, N in enumerate(nbrs):
        me = int(np.flatnonzero(N == i)[0])
        S = learned.scores(model, G[N], D[N])
        out.append(_own_row(learned.decode(S, G[N]), me, G[N]))
    return np.array(out)


def local_instances(instances, comm_range):
    """Training data for imitation under partial information: one neighbourhood
    sub-problem per slot, labelled with the *global* Hungarian choices of its rows."""
    from swarmtrack.decision.learned import label

    out = []
    for G, D, X in instances:
        y = label(G)
        for N in neighbourhoods(X, comm_range):
            out.append((G[N], D[N], y[N]))
    return out
