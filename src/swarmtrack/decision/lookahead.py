"""Receding-horizon beam assignment (T16 variant a; see docs/notes/gnn_assignment.md).

The one-step information gain is myopic: it does not value that a track left alone
grows uncertain. This planner looks H steps ahead on the covariances alone:

  1. candidates for this step: each slot picks one of its top-M tracks by immediate
     gain (distinct tracks per slot), plus the myopic Hungarian solution;
  2. each candidate is rolled out: covariances are predicted with the motion model and
     updated with the *expected* information pd * H^T R^-1 H of the beams; later steps
     use the greedy (myopic) assignment;
  3. the candidate with the smallest sum over steps and tracks of ln det P wins.

It costs about (candidates x H) times the myopic policy, which is the point of
learning it (the GNN amortizes it).
"""

import itertools

import numpy as np

from swarmtrack.decision.assignment import greedy, hungarian
from swarmtrack.decision.policy import info_gain


def _expected_update(P, H, R, pd):
    """Covariance after a look, with the expected information pd * H^T R^-1 H."""
    info = np.linalg.inv(P) + pd * H.T @ np.linalg.solve(R, H)
    P_new = np.linalg.inv(info)
    return (P_new + P_new.T) / 2


def gain_matrix(slots, xs, Ps):
    G = np.zeros((len(slots), len(xs)))
    for i, s in enumerate(slots):
        for j, (x, P) in enumerate(zip(xs, Ps, strict=True)):
            if s.base.in_fov(x):
                G[i, j] = info_gain(P, s.jacobian(x), s.R, s.pd)
    return G


def rollout_cost(slots, xs, Ps, first, F, Q, horizon):
    """Sum over steps and tracks of ln det P when ``first`` [(slot, track)] is applied
    now and the greedy assignment afterwards (positions predicted with F)."""
    xs, Ps = list(xs), [P.copy() for P in Ps]
    cost, pairs = 0.0, first
    for h in range(horizon):
        for i, j in pairs:
            s = slots[i]
            Ps[j] = _expected_update(Ps[j], s.jacobian(xs[j]), s.R, s.pd)
        cost += sum(np.linalg.slogdet(P)[1] for P in Ps)
        if h == horizon - 1:
            break
        xs = [F @ x for x in xs]
        Ps = [F @ P @ F.T + Q for P in Ps]
        G = gain_matrix(slots, xs, Ps)
        pairs = [(i, j) for i, j in greedy(G) if G[i, j] > 0]
    return cost


def candidates(G, top_m=4):
    """Assignments where each slot takes one of its top-M positive-gain tracks."""
    n_slots = G.shape[0]
    options = []
    for i in range(n_slots):
        order = [j for j in np.argsort(-G[i], kind="stable")[:top_m] if G[i, j] > 0]
        options.append(order + [None])  # a slot may also stay idle
    out = set()
    for combo in itertools.product(*options):
        used = [j for j in combo if j is not None]
        if len(used) == len(set(used)):
            out.add(tuple(sorted((i, j) for i, j in enumerate(combo) if j is not None)))
    hung = tuple(sorted((i, j) for i, j in hungarian(G) if G[i, j] > 0))
    out.add(hung)
    return sorted(out)


def lookahead_assign(slots, tracks, F, Q, horizon=5, top_m=4):
    """Best first-step assignment [(slot, track index)] by the H-step rollout."""
    xs = [t.kf.x for t in tracks]
    Ps = [t.kf.P for t in tracks]
    G = gain_matrix(slots, xs, Ps)
    best, best_cost = [], np.inf
    for cand in candidates(G, top_m):
        c = rollout_cost(slots, xs, Ps, list(cand), F, Q, horizon)
        if c < best_cost - 1e-12:
            best, best_cost = list(cand), c
    return best
