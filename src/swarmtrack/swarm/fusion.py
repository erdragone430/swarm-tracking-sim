"""Track-to-track association and fusion (T14b; docs/notes/covariance_intersection.md).

Two estimates of the same state from different nodes have correlated errors when they
share prior information (a common birth, earlier exchanges). Covariance intersection
(CI) stays consistent whatever that correlation is; "naive" fusion assumes independence
and double counts.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment, minimize_scalar
from scipy.stats import chi2


def _inv(P):
    return np.linalg.inv(P)


def ci_fuse(a, A, b, B, criterion="det"):
    """Covariance intersection: P^-1 = w A^-1 + (1-w) B^-1, x = P (w A^-1 a + (1-w) B^-1 b).

    w in [0, 1] minimizes det(P) or trace(P). Returns (x, P, w). Consistent (P is at
    least the true error covariance) for any cross-correlation between a and b.
    """
    Ai, Bi = _inv(A), _inv(B)

    def cost(w):
        P = _inv(w * Ai + (1 - w) * Bi)
        return np.linalg.slogdet(P)[1] if criterion == "det" else np.trace(P)

    if criterion not in ("det", "trace"):
        raise ValueError(f"unknown CI criterion {criterion!r}; expected 'det' or 'trace'")
    w = minimize_scalar(cost, bounds=(0.0, 1.0), method="bounded", options={"xatol": 1e-6}).x
    for edge in (0.0, 1.0):  # the optimum can sit on the boundary
        if cost(edge) < cost(w):
            w = edge
    P = _inv(w * Ai + (1 - w) * Bi)
    P = (P + P.T) / 2
    return P @ (w * Ai @ a + (1 - w) * Bi @ b), P, float(w)


def naive_fuse(a, A, b, B):
    """Information sum assuming independent errors: P^-1 = A^-1 + B^-1. Overconfident
    when the errors are correlated (double counting)."""
    Ai, Bi = _inv(A), _inv(B)
    P = _inv(Ai + Bi)
    P = (P + P.T) / 2
    return P @ (Ai @ a + Bi @ b), P


def t2ta(received, local, gamma=None):
    """Track-to-track association: Hungarian on d^2 = (xa-xb)^T (Pa+Pb)^-1 (xa-xb).

    received: {remote id: (x, P)}; local: list of (local id, x, P). The cross-covariance
    is ignored (unknown), which makes the gate slightly too narrow when it is positive.
    Pairs with d^2 >= gamma (default chi2_0.99 of the state dimension) are not matched.
    Returns (pairs [(remote id, local id)], unmatched remote ids).
    """
    r_ids = list(received)
    if not r_ids:
        return [], []
    if not local:
        return [], r_ids
    n = len(next(iter(received.values()))[0])
    gamma = chi2.ppf(0.99, n) if gamma is None else gamma
    D = np.full((len(r_ids), len(local)), np.inf)
    for i, rid in enumerate(r_ids):
        x, P = received[rid]
        for j, (_, y, Q) in enumerate(local):
            d = x - y
            D[i, j] = d @ np.linalg.solve(P + Q, d)
    cost = np.where(D < gamma, D, 1e9)
    rows, cols = linear_sum_assignment(cost)
    pairs = [(r_ids[i], local[j][0]) for i, j in zip(rows, cols, strict=True) if D[i, j] < gamma]
    matched = {p[0] for p in pairs}
    return pairs, [rid for rid in r_ids if rid not in matched]


class GlobalIds:
    """Global track identities across nodes: union-find over (node, local id) keys.

    Every association merges the two keys; ``of(key)`` returns the smallest global id
    in its group, so ids are stable once assigned.
    """

    def __init__(self):
        self.parent, self.gid, self.next = {}, {}, 0

    def _find(self, k):
        if k not in self.parent:
            self.parent[k], self.gid[k] = k, self.next
            self.next += 1
        while self.parent[k] != k:
            self.parent[k] = self.parent[self.parent[k]]
            k = self.parent[k]
        return k

    def link(self, a, b):
        ra, rb = self._find(a), self._find(b)
        if ra != rb:
            if self.gid[rb] < self.gid[ra]:
                ra, rb = rb, ra
            self.parent[rb] = ra

    def of(self, key):
        return self.gid[self._find(key)]


def fuse_into(tracker, received, method="ci", criterion="det", gamma=None):
    """Fuse one neighbour's tracks into ``tracker`` and import the ones it lacks.

    Associated local tracks (confirmed or tentative) get the fused estimate written
    back into their filter (and are confirmed); unmatched received tracks become new
    confirmed local tracks marked ``imported``. Returns (pairs, imported) as
    [(remote id, local id)] and [(remote id, new local id)]; the fused/imported tracks
    get ``fused_now = True``.
    """
    local = [(t.id, t.kf.x, t.kf.P) for t in tracker.tracks]
    pairs, unmatched = t2ta(received, local, gamma)
    by_id = {t.id: t for t in tracker.tracks}
    for rid, lid in pairs:
        t = by_id[lid]
        (x, P), (y, Q) = (t.kf.x, t.kf.P), received[rid]
        if method == "ci":
            t.kf.x, t.kf.P, _ = ci_fuse(x, P, y, Q, criterion)
        elif method == "naive":
            t.kf.x, t.kf.P = naive_fuse(x, P, y, Q)
        else:
            raise ValueError(f"unknown fusion {method!r}; expected 'ci' or 'naive'")
        t.status, t.fused_now = "confirmed", True
    imported = []
    for rid in unmatched:
        x, P = received[rid]
        t = tracker.import_track(x.copy(), P.copy())
        t.fused_now = True
        t.seen_hits, t.since_hit = t.hits, 10**9  # no local evidence yet: never forwarded
        imported.append((rid, t.id))
    return pairs, imported
