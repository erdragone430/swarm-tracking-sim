"""Pointing policies for steerable sensors (T12b; see docs/notes/sensor_management.md).

Every scan step, each steerable sensor that scans offers ``capacity`` beam slots. A
policy maps slots to tracks (at most one slot per track) and points each used slot at
its track's predicted position. Information-based policies maximize the expected
information gain; the baselines ignore it.
"""

import numpy as np

from swarmtrack.decision.assignment import auction, greedy, hungarian

POLICIES = ("hungarian", "auction", "greedy", "random", "nearest", "round_robin")


def info_gain(P, H, R, pd=1.0):
    """Expected information gain of one measurement, pd * (ln det P- - ln det P+) [nats].

    By the matrix determinant lemma, det P- / det P+ = det S / det R with
    S = H P- H^T + R, so the gain is pd * (ln det S - ln det R) >= 0.
    """
    S = H @ P @ H.T + R
    return pd * (np.linalg.slogdet(S)[1] - np.linalg.slogdet(R)[1])


class Policy:
    """name: one of POLICIES. rng: drives "random". eps: auction epsilon."""

    def __init__(self, name, rng=None, eps=1e-3):
        if name not in POLICIES:
            raise ValueError(f"unknown policy {name!r}; expected one of {POLICIES}")
        self.name, self.rng, self.eps = name, rng, eps
        self.last_id = -1  # round robin: id of the last track served

    def gains(self, slots, tracks):
        """(n_slots, n_tracks) expected information gain; 0 outside the base FOV."""
        G = np.zeros((len(slots), len(tracks)))
        for j, t in enumerate(tracks):
            for i, s in enumerate(slots):
                if s.base.in_fov(t.kf.x):
                    G[i, j] = info_gain(t.kf.P, s.jacobian(t.kf.x), s.R, s.pd)
        return G

    def choose(self, slots, tracks):
        """slots: list of steerable sensors, one entry per beam. Returns (slot, track) pairs."""
        if not slots or not tracks:
            return []
        if self.name in ("hungarian", "auction", "greedy"):
            G = self.gains(slots, tracks)
            solve = {"hungarian": hungarian, "greedy": greedy}.get(self.name)
            pairs = solve(G) if solve else auction(G, self.eps)
            return [(i, j) for i, j in pairs if G[i, j] > 0]
        visible = np.array([[s.base.in_fov(t.kf.x) for t in tracks] for s in slots])
        if self.name == "random":
            order = self.rng.permutation(len(tracks))
        elif self.name == "nearest":
            d = [min(np.linalg.norm(t.kf.x[:3] - s.position) for s in slots) for t in tracks]
            order = np.argsort(d, kind="stable")
        else:  # round robin over track ids, starting after the last one served
            ids = np.array([t.id for t in tracks])
            order = np.argsort(ids, kind="stable")
            order = np.roll(order, -int(np.searchsorted(ids[order], self.last_id, side="right")))
        pairs, used = [], set()
        for j in order:  # give each track in turn to the first free slot that sees it
            free = [i for i in range(len(slots)) if i not in used and visible[i, j]]
            if free:
                pairs.append((free[0], int(j)))
                used.add(free[0])
                if self.name == "round_robin":
                    self.last_id = tracks[j].id
            if len(used) == len(slots):
                break
        return sorted(pairs)

    def point(self, sensors, tracks):
        """Aim every beam of ``sensors`` (steerable) for this scan."""
        slots = [s for s in sensors for _ in range(s.capacity)]
        chosen = {id(s): [] for s in sensors}
        for i, j in self.choose(slots, tracks):
            chosen[id(slots[i])].append(tracks[j])
        for s in sensors:
            s.assigned = chosen[id(s)]  # read by the drone planner
            s.point_at([t.kf.x[:3] for t in s.assigned])
