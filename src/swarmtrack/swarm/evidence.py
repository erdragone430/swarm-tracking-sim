"""Sharing evidence between tracking nodes (docs/notes/shared_evidence.md).

Track exchange alone tells a neighbour what a node tracks, not what it looked at. Two
independent, opt-in messages add that:

* look outcomes (``share_looks``): every own scan of a track, hit or miss;
* unconfirmed tracks (``share_tentative``), with the ids of the looks that hit them.

A look is identified by (node, sensor id, step). A node only ever sends its *own* looks
(nothing is relayed), and a track remembers which remote looks it has counted, so a look
that arrives twice, or through both messages, counts once.
"""

from typing import NamedTuple

import numpy as np

from swarmtrack.swarm.fusion import ci_fuse, t2ta


class Look(NamedTuple):
    """One node's look at one track. (x, P): the sender's estimate, for association."""

    node: int
    sensor: str
    step: int
    hit: bool
    pd: float
    x: np.ndarray
    P: np.ndarray

    @property
    def id(self):
        return (self.node, self.sensor, self.step)


class Evidence:
    """The evidence bookkeeping of one node: what it sends and what it has counted.

    pd: detection probability of the node's own sensor. A local miss counts 1 towards
    deletion; a remote miss at detection probability q counts ln(1 - q) / ln(1 - pd),
    the ratio of the two log-likelihoods of missing an existing target.
    """

    def __init__(self, index, tracker, pd, looks, tentative, reaccept_needs_hit=True):
        self.index, self.tracker, self.pd = index, tracker, pd
        self.share_looks, self.share_tentative = looks, tentative
        self.reaccept_needs_hit = reaccept_needs_hit
        self.outbox = []  # this step's looks
        self.refuted = {}  # (node, remote track id) -> step at which this node dropped it

    def before_scan(self):
        return [(t, t.hits, t.misses, t.status) for t in self.tracker.tracks]

    def after_scan(self, before, sensor_id, pd, period, k):
        """Record the outcome of one own scan at step k from the tracker's hit and miss
        counters. ``before`` is the value of ``before_scan`` just before the scan."""
        for t, hits, misses, status in before:
            hit, miss = t.hits > hits, t.misses > misses
            if hit and status == "tentative":
                t.own_hits.add((self.index, sensor_id, k))
            if (hit or miss) and self.share_looks:
                # an unconfirmed track is itself news: only reported if those are shared
                if status == "confirmed" or self.share_tentative:
                    x, P = t.kf.x.copy(), t.kf.P.copy()
                    self.outbox.append(Look(self.index, sensor_id, k, hit, pd, x, P))
        old = {id(t) for t, *_ in before}
        for t in self.tracker.tracks:
            if id(t) not in old:  # born now, from t.hits consecutive scans
                steps = range(k, k - period * t.hits, -period)
                t.own_hits.update((self.index, sensor_id, s) for s in steps)
        self._bury([t for t, *_ in before], k)

    def _bury(self, before, k):
        """Remember the neighbours' tracks whose local copy has just died of misses."""
        alive = {id(t) for t in self.tracker.tracks}
        for t in before:
            if id(t) not in alive:
                self.refuted.update(dict.fromkeys(t.sources, k))

    def tentative_picture(self, window):
        """{track id: (x, P, own hit look ids)} of the unconfirmed tracks hit by this
        node's own sensors within ``window`` steps."""
        return {
            t.id: (t.kf.x.copy(), t.kf.P.copy(), frozenset(t.own_hits))
            for t in self.tracker.tracks
            if t.status == "tentative" and t.since_hit < window and t.own_hits
        }

    def apply_looks(self, looks, k):
        """Count a neighbour's looks on the local tracks they associate with."""
        tracker = self.tracker
        by_id = {t.id: t for t in tracker.tracks}
        for sensor in dict.fromkeys(look.sensor for look in looks):
            batch = {i: look for i, look in enumerate(looks) if look.sensor == sensor}
            local = [(t.id, t.kf.x, t.kf.P) for t in tracker.tracks]
            pairs, _ = t2ta({i: (look.x, look.P) for i, look in batch.items()}, local)
            for i, lid in pairs:
                look, t = batch[i], by_id[lid]
                if look.hit:
                    self._count_hits(t, {look.id})
                elif look.id not in t.counted:
                    t.counted.add(look.id)
                    t.misses += _miss_weight(look.pd, self.pd)
        before = tracker.tracks
        tracker.tracks = [
            t for t in before if not t.is_dead(tracker.max_miss_t, tracker.max_miss_c)
        ]
        self._bury(before, k)

    def _count_hits(self, t, ids):
        new = ids - t.counted
        t.counted |= new
        for _ in new:
            t.register_hit(self.tracker.n_confirm)
        t.seen_hits += len(new)  # not hits of this node's own sensors

    def accept(self, j, rid, last_hit):
        """False for a track of node j that this node looked for and dropped, unless j has
        hit it again since (always True if ``reaccept_needs_hit`` is off)."""
        if not self.reaccept_needs_hit:
            return True
        return last_hit > self.refuted.get((j, rid), -1)

    def apply_tentative(self, j, received):
        """Merge neighbour j's unconfirmed tracks. Matched: count its hits and, if the
        local track is unconfirmed too, fuse the states (CI). Unmatched: import as an
        *unconfirmed* track, so that this node's beams can look at it.
        Returns [(remote id, local id)]."""
        tracker = self.tracker
        local = [(t.id, t.kf.x, t.kf.P) for t in tracker.tracks]
        pairs, unmatched = t2ta({r: v[:2] for r, v in received.items()}, local)
        by_id = {t.id: t for t in tracker.tracks}
        for rid, lid in pairs:
            t, (x, P, ids) = by_id[lid], received[rid]
            if t.status == "tentative":  # never let an unconfirmed track move a confirmed one
                t.kf.x, t.kf.P, _ = ci_fuse(t.kf.x, t.kf.P, x, P)
                t.fused_now = True
            self._count_hits(t, ids)
            t.sources.add((j, rid))
        for rid in unmatched:
            x, P, ids = received[rid]
            if not self.accept(j, rid, max(s for _, _, s in ids)):
                continue
            t = tracker.import_track(x.copy(), P.copy())
            t.status, t.hits, t.counted = "tentative", 0, set()
            t.seen_hits, t.since_hit, t.fused_now = 0, 10**9, True
            self._count_hits(t, ids)
            t.sources.add((j, rid))
            pairs.append((rid, t.id))
        return pairs


def _miss_weight(pd, own_pd):
    pd, own_pd = min(pd, 0.999), min(own_pd, 0.999)
    return float(np.log1p(-pd) / np.log1p(-own_pd))
