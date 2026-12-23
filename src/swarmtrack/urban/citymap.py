"""Random maps of box buildings: generation, 3-D line of sight and routes (urban pursuit).

Every building is an axis-aligned box standing on flat ground. Buildings keep at least
``street`` metres between each other and to the map edge, so the streets are connected by
construction; ``generate`` still checks it on the routing grid. A square around the centre
stays free: the drones start there.
"""

from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class MapConfig:
    density: float = 0.15  # fraction of the ground covered by buildings
    size: float = 300.0  # side of the square map [m]
    building_size: tuple = (20.0, 40.0)  # range of the side lengths [m]
    building_height: tuple = (6.0, 20.0)  # [m]
    street: float = 12.0  # minimum gap between buildings and to the map edge [m]


PRESETS = {
    "open": MapConfig(density=0.0),
    "suburb": MapConfig(),
    "city": MapConfig(density=0.24, building_size=(25.0, 45.0), building_height=(10.0, 40.0)),
}
DENSITY_TOL = 0.02  # |achieved - requested| density of an accepted map


class Grid:
    """Shortest routes on a square grid of points that keep ``clearance`` from ``boxes``."""

    def __init__(self, boxes, size, step, clearance):
        self.step, self.n = step, int(round(size / step)) + 1
        axis = np.arange(self.n) * step
        self.points = np.stack(np.meshgrid(axis, axis, indexing="ij"), -1).reshape(-1, 2)
        self.free = ~inside(self.points, boxes, clearance)
        idx = np.arange(self.n**2).reshape(self.n, self.n)
        rows, cols, cost = [], [], []
        for a, b, length in (
            (idx[:-1], idx[1:], 1.0),
            (idx[:, :-1], idx[:, 1:], 1.0),
            (idx[:-1, :-1], idx[1:, 1:], np.sqrt(2)),
            (idx[1:, :-1], idx[:-1, 1:], np.sqrt(2)),
        ):
            ok = self.free[a.ravel()] & self.free[b.ravel()]
            rows.append(a.ravel()[ok])
            cols.append(b.ravel()[ok])
            cost.append(np.full(ok.sum(), length * step))
        entries = np.concatenate(cost), (np.concatenate(rows), np.concatenate(cols))
        self.graph = coo_matrix(entries, shape=(self.n**2,) * 2).tocsr()
        # nearest free point of every grid point, so that ``node`` is a table lookup
        free = np.flatnonzero(self.free)
        self._nearest = free[cKDTree(self.points[free]).query(self.points)[1]]

    def connected(self):
        labels = connected_components(self.graph, directed=False)[1]
        return len(np.unique(labels[self.free])) == 1

    def node(self, p):
        """Free grid point next to p (..., 2 or more): of the grid point p rounds to."""
        ij = np.rint(np.asarray(p)[..., :2] / self.step).astype(int).clip(0, self.n - 1)
        return self._nearest[ij[..., 0] * self.n + ij[..., 1]]

    def routes_from(self, p):
        """(distance to every grid point, predecessors) of the shortest routes from p."""
        return dijkstra(self.graph, directed=False, indices=self.node(p), return_predecessors=True)

    def route(self, predecessors, goal):
        """Grid points from the start of ``routes_from`` to ``goal``, start excluded."""
        out, i = [], self.node(goal)
        while i >= 0:
            out.append(self.points[i])
            i = predecessors[i]
        return np.array(out[-2::-1] if len(out) > 1 else out)


@dataclass(frozen=True)
class CityMap:
    cfg: MapConfig
    seed: int
    boxes: np.ndarray = field(repr=False)  # (n, 5): x0, y0, x1, y1, height
    rejected: tuple = (0, 0)  # layouts drawn before this one: density missed, streets cut

    @property
    def density(self):
        w = self.boxes[:, 2:4] - self.boxes[:, :2]
        return float(w.prod(axis=1).sum() / self.cfg.size**2)

    @cached_property
    def streets(self):
        """Routes for the ground targets: 3 m from every building."""
        return Grid(self.boxes, self.cfg.size, step=2.0, clearance=3.0)

    def visible(self, a, b):
        """Line of sight between points a and b (..., 3), broadcast: True if no building
        crosses the open segment."""
        return ~crosses(a, b, self.boxes)


def base_side(size):
    """Side of the square around the map centre that stays free of buildings [m]."""
    return min(36.0, 0.4 * size)


def inside(p, boxes, margin=0.0):
    """True for points p (n, 2) within ``margin`` (per axis) of a box footprint."""
    p = np.atleast_2d(p)[:, None, :2]
    lo, hi = boxes[None, :, :2] - margin, boxes[None, :, 2:4] + margin
    return ((p > lo) & (p < hi)).all(-1).any(-1)


def crosses(a, b, boxes, margin=0.0):
    """True where the segment a-b passes through a box (slab method). Points are 3-D; the
    boxes, grown by ``margin`` in x and y, go from the ground to their height."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ends = np.vstack([a[..., :2].reshape(-1, 2), b[..., :2].reshape(-1, 2)])
    lo, hi = ends.min(0) - margin, ends.max(0) + margin  # only boxes near the segments matter
    boxes = boxes[(boxes[:, :2] < hi).all(1) & (boxes[:, 2:4] > lo).all(1)]
    a, b = a[..., None, :], b[..., None, :]
    lo = np.column_stack([boxes[:, :2] - margin, np.full(len(boxes), -1.0)])
    hi = np.column_stack([boxes[:, 2:4] + margin, boxes[:, 4]])
    d = b - a
    d = np.where(np.abs(d) < 1e-12, 1e-12, d)
    t0, t1 = (lo - a) / d, (hi - a) / d
    enter = np.minimum(t0, t1).max(-1)
    leave = np.maximum(t0, t1).min(-1)
    return ((np.maximum(enter, 0.0) + 1e-9) < np.minimum(leave, 1.0)).any(-1)


def generate(cfg=None, seed=0, attempts=40):
    """Random map with ``cfg.density`` of its ground built on (within DENSITY_TOL).

    The same (cfg, seed) always gives the same map. Layouts that miss the density or
    disconnect the streets are drawn again; ValueError after ``attempts`` layouts.
    """
    cfg = MapConfig() if cfg is None else cfg
    _check(cfg)
    rng = np.random.default_rng([seed, 0x0C17])  # separate from the run's streams
    best, sparse, cut = 0.0, 0, 0
    for _ in range(attempts):
        boxes = _layout(cfg, rng)
        city = CityMap(cfg, seed, boxes, (sparse, cut))
        best = max(best, city.density)
        if abs(city.density - cfg.density) > DENSITY_TOL:
            sparse += 1
        elif not city.streets.connected():
            cut += 1
        else:
            return city
    raise ValueError(
        f"density {cfg.density:g} is too high for this map: the fullest of {attempts} layouts "
        f"reached {best:.2f} with streets at least {cfg.street:g} m wide. Lower the density or "
        "change the building sizes"
    )


def _check(cfg):
    (s0, s1), (h0, h1) = cfg.building_size, cfg.building_height
    if not 0 <= cfg.density < 1:
        raise ValueError(f"density must be at least 0 and below 1, got {cfg.density:g}")
    if not (0 < s0 <= s1 and 0 < h0 <= h1):
        raise ValueError("building sizes and heights must be positive ranges, smallest first")
    if cfg.density > 0 and s0 + 2 * cfg.street > cfg.size:
        raise ValueError(f"buildings of {s0:g} m do not fit on a map of {cfg.size:g} m")


def _layout(cfg, rng, tries=300):
    """Buildings placed one by one at random free spots until the density is reached or
    ``tries`` spots in a row are taken."""
    (s0, s1), g = cfg.building_size, cfg.street
    c = cfg.size / 2
    boxes, left, failed = np.empty((0, 5)), cfg.density * cfg.size**2, 0
    while left >= s0**2 and failed < tries:
        w = rng.uniform(s0, min(s1, left / s0))
        d = rng.uniform(s0, min(s1, left / w))
        if max(w, d) + 2 * g > cfg.size:
            failed += 1
            continue
        x, y = rng.uniform(g, cfg.size - g - np.array([w, d]))
        h = rng.uniform(*cfg.building_height)
        gap = (boxes[:, 0] < x + w + g) & (boxes[:, 2] > x - g)
        gap &= (boxes[:, 1] < y + d + g) & (boxes[:, 3] > y - g)
        at_base = (
            max(abs(x + w / 2 - c) - w / 2, abs(y + d / 2 - c) - d / 2) < base_side(cfg.size) / 2
        )
        if gap.any() or at_base:
            failed += 1
            continue
        boxes, failed = np.vstack([boxes, [x, y, x + w, y + d, h]]), 0
        left -= w * d
    return boxes
