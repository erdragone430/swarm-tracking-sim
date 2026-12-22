"""Urban pursuit: camera drones follow ground targets between buildings.

One step (0.1 s): the drones fly, every camera takes a frame, the trackers update, the
team picture (one estimate per target) is refreshed, and every few steps the targets are
assigned to drones and each drone picks where to go. All decisions use the team picture;
true positions only generate the detections and the metrics. What the drones know besides
their detections: the building map, their own position, the number of targets and a noisy
cue of each target's initial position.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from swarmtrack.control.drone import Drone, saturate, track_velocity
from swarmtrack.core.rng import named_stream
from swarmtrack.estimation.ekf import ExtendedKalmanFilter
from swarmtrack.estimation.models import cv_F, cv_Q
from swarmtrack.metrics.matching import match_truth_to_tracks
from swarmtrack.metrics.ospa import ospa
from swarmtrack.metrics.tracking_metrics import id_switches
from swarmtrack.sensing.scan import generate_scan
from swarmtrack.tracking.tracker import Tracker
from swarmtrack.urban.citymap import Grid, MapConfig, crosses, generate, inside
from swarmtrack.world.targets import TargetTruth

# (one-to-one assignment, line-of-sight planning, shared detections)
METHODS = {
    "nearest": (False, False, False),
    "one_to_one": (True, False, False),
    "sight": (True, True, False),
    "sharing": (True, True, True),
}


@dataclass(frozen=True)
class PursuitConfig:
    map: MapConfig = field(default_factory=MapConfig)
    n_drones: int = 5
    n_targets: int = 5
    n_steps: int = 450
    dt: float = 0.1
    method: str = "sharing"
    target_speed: tuple = (1.5, 3.0)
    # drones
    v_max: float = 10.0
    a_max: float = 8.0
    altitude: float = 15.0
    clearance: float = 1.5  # planned distance from buildings [m]
    drone_gap: float = 3.0  # distance kept between drones [m]
    standoff: float = 12.0  # horizontal distance to the followed target [m]
    # cameras: all-round, limited range, bearing noise
    cam_range: float = 40.0  # [m], slant
    sigma_ang: float = 0.0087  # 0.5 deg
    pd: float = 0.9
    false_rate: float = 0.1  # false detections per frame
    # tracking
    cue_sigma: float = 2.0  # noise of the initial position cue [m]
    q: float = 10.0  # white-acceleration variance per step [m^2/s^4]
    tau_v: float = 8.0  # the velocity estimate decays over this time without detections [s]
    n_confirm: int = 5
    max_miss: int = 15
    hold: int = 5  # steps without a detection after which a target counts as hidden
    # decisions
    assign_every: int = 10
    plan_every: int = 3
    switch_cost: float = 8.0  # extra travel that must be saved to change a pair [m]
    cutoff: float = 5.0  # an estimate further than this from the target is wrong (OSPA c)


class GroundCamera:
    """Camera on a drone. A detection's bearing is intersected with the ground, so the
    tracker works on ground positions (x, y); the bearing noise becomes ``R_at(x)``."""

    dim_z, angle_idx = 2, ()

    def __init__(self, drone_id, cfg, city):
        self.id, self.cfg, self.city, self.pd = drone_id, cfg, city, cfg.pd
        self.position = np.zeros(3)

    def in_fov(self, x):
        p = np.array([x[0], x[1], 0.0])
        near = np.linalg.norm(p - self.position) <= self.cfg.cam_range
        return bool(near and self.city.visible(self.position, p))

    def h(self, x):
        return x[:2]

    def jacobian(self, x):
        return np.eye(2, 6)

    def R_at(self, x):
        """Ground covariance of a bearing error: sigma * s across the line of sight and
        sigma * s^2 / altitude along it (s: slant range)."""
        r = np.asarray(x[:2], float) - self.position[:2]
        s2, z = r @ r + self.position[2] ** 2, self.position[2]
        out = self.cfg.sigma_ang**2 * s2 * np.eye(2)
        return out + self.cfg.sigma_ang**2 * s2 / z**2 * np.outer(r, r)

    def measure(self, x, rng):
        u = np.array([x[0], x[1], 0.0]) - self.position
        u /= np.linalg.norm(u)
        u = u + self.cfg.sigma_ang * rng.standard_normal(3)
        u[2] = min(u[2], -0.05)  # a ray above the horizon never meets the ground
        return self.position[:2] + u[:2] * (self.position[2] / -u[2])

    def clutter(self, rng):
        """False detections, uniform over the ground in range that the camera can see."""
        n = rng.poisson(self.cfg.false_rate)
        r = np.sqrt(max(self.cfg.cam_range**2 - self.position[2] ** 2, 0.0) * rng.random(n))
        a = 2 * np.pi * rng.random(n)
        p = self.position[:2] + np.column_stack([r * np.cos(a), r * np.sin(a)])
        return [q for q in p if self.in_fov(q)]


class GroundFilter(ExtendedKalmanFilter):
    """Kalman filter whose measurement noise depends on where the target is estimated."""

    def gain(self, sensor):
        H, R = np.eye(2, 6), sensor.R_at(self.x)
        S = H @ self.P @ H.T + R
        return sensor.h(self.x), S, self.P @ H.T @ np.linalg.inv(S)

    def update(self, z, sensor):
        z_pred, S, K = self.gain(sensor)
        self.x = self.x + K @ (z - z_pred)
        A = np.eye(6) - K @ np.eye(2, 6)
        self.P = A @ self.P @ A.T + K @ sensor.R_at(self.x) @ K.T
        return z - z_pred, S

    def predict_measurement(self, sensor):
        z_pred, S, _ = self.gain(sensor)
        return z_pred, S


class Births:
    """A free detection starts a tentative track at its position with unknown velocity."""

    def step(self, Z, sensor):
        out = []
        for z in Z:
            P = np.diag([0.0, 0.0, 0.0, 4.0, 4.0, 0.0])
            P[:2, :2] = sensor.R_at(z)
            out.append((np.array([z[0], z[1], 0.0, 0.0, 0.0, 0.0]), P))
        return out


def motion(cfg):
    """dt -> (F, Q) on the ground (no vertical motion). The velocity decays with tau_v, so
    without detections the speed stays plausible and the position error grows steadily."""

    def model(dt):
        F, Q = cv_F(dt), cv_Q(dt, cfg.q)
        F[3:, 3:] *= np.exp(-dt / cfg.tau_v)
        Q[[2, 5]] = 0.0
        Q[:, [2, 5]] = 0.0
        return F, Q

    return model


class Estimate:
    """The team's estimate of one target, fed by a tracker's track while it is seen."""

    def __init__(self, xy, sigma):
        self.x = np.array([*xy, 0.0, 0.0, 0.0, 0.0])
        self.P = np.diag([sigma**2, sigma**2, 0.0, 4.0, 4.0, 0.0])
        self.link = None  # (tracker index, track)
        self.last_seen = 0  # step of the last detection (the cue counts as one)

    @property
    def spread(self):
        """Position standard deviation [m]."""
        return float(np.sqrt(np.trace(self.P[:2, :2]) / 2))


def assign(cost, spread, previous, switch_cost):
    """One-to-one assignment, or as even as possible. Returns {drone: [targets]}.

    cost (drones, targets): travel distance. With fewer drones than targets each drone
    has several slots; a slot of level l costs l * big, so no drone gets a second target
    while another has none. Changing a pair costs ``switch_cost``. Spare drones support
    the targets with the largest ``spread`` [m], one each; a target that already has a
    second drone keeps it unless another is at least 1 m less certain.
    """
    n, m = cost.shape
    out = {i: [] for i in range(n)}
    if m == 0:
        return out
    keep = np.array([[j in previous.get(i, ()) for j in range(m)] for i in range(n)])
    c = cost + switch_cost * ~keep
    big = 10.0 * (c.max() + 1.0) * m
    levels = -(-m // n)
    slots = np.vstack([c + level * big for level in range(levels)])
    for s, j in zip(*linear_sum_assignment(slots), strict=True):
        out[int(s) % n].append(int(j))
    out = {i: sorted(js) for i, js in out.items()}
    spare = [i for i in range(n) if not out[i]]
    before = [j for js in previous.values() for j in js]
    need = np.array([s + (before.count(j) > 1) for j, s in enumerate(spread)])
    while spare:
        targets = np.argsort(-need, kind="stable")[: len(spare)]
        for a, b in zip(*linear_sum_assignment(c[np.ix_(spare, targets)]), strict=True):
            out[spare[a]].append(int(targets[b]))
        spare = [i for i in spare if not out[i]]
    return out


def nearest(cost, previous, switch_cost):
    """No coordination: every drone goes for its own nearest target."""
    keep = np.array([[j in previous.get(i, ()) for j in range(cost.shape[1])] for i in previous])
    c = cost + (switch_cost * ~keep if len(keep) else 0.0)
    return {i: [int(j)] for i, j in enumerate(c.argmin(axis=1))}


def safe_velocity(v, p, v_now, boxes, others, a_max, wall_gap=1.0, drone_gap=3.0):
    """Limit the velocity v (3,) so that the drone at p can always stop before a wall or
    another drone: the speed towards an obstacle at free distance d is at most
    sqrt(2 a d), with half of the available braking. d leaves out what the drone, now
    flying at v_now, covers in a reaction time of 0.3 s."""
    v = v.copy()
    a = 0.5 * a_max
    obstacles = []
    if len(boxes):
        nearest_point = np.clip(p[:2], boxes[:, :2], boxes[:, 2:4])
        away = p[:2] - nearest_point
        dist = np.linalg.norm(away, axis=1)
        for d, u in zip(dist, away, strict=True):
            if d > 1e-9:
                obstacles.append((d - wall_gap, u / d))
    for q in others:
        away = p[:2] - q[:2]
        d = np.linalg.norm(away)
        if d > 1e-9:  # both drones brake, so each may use half of the free distance
            obstacles.append(((d - drone_gap) / 2, away / d))
    for _ in range(3):  # a correction for one obstacle may violate another
        for free, u in obstacles:
            free = free - 0.3 * max(0.0, -(v_now[:2] @ u))
            limit = -np.sqrt(2 * a * free) if free > 0 else min(1.0, -2.0 * free)
            speed = v[:2] @ u
            if speed < limit:
                v[:2] += (limit - speed) * u
    return v


class Planner:
    """Where each drone should go: a standoff position and the route to it."""

    ANGLES = 2 * np.pi * np.arange(12) / 12
    DRAWS = np.random.default_rng(0).standard_normal((8, 2))  # fixed, so plans are smooth

    def __init__(self, cfg, city):
        self.cfg, self.city = cfg, city
        # buildings that reach the flight altitude are obstacles; lower ones are overflown
        self.tall = city.boxes[city.boxes[:, 4] > cfg.altitude - 3.0]
        self.air = Grid(self.tall, cfg.map.size, step=2.0, clearance=cfg.clearance)
        self.routes = {}

    def update_routes(self, drones):
        self.routes = {i: self.air.routes_from(d.p) for i, d in enumerate(drones)}

    def travel(self, i, points):
        dist = self.routes[i][0]
        d = dist[self.air.node(np.asarray(points))]
        return np.where(np.isfinite(d), d, 1e4)

    def simple_goal(self, i, drone, estimates):
        """Stand off from the least certain target along the line to it, sight ignored."""
        e = max(estimates, key=lambda e: e.spread)
        away = drone.p[:2] - e.x[:2]
        d = np.linalg.norm(away)
        away = away / d if d > 1e-6 else np.array([1.0, 0.0])
        return e.x[:2] + self.cfg.standoff * away

    def hypotheses(self, e):
        """Points on the streets where the target may be over the next 1.5 s."""
        L = np.linalg.cholesky(e.P[:2, :2] + 1e-6 * np.eye(2))
        pts = np.vstack([e.x[:2] + t * e.x[3:5] + self.DRAWS @ L.T for t in (0.0, 0.7, 1.5)])
        ok = ~inside(pts, self.city.boxes) & ((pts >= 0) & (pts <= self.cfg.map.size)).all(1)
        return pts[ok] if ok.any() else e.x[None, :2]

    def sight_goal(self, i, drone, estimates, hidden, eyes, other_goals):
        """Best candidate position by expected visibility of the drone's targets."""
        cfg = self.cfg
        cand = [drone.p[:2]]
        for e in estimates:
            ahead = e.x[:2] + 0.7 * e.x[3:5]
            for r in (0.6 * cfg.standoff, cfg.standoff, 1.5 * cfg.standoff):
                cand += [ahead + r * np.array([np.cos(a), np.sin(a)]) for a in self.ANGLES]
        cand = np.clip(np.array(cand), 0.0, cfg.map.size)
        keep = ~inside(cand, self.tall, cfg.clearance)
        keep[0] = True
        cand = cand[keep]
        eye = np.column_stack([cand, np.full(len(cand), cfg.altitude)])
        score = -0.012 * self.travel(i, cand)
        for q in other_goals:
            score -= 0.5 * (np.linalg.norm(cand - q[:2], axis=1) < 2 * cfg.drone_gap)
        for e, lost in zip(estimates, hidden, strict=True):
            pts = np.column_stack([h := self.hypotheses(e), np.zeros(len(h))])
            w = np.ones(len(pts))
            if lost:  # looking where the team already sees nothing is of little use
                seen = [
                    self.city.visible(p, pts) & (np.linalg.norm(pts - p, axis=1) <= cfg.cam_range)
                    for p in eyes
                ]
                w = np.where(np.any(seen, axis=0), 0.1, 1.0)
            sees = self.city.visible(eye[:, None], pts[None])
            dist = np.linalg.norm(eye[:, None] - pts[None], axis=2)
            sees &= dist <= 0.9 * cfg.cam_range
            urgency = 1.0 + min(e.spread, 6.0) / 3.0 if len(estimates) > 1 else 1.0
            score += urgency * (sees @ w) / w.sum()
            off = np.linalg.norm(cand - e.x[:2], axis=1)
            score -= 0.01 * np.abs(off - cfg.standoff) / len(estimates)
        return cand[score.argmax()]

    def velocity(self, i, drone, goal):
        """Desired velocity along the route to ``goal``, cutting corners when clear."""
        way = np.vstack([self.air.route(self.routes[i][1], goal), goal])
        if inside(goal, self.tall, self.cfg.clearance)[0]:
            way = way[:-1]
        a = np.array([*drone.p[:2], 0.0])
        clear = ~crosses(a, np.column_stack([way, np.zeros(len(way))]), self.tall, 1.2)
        target = way[np.flatnonzero(clear)[-1]] if clear.any() else way[0]
        left = target - drone.p[:2]
        v = np.append(1.2 * left, 1.0 * (self.cfg.altitude - drone.p[2]))
        return saturate(v, self.cfg.v_max)


def target_routes(cfg, city, rng):
    """True trajectories: each target walks at its own constant speed along shortest street
    routes between random points of the map."""
    grid, out = city.streets, []
    free = grid.points[grid.free]
    free = free[((free > 2) & (free < cfg.map.size - 2)).all(1)]
    starts = []
    for i in range(cfg.n_targets):
        gaps = [np.linalg.norm(free - s, axis=1) for s in starts]
        far = free[np.min(gaps, axis=0) > 12] if starts else free  # starts spread out
        far = far if len(far) else free
        start = far[rng.integers(len(far))]
        starts.append(start)
        speed = rng.uniform(*cfg.target_speed)
        path, need = [start], speed * cfg.dt * cfg.n_steps + 1.0
        length = 0.0
        while length < need:
            goal = free[rng.integers(len(free))]
            if np.linalg.norm(goal - path[-1]) < 0.3 * cfg.map.size:
                continue
            leg = _shorten(grid.route(grid.routes_from(path[-1])[1], goal), path[-1], city)
            for p in leg:
                length += np.linalg.norm(p - path[-1])
                path.append(p)
        path = np.array(path)
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
        at = speed * cfg.dt * np.arange(cfg.n_steps + 1)
        xy = np.column_stack([np.interp(at, s, path[:, c]) for c in (0, 1)])
        v = np.gradient(xy, cfg.dt, axis=0)
        zero = np.zeros(len(xy))
        out.append(TargetTruth(i, 0, np.column_stack([xy, zero, v, zero])))
    return out


def _shorten(route, start, city):
    """Drop the grid points that can be skipped in a straight line 0.9 m from any wall."""
    pts, out, i = np.vstack([start, route]), [], 0
    flat = np.column_stack([pts, np.zeros(len(pts))])
    while i < len(pts) - 1:
        ok = np.flatnonzero(~crosses(flat[i], flat[i + 1 :], city.boxes, 0.9))
        i += 1 + (int(ok[-1]) if len(ok) else 0)
        out.append(pts[i])
    return out


def simulate(cfg, map_seed=0, seed=0, city=None, progress=None):
    """One run. ``map_seed`` draws the buildings; ``seed`` the targets, cues and noise.
    Returns (metrics, history, city); history has one dict per step for the animation."""
    if 4.0 * (cfg.n_drones - 1) + 2 > cfg.map.size:
        raise ValueError(f"{cfg.n_drones} drones do not fit on a base {cfg.map.size:g} m wide")
    city = generate(cfg.map, map_seed) if city is None else city
    one_to_one, planning, sharing = METHODS[cfg.method]
    ss = np.random.SeedSequence(seed)
    targets = target_routes(cfg, city, named_stream(ss, "truth"))
    rng = [named_stream(ss, f"camera:{i}") for i in range(cfg.n_drones)]
    clutter = [named_stream(ss, f"clutter:{i}") for i in range(cfg.n_drones)]
    cue = named_stream(ss, "cue")
    est = [
        Estimate(t.states[0, :2] + cue.normal(0, cfg.cue_sigma, 2), cfg.cue_sigma) for t in targets
    ]
    base = cfg.map.size / 2 + 4.0 * (np.arange(cfg.n_drones) - (cfg.n_drones - 1) / 2)
    drones = [Drone((x, 1.0, cfg.altitude), v_max=cfg.v_max, a_max=cfg.a_max) for x in base]
    cams = [GroundCamera(i, cfg, city) for i in range(cfg.n_drones)]
    planner, model = Planner(cfg, city), motion(cfg)
    trackers = [
        Tracker(
            cams[0],
            None,
            None,
            GroundFilter,
            9.21,
            None,
            cfg.n_confirm,
            3,
            cfg.max_miss,
            Births(),
            motion=model,
        )
        for _ in range(1 if sharing else cfg.n_drones)
    ]
    F, Q = model(cfg.dt)
    pairs, goals = {i: [] for i in range(cfg.n_drones)}, [d.p[:2].copy() for d in drones]
    log = _Log(cfg, city)
    for k in range(cfg.n_steps + 1):
        if k:
            _fly(cfg, planner, drones, goals)
        for i, cam in enumerate(cams):
            cam.position = drones[i].p.copy()
            Z, _ = generate_scan(cam, targets, k, rng[i], clutter[i])
            tracker = trackers[0 if sharing else i]
            hits = {t.id: t.hits for t in tracker.tracks}
            tracker.step(Z, sensor=cam, t=k * cfg.dt)
            for t in tracker.tracks:
                if t.hits != hits.get(t.id):
                    t.last_hit = k
        for tracker in trackers:
            tracker.tracks = [t for t in tracker.tracks if k - t.last_hit <= cfg.hold]
        _refresh(cfg, city, est, trackers, pairs, sharing, F, Q, k)
        if k % cfg.plan_every == 0:
            planner.update_routes(drones)
        if k % cfg.assign_every == 0:
            cost = np.array([planner.travel(i, [e.x[:2] for e in est]) for i in range(len(drones))])
            if one_to_one:
                pairs = assign(cost, [e.spread for e in est], pairs, cfg.switch_cost)
            else:
                pairs = nearest(cost, pairs if k else {}, cfg.switch_cost)
        if k % cfg.plan_every == 0:
            for i, d in enumerate(drones):
                mine = [est[j] for j in pairs[i]]
                if planning:
                    hidden = [k - e.last_seen > cfg.hold for e in mine]
                    eyes = [q.p for q in drones] if sharing else [d.p]
                    others = goals[:i] + goals[i + 1 :]
                    goals[i] = planner.sight_goal(i, d, mine, hidden, eyes, others)
                else:
                    goals[i] = planner.simple_goal(i, d, mine)
        log.add(k, targets, drones, est, pairs, cams)
        if progress is not None:
            progress(k, cfg.n_steps + 1)
    return log.metrics(), log.history, city


def _fly(cfg, planner, drones, goals):
    want = [planner.velocity(i, d, goals[i]) for i, d in enumerate(drones)]
    places = [d.p.copy() for d in drones]
    for i, d in enumerate(drones):
        others = places[:i] + places[i + 1 :]
        v = safe_velocity(
            want[i], d.p, d.v, planner.tall, others, cfg.a_max, drone_gap=cfg.drone_gap
        )
        d.step(track_velocity(d, v, k_v=6.0), cfg.dt)


def _refresh(cfg, city, est, trackers, pairs, sharing, F, Q, k):
    """Update the team picture. An estimate follows its track; without one it coasts along
    the streets until a confirmed track appears that the target could have reached."""
    chasers = {j: [i for i, js in pairs.items() if j in js] for j in range(len(est))}
    for j, e in enumerate(est):
        if e.link is not None:
            n, t = e.link
            if t in trackers[n].tracks and (sharing or n in chasers[j]):
                e.x, e.P, e.last_seen = t.kf.x.copy(), t.kf.P.copy(), t.last_hit
                continue
            e.link = None
        e.x, e.P = F @ e.x, F @ e.P @ F.T + Q
        _keep_on_street(e, city)
    taken = [e.link[1] for e in est if e.link is not None]
    free = [
        (n, t)
        for n, tracker in enumerate(trackers)
        for t in tracker.confirmed()
        if not any(t is u or np.linalg.norm(t.kf.x[:2] - u.kf.x[:2]) < 1.5 for u in taken)
    ]
    lost = [j for j, e in enumerate(est) if e.link is None]
    if not free or not lost:
        return
    cost = np.full((len(lost), len(free)), 1e6)
    for a, j in enumerate(lost):
        e = est[j]
        reach = 3 * cfg.cue_sigma + 1.2 * cfg.target_speed[1] * (k - e.last_seen) * cfg.dt
        for b, (n, t) in enumerate(free):
            d = np.linalg.norm(t.kf.x[:2] - e.x[:2])
            if d < reach and (sharing or n in chasers[j]):
                cost[a, b] = d
    for a, b in zip(*linear_sum_assignment(cost), strict=True):
        if cost[a, b] < 1e6:
            e, (n, t) = est[lost[a]], free[b]
            e.link = free[b]
            e.x, e.P, e.last_seen = t.kf.x.copy(), t.kf.P.copy(), t.last_hit


def _keep_on_street(e, city):
    """A coasting estimate that runs into a building slides along its wall."""
    b = city.boxes
    hit = np.flatnonzero(
        (b[:, 0] < e.x[0]) & (e.x[0] < b[:, 2]) & (b[:, 1] < e.x[1]) & (e.x[1] < b[:, 3])
    )
    if len(hit):
        x0, y0, x1, y1, _ = b[hit[0]]
        out = [e.x[0] - x0, x1 - e.x[0], e.x[1] - y0, y1 - e.x[1]]
        side = int(np.argmin(out))
        axis = 0 if side < 2 else 1
        e.x[axis] = [x0, x1, y0, y1][side] + (-0.5 if side % 2 == 0 else 0.5)
        e.x[3 + axis] = 0.0
    e.x[:2] = np.clip(e.x[:2], 0.0, city.cfg.size)


class _Log:
    """Truth-based bookkeeping: metrics and the frames of the animation."""

    def __init__(self, cfg, city):
        self.cfg, self.city, self.history = cfg, city, []
        self.collisions, self.min_gap, self.min_wall = 0, np.inf, np.inf

    def add(self, k, targets, drones, est, pairs, cams):
        truth = {t.id: t.state_at(k)[:3] for t in targets}
        sees = np.array([[c.in_fov(p) for p in truth.values()] for c in cams])
        x = {j: np.array([*e.x[:2], 0.0]) for j, e in enumerate(est)}
        P = np.array([d.p for d in drones])
        gaps = np.linalg.norm(P[:, None] - P[None], axis=2)[np.triu_indices(len(P), 1)]
        b = self.city.boxes[self.city.boxes[:, 4] >= P[:, 2].min() - 0.5]
        off = P[:, None, :2] - np.clip(P[:, None, :2], b[None, :, :2], b[None, :, 2:4])
        walls = np.linalg.norm(off, axis=2)
        self.min_gap = min(self.min_gap, gaps.min(initial=np.inf))
        self.min_wall = min(self.min_wall, walls.min(initial=np.inf))
        self.collisions += int((gaps < 1.0).sum() + (walls < 0.3).sum())
        self.history.append(
            {
                "k": k,
                "truth": np.array(list(truth.values())),
                "drones": P,
                "est": [(e.x.copy(), e.P.copy(), k - e.last_seen > self.cfg.hold) for e in est],
                "pairs": {i: list(js) for i, js in pairs.items()},
                "sees": sees,
                "match": match_truth_to_tracks(truth, x, d_max=self.cfg.cutoff),
                "ospa": ospa(
                    np.array(list(truth.values())), np.array(list(x.values())), c=self.cfg.cutoff
                ),
            }
        )

    def metrics(self):
        h, m = self.history, self.cfg.n_targets
        seen = np.array([f["sees"].any(axis=0) for f in h])
        tracked = np.array([[j in f["match"] for j in range(m)] for f in h])
        waits = []
        for j in range(m):  # from losing sight of a target to seeing and tracking it again
            since = None
            for k in range(1, len(h)):
                if since is None and seen[k - 1, j] and not seen[k, j]:
                    since = k
                elif since is not None and seen[k, j] and tracked[k, j]:
                    waits.append((k - since) * self.cfg.dt)
                    since = None
        return {
            "seen": float(seen.mean()),
            "tracked": float(tracked.mean()),
            "reacquire": float(np.mean(waits)) if waits else float("nan"),
            "occlusions": len(waits),
            "id_switches": id_switches([f["match"] for f in h]),
            "ospa": float(np.mean([f["ospa"] for f in h])),
            "collisions": self.collisions,
            "min_drone_gap": float(self.min_gap),
            "min_wall_gap": float(self.min_wall),
        }
