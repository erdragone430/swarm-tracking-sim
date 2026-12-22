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

from swarmtrack.control.drone import Drone, saturate
from swarmtrack.core.angles import wrap_angle
from swarmtrack.core.rng import named_stream
from swarmtrack.estimation.ekf import ExtendedKalmanFilter
from swarmtrack.estimation.imm import ImmConfig, make_imm_factory
from swarmtrack.estimation.models import cv_F, cv_Q
from swarmtrack.metrics.matching import match_truth_to_tracks
from swarmtrack.metrics.ospa import ospa
from swarmtrack.metrics.tracking_metrics import id_switches
from swarmtrack.sensing.scan import generate_scan
from swarmtrack.tracking.tracker import Tracker
from swarmtrack.urban.citymap import Grid, MapConfig, base_side, crosses, generate, inside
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
    n_steps: int = 900
    dt: float = 0.1
    method: str = "sharing"
    # targets
    target_speed: tuple = (5.0, 8.0)  # cruising speed, drawn per target [m/s]
    turn_accel: float = 3.0  # sideways acceleration limit in turns [m/s^2]
    brake_accel: float = 2.5  # speeding up and slowing down [m/s^2]
    start_radius: float = 80.0  # the targets start at most this far from the base [m]
    # drones
    v_max: float = 15.0
    a_max: float = 6.0  # a tilt of about 30 deg
    altitude: float = 15.0
    radius: float = 0.5  # of the body; bodies that touch are a collision [m]
    drone_gap: float = 5.0  # safety distance between drone centres [m]
    wall_gap: float = 1.5  # safety distance from a drone's centre to a wall [m]
    gap_margin: float = 1.0  # the avoidance aims at the safety distances plus this [m]
    clearance: float = 3.0  # planned distance from buildings [m]
    standoff: tuple = (10.0, 15.0)  # horizontal distance to the followed target [m]
    # cameras: limited range, bearing noise
    fov: float = 360.0  # horizontal field of view; below 360 the camera turns to its target [deg]
    cam_range: float = 40.0  # [m], slant
    sigma_ang: float = 0.0087  # 0.5 deg
    pd: float = 0.9
    false_rate: float = 0.1  # false detections per frame
    # tracking
    cue_sigma: float = 2.0  # noise of the initial position cue [m]
    q: float = 10.0  # white-acceleration variance per step [m^2/s^4]
    imm: ImmConfig | None = None  # tracks use this IMM instead of the CV model
    v_prior: float = 5.0  # std of the unknown velocity per axis [m/s]
    n_confirm: int = 5
    max_miss: int = 15
    hold: int = 5  # steps without a detection after which a target counts as hidden
    # places where a target without a track may be
    n_cloud: int = 160
    q_cloud: float = 4.0  # white-noise acceleration of the places [m^2/s^3]
    rule_out: float = 0.1  # a place in plain view is dropped with this probability per step
    # decisions
    assign_every: int = 10
    plan_every: int = 3
    keep_one: bool = False  # with fewer drones than targets: one target each, the rest ignored
    switch_cost: float = 15.0  # extra travel that must be saved to change a pair [m]
    w_travel: float = 0.01  # planning: cost per metre to fly, in units of visibility
    w_search: float = 0.003  # the same while searching for a lost target
    w_keep: float = 0.1  # planning: bonus for keeping the current side of the target
    cutoff: float = 5.0  # an estimate further than this from the target is wrong (OSPA c)

    @property
    def fly_over(self):
        """Buildings up to this height are flown over with 3 m to spare [m]."""
        return self.altitude - 3.0


class GroundCamera:
    """Camera on a drone. A detection's bearing is intersected with the ground, so the
    tracker works on ground positions (x, y); the bearing noise becomes ``R_at(x)``."""

    dim_z, angle_idx = 2, ()

    def __init__(self, drone_id, cfg, city):
        self.id, self.cfg, self.city, self.pd = drone_id, cfg, city, cfg.pd
        self.position, self.yaw = np.zeros(3), 0.0

    def sees(self, xy, yaw=None):
        """True for each ground point (n, 2) in range, in the field of view and in sight."""
        d = xy - self.position[:2]
        near = d[:, 0] ** 2 + d[:, 1] ** 2 + self.position[2] ** 2 <= self.cfg.cam_range**2
        if self.cfg.fov < 360:
            off = wrap_angle(np.arctan2(d[:, 1], d[:, 0]) - (self.yaw if yaw is None else yaw))
            near &= np.abs(off) <= np.radians(self.cfg.fov / 2)
        return near & self.city.visible(self.position, np.column_stack([xy, np.zeros(len(xy))]))

    def in_fov(self, x):
        return bool(self.sees(np.asarray(x[:2], float)[None])[0])

    def aim(self, e):
        """Turn to the estimate e; without a track, to where most of its places are in view.
        ponytail: the camera turns instantly; add a turn rate if fast swings matter."""
        if self.cfg.fov >= 360:
            return
        d = e.x[:2] - self.position[:2]
        self.yaw = float(np.arctan2(d[1], d[0]))
        if e.cloud is not None:
            turns = self.yaw + 2 * np.pi * np.arange(16) / 16
            self.yaw = max(turns, key=lambda a: self.sees(e.cloud[:, :2], a).sum())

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

    def __init__(self, v_prior):
        self.v_prior = v_prior

    def step(self, Z, sensor):
        out = []
        for z in Z:
            P = np.diag([0.0, 0.0, 0.0, self.v_prior**2, self.v_prior**2, 0.0])
            P[:2, :2] = sensor.R_at(z)
            out.append((np.array([z[0], z[1], 0.0, 0.0, 0.0, 0.0]), P))
        return out


def motion(cfg):
    """dt -> (F, Q): constant velocity on the ground (no vertical motion)."""

    def model(dt):
        F, Q = cv_F(dt), cv_Q(dt, cfg.q)
        Q[[2, 5]] = 0.0
        Q[:, [2, 5]] = 0.0
        return F, Q

    return model


class Estimate:
    """The team's estimate of one target. It copies a tracker's track while there is one.
    Otherwise it is a cloud of places where the target may be, which spread along the
    streets and are ruled out where a camera looks without finding it."""

    def __init__(self, xy, cfg, rng):
        self.x = np.array([*xy, 0.0, 0.0, 0.0, 0.0])
        s, v = cfg.cue_sigma**2, cfg.v_prior**2
        self.P = np.diag([s, s, 0.0, v, v, 0.0])
        self.cfg, self.rng = cfg, rng
        self.cloud = None  # (n, 4): x, y, vx, vy
        self.link = None  # (tracker index, track)
        self.last_seen = 0  # step of the last detection (the cue counts as one)

    @property
    def spread(self):
        """Position standard deviation [m]."""
        return float(np.sqrt(np.trace(self.P[:2, :2]) / 2))

    def follow(self, link):
        track = link[1]
        self.link, self.cloud, self.last_seen = link, None, track.last_hit
        self.x, self.P = track.kf.x.copy(), track.kf.P.copy()

    def search(self, city, cams):
        """One step without a track; ``cams`` are the cameras that looked."""
        cfg, rng, ground = self.cfg, self.rng, [0, 1, 3, 4]
        if self.cloud is None:
            P = self.P[np.ix_(ground, ground)] + 1e-9 * np.eye(4)
            self.cloud = rng.multivariate_normal(self.x[ground], P, cfg.n_cloud)
            self.link = None
        c = self.cloud
        c[:, 2:] += rng.normal(0, np.sqrt(cfg.q_cloud * cfg.dt), (len(c), 2))
        speed = np.linalg.norm(c[:, 2:], axis=1)
        c[:, 2:] *= np.minimum(1.0, cfg.target_speed[1] / np.maximum(speed, 1e-9))[:, None]
        new = c[:, :2] + cfg.dt * c[:, 2:]
        wall = inside(new, city.boxes, 1.0) | ((new < 0) | (new > cfg.map.size)).any(1)
        c[~wall, :2] = new[~wall]
        turn = rng.uniform(0, 2 * np.pi, wall.sum())  # at a wall: go another way
        c[wall, 2:] = speed[wall, None] * np.column_stack([np.cos(turn), np.sin(turn)])
        seen = np.zeros(len(c), bool)
        for cam in cams:
            seen |= cam.sees(c[:, :2])
        out = seen & (rng.random(len(c)) < cfg.rule_out)
        if out.any() and not out.all():
            c[out] = c[rng.choice(np.flatnonzero(~out), out.sum())]
        self.x[ground] = c.mean(0)
        self.P[np.ix_(ground, ground)] = np.cov(c.T)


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


def safe_velocity(v, p, v_now, boxes, others, cfg):
    """Limit the velocity v (3,) so that the drone at p can always stop in time: the speed
    towards an obstacle at free distance d is at most sqrt(2 a d), with a half of the
    available braking (the other half is for turning). d leaves out the safety distance, a
    margin, and what the drone, now flying at v_now, covers in a reaction time of 0.3 s.
    So a drone at 15 m/s starts to brake 42 m before the safety distance to a wall. Drones
    in each other's way both pass on the right."""
    v = v.copy()
    a = 0.5 * cfg.a_max
    obstacles = []
    for q in others:
        away = p[:2] - q[:2]
        d = np.linalg.norm(away)
        if d > 1e-9:  # both drones brake, so each may use half of the free distance
            obstacles.append(((d - cfg.drone_gap - cfg.gap_margin) / 2, away / d, True))
    if len(boxes):  # last in the list: walls have the last word
        away = p[:2] - np.clip(p[:2], boxes[:, :2], boxes[:, 2:4])
        dist = np.linalg.norm(away, axis=1)
        for d, u in zip(dist, away, strict=True):
            if d > 1e-9:
                obstacles.append((d - cfg.wall_gap - cfg.gap_margin, u / d, False))
    for n in range(50):  # a correction for one obstacle may violate another: until all hold
        worst = 0.0
        for free, u, is_drone in obstacles:
            free = free - 0.3 * max(0.0, -(v_now[:2] @ u))
            limit = -np.sqrt(2 * a * free) if free > 0 else min(2.0, -2.0 * free)
            excess = limit - v[:2] @ u
            worst = max(worst, excess)
            if excess > 0:
                v[:2] += excess * u
                if is_drone and n == 0:
                    v[:2] += 0.5 * excess * np.array([-u[1], u[0]])
        if worst < 1e-3:
            break
    return v


def closest_approach(p0, p1, q0, q1):
    """Smallest distance (...) between two points that move in a straight line and at
    constant speed from p0 to p1 and from q0 to q1 (..., 2) in the same time step."""
    r, d = p0 - q0, (p1 - q1) - (p0 - q0)
    t = np.clip(-(r * d).sum(-1) / np.maximum((d * d).sum(-1), 1e-12), 0.0, 1.0)
    return np.linalg.norm(r + t[..., None] * d, axis=-1)


def wall_distance(p0, p1, boxes):
    """Smallest horizontal distance (points, boxes) between the straight moves p0-p1 (n, 2)
    and the box footprints; 0 if a move touches or crosses one."""
    p0, p1 = np.atleast_2d(p0)[:, None], np.atleast_2d(p1)[:, None]
    lo, hi = boxes[:, :2], boxes[:, 2:4]
    out = np.minimum(
        np.linalg.norm(p0 - np.clip(p0, lo, hi), axis=-1),
        np.linalg.norm(p1 - np.clip(p1, lo, hi), axis=-1),
    )
    for x, y in ((0, 1), (2, 1), (0, 3), (2, 3)):  # a corner may be closest to the middle
        corner = boxes[:, [x, y]]
        out = np.minimum(out, closest_approach(p0, p1, corner, corner))
    d = p1 - p0
    d = np.where(np.abs(d) < 1e-12, 1e-12, d)
    t0, t1 = (lo - p0) / d, (hi - p0) / d
    enter, leave = np.minimum(t0, t1).max(-1), np.maximum(t0, t1).min(-1)
    return np.where(np.maximum(enter, 0.0) <= np.minimum(leave, 1.0), 0.0, out)


class Planner:
    """Where each drone should go: a position relative to a target, and the route to it."""

    ANGLES = 2 * np.pi * np.arange(16) / 16
    CIRCLE = np.column_stack([np.cos(ANGLES), np.sin(ANGLES)])
    AHEAD = np.array([0.0, 0.7, 1.5])  # [s]
    DRAWS = np.random.default_rng(0).standard_normal((8, 2))  # fixed, so plans are smooth

    def __init__(self, cfg, city):
        self.cfg, self.city = cfg, city
        self.tall = city.boxes[city.boxes[:, 4] > cfg.fly_over]  # obstacles
        self.air = Grid(self.tall, cfg.map.size, step=4.0, clearance=cfg.clearance)
        self.routes = {}

    def update_routes(self, drones):
        self.routes = {i: self.air.routes_from(d.p) for i, d in enumerate(drones)}

    def travel(self, i, points):
        dist = self.routes[i][0]
        d = dist[self.air.node(np.asarray(points))]
        return np.where(np.isfinite(d), d, 1e4)

    def simple_goal(self, drone, estimates, targets):
        """Stand off from the least certain target along the line to it, sight ignored."""
        j = max(targets, key=lambda j: estimates[j].spread)
        away = drone.p[:2] - estimates[j].x[:2]
        d = np.linalg.norm(away)
        away = away / d if d > 1e-6 else np.array([1.0, 0.0])
        return j, np.mean(self.cfg.standoff) * away

    def hypotheses(self, e):
        """(times, points, 2): where the target may be now and over the next seconds."""
        if e.cloud is not None:
            c = e.cloud[::4]
            return c[:, :2] + self.AHEAD[:, None, None] * c[:, 2:]
        L = np.linalg.cholesky(e.P[:2, :2] + 1e-6 * np.eye(2))
        ahead = np.multiply.outer(self.AHEAD, e.x[3:5])
        return e.x[:2] + ahead[:, None] + self.DRAWS @ L.T

    def sight_goal(self, i, estimates, targets, goals):
        """Best (target j, offset from it) for drone i. The drone holds the offset while the
        target moves, so an offset is scored by what a camera there would see now and over
        the next seconds. A target with a track is followed from the standoff band; a lost
        one is searched for among the places where it may be."""
        cfg = self.cfg
        lo, hi = cfg.standoff
        js, offs = [], []
        for j in targets:
            e = estimates[j]
            options = [r * self.CIRCLE for r in (lo, (lo + hi) / 2, hi)]
            if e.cloud is not None:
                options += [np.zeros((1, 2)), e.cloud[::4, :2] - e.x[:2]]
            offs += options
            js += [j] * sum(map(len, options))
        if goals[i][0] in targets:  # last, with a bonus: change sides only for a clear gain
            js.append(goals[i][0])
            offs.append(goals[i][1][None])
        js, offs = np.array(js), np.vstack(offs)
        place = np.array([e.x[:2] for e in estimates])
        speed = np.array([e.x[3:5] for e in estimates])
        fly_cost = np.array([cfg.w_travel if e.cloud is None else cfg.w_search for e in estimates])
        cand = place[js] + offs
        score = -fly_cost[js] * self.travel(i, cand)
        if goals[i][0] in targets:
            score[-1] += cfg.w_keep
        for n, (j, off) in enumerate(goals):
            if n != i and j is not None:
                close = np.linalg.norm(cand - place[j] - off, axis=1) < 2 * cfg.drone_gap
                score -= 0.5 * close
        eye = cand[:, None] + self.AHEAD[None, :, None] * speed[js][:, None]  # (cand, time, 2)
        shape = eye.shape[:2]
        flyable = ~inside(eye.reshape(-1, 2), self.tall, 1.5).reshape(shape)
        flyable &= ((eye >= 0) & (eye <= cfg.map.size)).all(-1)
        eye = np.dstack([eye, np.full(shape, cfg.altitude)])
        for j in targets:
            e = estimates[j]
            pts = self.hypotheses(e)
            ok = ~inside(pts.reshape(-1, 2), self.city.boxes).reshape(pts.shape[:2])
            ok &= ((pts >= 0) & (pts <= cfg.map.size)).all(-1)
            pts = np.dstack([pts, np.zeros(pts.shape[:2])])
            w = ok + 1e-9
            sees = np.linalg.norm(eye[:, :, None] - pts, axis=-1) <= 0.9 * cfg.cam_range
            sees &= flyable[:, :, None]
            sees &= self.city.visible(eye[:, :, None], pts)
            urgency = 1.0 + min(e.spread, 6.0) / 3.0 if len(targets) > 1 else 1.0
            score += urgency * (sees * w).sum((1, 2)) / w.sum()
        off_band = np.abs(np.linalg.norm(offs, axis=1) - (lo + hi) / 2)
        tracked = np.array([e.cloud is None for e in estimates])[js]
        score -= 0.02 * off_band * tracked  # with equal sight, the middle of the band
        best = score.argmax()
        return int(js[best]), offs[best]

    def velocity(self, i, drone, goal, moving):
        """Desired velocity to reach ``goal``, which itself moves with velocity ``moving``.
        Around buildings the drone follows the route, cutting corners when clear."""
        way = np.vstack([self.air.route(self.routes[i][1], goal), goal])
        if inside(goal, self.tall, self.cfg.clearance)[0]:
            way = way[:-1]
        a = np.array([*drone.p[:2], 0.0])
        clear = ~crosses(a, np.column_stack([way, np.zeros(len(way))]), self.tall, 2.6)
        n = np.flatnonzero(clear)[-1] if clear.any() else 0
        left = way[n] - drone.p[:2]
        d = np.linalg.norm(way[-1] - drone.p[:2])
        speed = min(1.2 * d, np.sqrt(self.cfg.a_max * d), self.cfg.v_max)  # can still brake
        v = left * speed / max(np.linalg.norm(left), 1e-9)
        if n == len(way) - 1:
            v = v + moving
        return saturate(np.append(v, self.cfg.altitude - drone.p[2]), self.cfg.v_max)


def target_routes(cfg, city, rng):
    """True trajectories. Each target starts near the base and drives along shortest street
    routes between random points of the map, at its own cruising speed except in turns."""
    grid, out, starts = city.streets, [], []
    free = grid.points[grid.free]
    free = free[((free > 5) & (free < cfg.map.size - 5)).all(1)]
    away = np.linalg.norm(free - cfg.map.size / 2, axis=1)
    near = free[(away > 0.3 * cfg.start_radius) & (away < cfg.start_radius)]
    for i in range(cfg.n_targets):
        gaps = [np.linalg.norm(near - s, axis=1) for s in starts]
        far = near[np.min(gaps, axis=0) > 30] if starts else near  # starts spread out
        far = far if len(far) else near
        start = far[rng.integers(len(far))]
        starts.append(start)
        speed = rng.uniform(*cfg.target_speed)
        path, length = [start], 0.0
        while length < speed * cfg.dt * cfg.n_steps + 2 * TURN:
            tree = grid.routes_from(path[-1])[1]
            for _ in range(20):  # prefer a goal that needs no turn on the spot
                goal = free[rng.integers(len(free))]
                if np.linalg.norm(goal - path[-1]) < 0.3 * cfg.map.size:
                    continue
                leg = _shorten(grid.route(tree, goal), path[-1], city)
                if len(path) == 1 or (leg[0] - path[-1]) @ (path[-1] - path[-2]) > 0:
                    break
            else:
                leg = _shorten(grid.route(tree, goal), path[-1], city)
            for p in leg:
                length += np.linalg.norm(p - path[-1])
                path.append(p)
        out.append(TargetTruth(i, 0, _drive(np.array(path), speed, cfg)))
    return out


TURN = 8.0  # a corner is rounded over this distance before and after it [m]


def _drive(path, speed, cfg):
    """States (n_steps + 1, 6) of a vehicle on the polyline ``path``: corners are rounded, and
    the speed respects the limits on sideways and on forward/backward acceleration."""

    def arc(p):
        return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])

    s, step = arc(path), 0.5
    at = np.arange(0.0, s[-1], step)
    n = int(TURN / step)
    kernel = np.convolve(np.ones(n), np.ones(n)) / n**2
    p = np.column_stack(
        [np.convolve(np.pad(np.interp(at, s, c), n - 1, "edge"), kernel, "valid") for c in path.T]
    )
    s = arc(p)
    p, s = p[np.r_[True, np.diff(s) > 1e-6]], s[np.r_[True, np.diff(s) > 1e-6]]
    d = np.gradient(p, s, axis=0)
    curvature = np.linalg.norm(np.gradient(d, s, axis=0), axis=1)
    v2 = np.clip(cfg.turn_accel / np.maximum(curvature, 1e-6), 1.0, speed**2)
    a = 2 * cfg.brake_accel * s  # v^2 changes by at most 2 a ds: forward, then backward
    v2[0] = 1.0  # starts (almost) from rest
    v2 = np.minimum.accumulate(v2 - a) + a
    v2 = np.minimum.accumulate((v2 + a)[::-1])[::-1] - a
    v = np.sqrt(v2)
    t = np.concatenate([[0.0], np.cumsum(2 * np.diff(s) / (v[1:] + v[:-1]))])
    now = cfg.dt * np.arange(cfg.n_steps + 1)
    xy = np.column_stack([np.interp(now, t, c) for c in p.T])
    zero = np.zeros(len(xy))
    return np.column_stack([xy, zero, np.gradient(xy, cfg.dt, axis=0), zero])


def _shorten(route, start, city):
    """Drop the grid points that can be skipped in a straight line 2.9 m from any wall."""
    pts, out, i = np.vstack([start, route]), [], 0
    flat = np.column_stack([pts, np.zeros(len(pts))])
    while i < len(pts) - 1:
        ok = np.flatnonzero(~crosses(flat[i], flat[i + 1 :], city.boxes, 2.9))
        i += 1 + (int(ok[-1]) if len(ok) else 0)
        out.append(pts[i])
    return out


def base_positions(cfg, spacing=7.0):
    """Start positions (n, 2): a block of drones around the map centre, inside the square
    without buildings."""
    side = int(np.ceil(np.sqrt(cfg.n_drones)))
    ij = np.array([divmod(i, side) for i in range(cfg.n_drones)], float)
    p = spacing * (ij - (ij.min(0) + ij.max(0)) / 2)
    if np.abs(p).max() + cfg.wall_gap > base_side(cfg.map.size) / 2:
        raise ValueError(f"{cfg.n_drones} drones do not fit on a map of {cfg.map.size:g} m")
    return cfg.map.size / 2 + p


def simulate(cfg, map_seed=0, seed=0, city=None, progress=None, targets=None, light=False):
    """One run. ``map_seed`` draws the buildings; ``seed`` the targets, cues and noise.
    ``city`` and ``targets`` (a list of TargetTruth) replace the random ones.
    Returns (metrics, history, city); history has one dict per step for the animation
    (left out with ``light``, for studies with many runs)."""
    city = generate(cfg.map, map_seed) if city is None else city
    one_to_one, planning, sharing = METHODS[cfg.method]
    ss = np.random.SeedSequence(seed)
    if targets is None:
        targets = target_routes(cfg, city, named_stream(ss, "truth"))
    rng = [named_stream(ss, f"camera:{i}") for i in range(cfg.n_drones)]
    clutter = [named_stream(ss, f"clutter:{i}") for i in range(cfg.n_drones)]
    cue, search = named_stream(ss, "cue"), named_stream(ss, "search")
    est = [
        Estimate(t.states[0, :2] + cue.normal(0, cfg.cue_sigma, 2), cfg, search) for t in targets
    ]
    drones = [
        Drone((*p, cfg.altitude), v_max=cfg.v_max, a_max=cfg.a_max) for p in base_positions(cfg)
    ]
    cams = [GroundCamera(i, cfg, city) for i in range(cfg.n_drones)]
    planner, model = Planner(cfg, city), motion(cfg)
    trackers = [
        Tracker(
            cams[0],
            None,
            None,
            GroundFilter if cfg.imm is None else make_imm_factory(cfg.imm, cfg.dt, GroundFilter),
            9.21,
            None,
            cfg.n_confirm,
            3,
            cfg.max_miss,
            Births(cfg.v_prior),
            motion=model,
        )
        for _ in range(1 if sharing else cfg.n_drones)
    ]
    pairs = {i: [] for i in range(cfg.n_drones)}
    goals = [(None, None)] * cfg.n_drones  # (target, offset from its estimate)
    log = _Log(cfg, city)
    for k in range(cfg.n_steps + 1):
        if k:
            to = [est[j].x[:2] + offset for j, offset in goals]
            fly(cfg, planner, drones, to, [est[j].x[3:5] for j, _ in goals])
        for i, cam in enumerate(cams):
            cam.position = drones[i].p.copy()
            if k:
                cam.aim(est[goals[i][0]])
            Z, _ = generate_scan(cam, targets, k, rng[i], clutter[i])
            tracker = trackers[0 if sharing else i]
            hits = {t.id: t.hits for t in tracker.tracks}
            tracker.step(Z, sensor=cam, t=k * cfg.dt)
            for t in tracker.tracks:
                if t.hits != hits.get(t.id):
                    t.last_hit = k
        for tracker in trackers:
            tracker.tracks = [t for t in tracker.tracks if k - t.last_hit <= cfg.hold]
        _refresh(cfg, city, est, trackers, pairs, sharing, cams, k)
        if k % cfg.plan_every == 0:
            planner.update_routes(drones)
        if k % cfg.assign_every == 0:
            cost = np.array([planner.travel(i, [e.x[:2] for e in est]) for i in range(len(drones))])
            if one_to_one and cfg.keep_one and len(drones) < len(est):
                if k == 0:  # chosen once, then kept
                    pairs = {
                        int(i): [int(j)] for i, j in zip(*linear_sum_assignment(cost), strict=True)
                    }
            elif one_to_one:
                pairs = assign(cost, [e.spread for e in est], pairs, cfg.switch_cost)
            else:
                pairs = nearest(cost, pairs if k else {}, cfg.switch_cost)
        if k % cfg.plan_every == 0:
            for i, d in enumerate(drones):
                if planning:
                    goals[i] = planner.sight_goal(i, est, pairs[i], goals)
                else:
                    goals[i] = planner.simple_goal(d, est, pairs[i])
        log.add(k, targets, drones, est, pairs, cams, [j for j, _ in goals])
        if progress is not None:
            progress(k, cfg.n_steps + 1)
    return log.metrics(), None if light else log.history, city


def fly(cfg, planner, drones, goals, moving):
    """One time step towards ``goals``, which move with the velocities ``moving``."""
    want = [
        planner.velocity(i, d, np.clip(g, 0.0, cfg.map.size), m)
        for i, (d, g, m) in enumerate(zip(drones, goals, moving, strict=True))
    ]
    places = [d.p.copy() for d in drones]
    for i, d in enumerate(drones):
        others = places[:i] + places[i + 1 :]
        around = (d.p, d.v, planner.tall, others, cfg)
        # braking for safety comes first; what is left of the acceleration does the rest
        brake = saturate(6.0 * (safe_velocity(d.v, *around) - d.v), cfg.a_max)
        rest = 6.0 * (safe_velocity(want[i], *around) - d.v) - brake
        d.step(brake + _share(brake, rest, cfg.a_max) * rest, cfg.dt)


def _share(a, b, limit):
    """Largest t in [0, 1] with |a + t b| <= limit, for |a| <= limit."""
    bb, ab, free = b @ b, a @ b, max(limit**2 - a @ a, 0.0)
    return 1.0 if bb < 1e-12 else min(1.0, (np.sqrt(ab**2 + bb * free) - ab) / bb)


def _refresh(cfg, city, est, trackers, pairs, sharing, cams, k):
    """Update the team picture. An estimate follows its track; without one it spreads out
    until a confirmed track appears that the target could have reached."""
    chasers = {j: [i for i, js in pairs.items() if j in js] for j in range(len(est))}
    for j, e in enumerate(est):
        if e.link is not None:
            n, t = e.link
            if t in trackers[n].tracks and (sharing or n in chasers[j]):
                e.follow(e.link)
                continue
        e.search(city, [c for i, c in enumerate(cams) if sharing or i in chasers[j]])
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
            est[lost[a]].follow(free[b])


def _swaps(matches, n_targets, settle):
    """How often an estimate settles, for ``settle`` steps in a row, on another target than
    the one it was on before. Estimate j starts on target j, whose cue it was given."""
    on, swaps = list(range(n_targets)), 0
    new, steps = [None] * n_targets, [0] * n_targets
    for match in matches:  # {target: estimate}
        target = {j: t for t, j in match.items()}
        for j in range(n_targets):
            t = target.get(j)
            steps[j] = steps[j] + 1 if t == new[j] else 1
            new[j] = t
            if t is not None and t != on[j] and steps[j] == settle:
                on[j] = t
                swaps += 1
    return swaps


class _Log:
    """Truth-based bookkeeping: metrics and the frames of the animation."""

    def __init__(self, cfg, city):
        self.cfg, self.city, self.history = cfg, city, []
        self.tall = city.boxes[city.boxes[:, 4] > cfg.fly_over]
        self.collisions = self.violations = 0
        self.min_gap, self.min_wall, self.before = np.inf, np.inf, None

    def add(self, k, targets, drones, est, pairs, cams, focus):
        truth = {t.id: t.state_at(k)[:3] for t in targets}
        sees = np.array([[c.in_fov(p) for p in truth.values()] for c in cams])
        x = {j: np.array([*e.x[:2], 0.0]) for j, e in enumerate(est)}
        P = np.array([d.p for d in drones])
        self._distances(P[:, :2])
        self.history.append(
            {
                "k": k,
                "truth": np.array(list(truth.values())),
                "drones": P,
                "est": [(e.x.copy(), e.P.copy(), k - e.last_seen > self.cfg.hold) for e in est],
                "pairs": {i: list(js) for i, js in pairs.items()},
                "focus": focus,  # the target each drone is flying for
                "sees": sees,
                "match": match_truth_to_tracks(truth, x, d_max=self.cfg.cutoff),
                "ospa": ospa(
                    np.array(list(truth.values())), np.array(list(x.values())), c=self.cfg.cutoff
                ),
            }
        )

    def _distances(self, now):
        """Distances along the whole move since the last step, not only at its end. Counts
        (pair or drone-wall, step) cases closer than the safety distance and touching."""
        cfg, before = self.cfg, now if self.before is None else self.before
        a, b = np.triu_indices(len(now), 1)
        gaps = closest_approach(before[a], now[a], before[b], now[b])
        walls = wall_distance(before, now, self.tall)
        self.before = now
        self.min_gap = min(self.min_gap, gaps.min(initial=np.inf))
        self.min_wall = min(self.min_wall, walls.min(initial=np.inf))
        self.collisions += int((gaps < 2 * cfg.radius).sum() + (walls < cfg.radius).sum())
        self.violations += int((gaps < cfg.drone_gap).sum() + (walls < cfg.wall_gap).sum())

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
            "seen_worst": float(seen.mean(axis=0).min()),  # the target seen least
            "follows": float(
                np.mean(
                    [
                        [
                            f["sees"][i, j] and f["match"].get(j) == j
                            for i, j in enumerate(f["focus"])
                        ]
                        for f in h
                    ]
                )
            ),
            "swaps": _swaps([f["match"] for f in h], m, round(1.0 / self.cfg.dt)),
            "tracked": float(tracked.mean()),
            "reacquire": float(np.mean(waits)) if waits else float("nan"),
            "occlusions": len(waits),
            "id_switches": id_switches([f["match"] for f in h]),
            "ospa": float(np.mean([f["ospa"] for f in h])),
            "collisions": self.collisions,
            "min_drone_gap": float(self.min_gap),
            "min_wall_gap": float(self.min_wall),
            "violations": self.violations,
        }
