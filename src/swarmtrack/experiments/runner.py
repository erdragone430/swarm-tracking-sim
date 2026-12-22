from dataclasses import dataclass

import numpy as np
from joblib import Parallel, delayed

from swarmtrack.control.drone import Drone, goto, orbit, track_velocity
from swarmtrack.control.planner import plan_goal, repulsion
from swarmtrack.core.rng import named_stream
from swarmtrack.decision.policy import Policy
from swarmtrack.estimation.ekf import ExtendedKalmanFilter
from swarmtrack.estimation.imm import ImmConfig, make_imm_factory
from swarmtrack.estimation.models import cv_F, cv_Q
from swarmtrack.metrics.consistency import nees
from swarmtrack.metrics.matching import match_truth_to_tracks
from swarmtrack.metrics.ospa import ospa_parts
from swarmtrack.metrics.tracking_metrics import (
    confirmation_delay,
    continuity,
    false_tracks,
    id_switches,
    rmse,
)
from swarmtrack.sensing.camera import CameraSensor
from swarmtrack.sensing.platform import Platform, SteerableSensor
from swarmtrack.sensing.radar_sensor import RadarSensor
from swarmtrack.sensing.scan import Scan, generate_scan
from swarmtrack.swarm.comm import comm_graph, neighbours
from swarmtrack.swarm.evidence import Evidence
from swarmtrack.swarm.fusion import GlobalIds, fuse_into
from swarmtrack.tracking.initiation import TriangulationInitiator, TwoPointInitiator
from swarmtrack.tracking.tracker import Tracker
from swarmtrack.world.targets import ManeuverConfig, simulate_scenario


@dataclass(frozen=True)
class SensorConfig:
    """One sensor. None fields take the Config value (sigma_r, sigma_ang, pd, clutter_rate).

    kind: "radar" or "camera" (bearing-only; sigma_ang is its angle noise, clutter_rate
    its false positives per frame; boresight = (az, el), half_fov = (half az, half el)
    in rad and max_range in m set its field of view). It scans at steps k = offset,
    offset + period, ...; position is in metres. Two cameras with the same schedule
    start tracks by triangulation (the first two cameras listed).
    """

    kind: str = "radar"
    position: tuple = (0.0, 0.0, 0.0)
    period: int = 1
    offset: int = 0
    sigma_r: float | None = None
    sigma_ang: float | None = None
    pd: float | None = None
    clutter_rate: float | None = None
    boresight: tuple = (0.0, 0.0)
    half_fov: tuple = (np.pi / 3, np.pi / 4)
    max_range: float = 15000.0
    capacity: int | None = None  # steerable: beams per scan, aimed by Config.policy
    beam_half_width: float = 0.05  # steerable: beam half-width [rad]


@dataclass(frozen=True)
class DroneConfig:
    """Moves a platform: a double integrator with |v| <= v_max, |a| <= a_max.

    controller: "hold" (stay at the start), "waypoint" (fly to ``waypoint``), "orbit"
    (circle ``center`` at ``radius`` and ``speed``) or "info" (every ``replan_period``
    steps fly toward the best of ``n_candidates`` sampled positions by expected
    information gain on the drone's assigned tracks, keeping ``standoff`` from tracks).
    Integrated with ``substeps`` steps per simulation step. The heading follows the
    horizontal velocity. With several drones, a repulsive velocity (d_min, d_act, k_rep)
    keeps them apart.
    """

    v_max: float = 30.0
    a_max: float = 5.0
    controller: str = "hold"
    waypoint: tuple = (0.0, 0.0, 0.0)
    center: tuple = (0.0, 0.0, 0.0)
    radius: float = 500.0
    speed: float = 20.0
    substeps: int = 10
    n_candidates: int = 16
    standoff: float = 1500.0
    replan_period: int = 5
    d_min: float = 50.0
    d_act: float = 300.0
    k_rep: float = 10_000.0


@dataclass(frozen=True)
class PlatformConfig:
    """A platform carrying sensors, static or on a drone. The sensors' own ``position``
    is ignored (they sit at the platform); a camera's ``boresight`` azimuth is relative
    to ``heading``."""

    id: str = "platform0"
    position: tuple = (0.0, 0.0, 0.0)
    heading: float = 0.0
    sensors: tuple = (SensorConfig(),)
    drone: DroneConfig | None = None


@dataclass(frozen=True)
class DecentralizedConfig:
    """One tracker per platform, seeing only that platform's sensors (T14).

    Every step, nodes within ``comm_range`` [m] whose link survives a Bernoulli
    ``dropout`` exchange their confirmed tracks (x, P) with direct neighbours (no
    relaying). Each node fuses what it receives into its own tracker: associated tracks
    get the fused estimate, unknown ones are imported. Each node is scored on its own
    track picture; metrics are node averages.
    """

    comm_range: float = float("inf")
    dropout: float = 0.0
    # "ci" (covariance intersection), "naive" (independent information sum; double
    # counts, for comparison) or "none" (exchange only, no fusion)
    fusion: str = "ci"
    ci_criterion: str = "det"  # CI weight minimizes det(P) or trace(P)
    max_stale: int = 10  # steps an imported track survives without a hit or fusion
    # a node shares only tracks its own sensors hit within the last share_window steps:
    # imported tracks are never forwarded, and two nodes cannot keep a dead track alive
    # by re-importing each other's copy
    share_window: int = 3
    # unit of share_window and max_stale: "steps", or "scans" = multiples of the node's
    # own scan period (its fastest sensor), so a slow radar is not penalized (opt-in)
    window_unit: str = "steps"
    # evidence sharing (swarm/evidence.py), two independent opt-in messages: the outcome
    # (hit or miss) of every own look at a track, and unconfirmed tracks
    share_looks: bool = False
    share_tentative: bool = False
    # with evidence sharing: a node that dropped a neighbour's track takes it back only
    # after the neighbour hits it again. False only for the ablation of that rule
    reaccept_needs_hit: bool = True


@dataclass
class Config:
    n_targets: int = 3
    n_steps: int = 100
    dt: float = 1.0
    q: float = 0.5
    pd: float = 0.9
    clutter_rate: float = 3.0
    sigma_r: float = 20.0
    sigma_ang: float = 0.005
    n_confirm: int = 3
    max_miss_confirmed: int = 5
    filter_cls: type = ExtendedKalmanFilter
    r_min: float = 500.0
    birth_pos: tuple = (4000, 3000, 1500)
    birth_vel: tuple = (60, 40, 0)
    init: str = "two_point"  # default since T02d; "single" = zero velocity and fixed P0
    v_max: float = 200.0  # two-point init: max implied speed [m/s] to pair two measurements
    gnn_cost: str = "d2"  # "d2" (Mahalanobis) or "nll" (d2 + ln|2 pi S|)
    maneuver: ManeuverConfig | None = None  # None = nearly-constant-velocity targets
    tracker_q: float | None = None  # process noise assumed by the tracker; None = truth q
    imm: ImmConfig | None = None  # IMM over filter_cls mode filters; None = single filter
    # Noise std the tracker assumes (R mismatch study); None = the true sigma_r / sigma_ang
    tracker_sigma_r: float | None = None
    tracker_sigma_ang: float | None = None
    sensors: tuple | None = None  # tuple of SensorConfig; None = one radar at the origin
    association: str = "gnn"  # "gnn" or "jpda" (exact per gate cluster)
    jpda_cap: int = 10_000  # max joint events per cluster before falling back to GNN
    tracker_pd: float | None = None  # Pd the tracker assumes (lr cost, JPDA); None = truth
    fast: bool = False  # vectorized gating / KD-tree / per-component assignment (T08)
    birth_spread: float = 300.0  # std of the birth positions around birth_pos [m]
    gate_kernel: str | None = None  # batched gating: None, "auto", "numpy", "cpp" (T09)
    platforms: tuple | None = None  # tuple of PlatformConfig; alternative to ``sensors``
    decentralized: DecentralizedConfig | None = None  # None = one central tracker (T14)
    policy: str = "hungarian"  # beam pointing for steerable sensors (decision/policy.py)
    auction_eps: float = 1e-3  # epsilon of the auction policy [nats]
    lookahead_horizon: int = 5  # steps the "lookahead" policy plans ahead
    learned_model: str | None = None  # trained network for the "learned" policy
    # extra metrics (opt-in, so existing result files keep their columns): the OSPA split
    # into localization / cut-off / missed / false parts, and with decentralized tracking
    # per-node metrics ("<metric>@<platform id>"), the best node, and connected vs
    # isolated node-steps
    diagnostics: bool = False


def run_many(cfg, n_runs, seed=0, n_jobs=1):
    """``n_runs`` independent runs; run i uses child i of ``SeedSequence(seed)``.

    ``n_jobs`` > 1 (or -1 for all cores, -3 for all but two) runs them in worker
    processes with joblib.
    Each run depends only on its own SeedSequence, so the results are bitwise
    identical to the serial ones and come back in the same order.
    """
    seeds = np.random.SeedSequence(seed).spawn(n_runs)
    return Parallel(n_jobs=n_jobs)(delayed(run_once)(cfg, ss) for ss in seeds)


def mean_ci(values):
    """Mean and 95% CI half-width over the finite entries of ``values``.

    Returns ``(mean, ci, n)`` where ``n`` counts finite values only and
    ``ci = 1.96 * std(ddof=1) / sqrt(n)``. ``mean`` is NaN if ``n == 0``;
    ``ci`` is NaN if ``n < 2``. Never warns.
    """
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    n = len(v)
    mean = float(v.mean()) if n else float("nan")
    ci = float(1.96 * v.std(ddof=1) / np.sqrt(n)) if n >= 2 else float("nan")
    return mean, ci, n


def summarize(results):
    """Per-metric ``(mean, ci)`` over a list of run dicts, NaN-safe (see ``mean_ci``)."""
    return {key: mean_ci([r[key] for r in results])[:2] for key in results[0]}


def _tracker_q(cfg):
    return cfg.q if cfg.tracker_q is None else cfg.tracker_q


def _make_initiator(cfg, sensor, dt):
    if cfg.init == "single":
        return None
    if cfg.init == "two_point":
        return TwoPointInitiator(sensor, dt, _tracker_q(cfg), v_max=cfg.v_max, fast=cfg.fast)
    raise ValueError(f"unknown init {cfg.init!r}; expected 'single' or 'two_point'")


def _make_initiators(cfg, sensors):
    """{sensor id: initiator}: one per radar, one shared by the first two cameras."""
    out = {
        m.id: _make_initiator(cfg, m, cfg.dt * sc.period)
        for sc, _, m, _, _ in sensors
        if sc.kind == "radar"
    }
    cams = [(sc, m) for sc, _, m, _, _ in sensors if sc.kind == "camera"]
    if len(cams) >= 2:
        (sa, ca), (sb, cb) = cams[:2]
        if (sa.period, sa.offset) != (sb.period, sb.offset):
            raise ValueError("the two triangulating cameras must scan at the same times")
        tri = TriangulationInitiator(
            ca, cb, cfg.dt * sa.period, _tracker_q(cfg), cfg.v_max, fast=cfg.fast
        )
        out[ca.id] = out[cb.id] = tri
    return out


def run_once(cfg, seed):
    """One simulation run; returns a dict of per-run metrics.

    ``seed`` (a SeedSequence or an int) is split into independent named streams:
    "truth" (target trajectories), "sensor:radar0" (detections and noise) and
    "clutter:radar0" (false alarms). See ``named_stream``.
    """
    return simulate(cfg, seed)[0]


def _move_drones(platforms, dt, goals):
    """Fly every drone over one simulation step and carry its platform along.

    Drones move together substep by substep, so the repulsion sees current positions.
    Returns the smallest distance between two drones over the substeps (inf if < 2).
    """
    flying = [(pc, plat, d) for pc, plat, d, _ in platforms if d is not None]
    if not flying:
        return np.inf
    n_sub = max(pc.drone.substeps for pc, _, _ in flying)
    min_sep = np.inf
    for _ in range(n_sub):
        positions = [d.p.copy() for _, _, d in flying]
        for i, (pc, _, drone) in enumerate(flying):
            dc = pc.drone
            others = positions[:i] + positions[i + 1 :]
            # collision avoidance: a velocity term on top of the controller's command
            v_rep = repulsion(drone.p, others, dc.d_min, dc.d_act, dc.k_rep) if others else None
            if dc.controller == "orbit":
                a = orbit(drone, dc.center, dc.radius, dc.speed)
                if v_rep is not None:
                    a = a + track_velocity(drone, drone.v + v_rep)
            elif dc.controller in ("hold", "waypoint", "info"):
                target = {"hold": pc.position, "waypoint": dc.waypoint, "info": goals[pc.id]}
                a = goto(drone, target[dc.controller], v_extra=v_rep)
            else:
                raise ValueError(f"unknown controller {dc.controller!r}")
            drone.step(a, dt / n_sub)
        P = np.array([d.p for _, _, d in flying])
        for i in range(len(P)):
            for j in range(i + 1, len(P)):
                min_sep = min(min_sep, float(np.linalg.norm(P[i] - P[j])))
    for _, plat, drone in flying:
        heading = drone.heading
        plat.set_pose(drone.p, plat.heading if heading is None else heading)
    return min_sep


def _plan(platforms, goals, tracker_of, rng, dt):
    """New goals for the "info" drones from the tracks their sensors are assigned to
    (steerable sensors) or see (others)."""
    for pc, plat, drone, _ in platforms:
        if drone is None or pc.drone.controller != "info":
            continue
        tracker = tracker_of[pc.id]
        tracks, seen = [], set()
        for s in plat.sensors[1::2]:  # the tracker-side models (sensor, model pairs)
            mine = getattr(s, "assigned", None)
            if mine is None:
                mine = [t for t in tracker.confirmed() if _base_of(s).in_fov(t.kf.x)]
            for t in mine:
                if id(t) not in seen:
                    seen.add(id(t))
                    tracks.append(t)
        step_len = pc.drone.v_max * dt * pc.drone.replan_period
        goals[pc.id] = plan_goal(
            plat.sensors[1::2],
            drone.p,
            tracks,
            rng,
            pc.drone.n_candidates,
            step_len,
            pc.drone.standoff,
        )


def _base_of(sensor):
    return getattr(sensor, "base", sensor)


def _scans_at(sc, k):
    return k >= sc.offset and (k - sc.offset) % sc.period == 0


def simulate(cfg, seed, record=False, progress=None):
    """Like ``run_once`` but returns ``(metrics, history)``.

    With ``record=True`` the history is a list with one dict per step:
    ``k``, ``truth`` {target id: state}, ``Z`` (radar0 measurements), ``origin`` (target id
    or -1 for clutter), ``scans`` (every ``Scan`` of the step, in processing order),
    ``tracks`` [(id, status, x, P)] and ``match`` {truth id: track id}.
    Recording only reads state, so the metrics are identical either way.
    ``progress(step, n_steps)``, if given, is called after every step.
    """
    if cfg.imm is not None and cfg.association == "jpda":
        raise ValueError("JPDA with the IMM is not supported (the IMM has no single gain)")
    ss = seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed)
    truth_rng = named_stream(ss, "truth")

    # Per sensor i: the sensor that generates the data, the model the tracker believes
    # (tracker_sigma_* mismatch), and its own RNG streams "sensor:<kind><i>" and
    # "clutter:<kind><i>", so adding a sensor leaves the others' measurements unchanged.
    if cfg.platforms is not None and cfg.sensors is not None:
        raise ValueError("give either sensors or platforms, not both")
    if cfg.platforms is not None:
        sensor_cfgs = [sc for p in cfg.platforms for sc in p.sensors]
    else:
        sensor_cfgs = list(cfg.sensors or (SensorConfig(),))
    radars = []
    for i, sc in enumerate(sensor_cfgs):
        sid = f"{sc.kind}{i}"
        s_ang = cfg.sigma_ang if sc.sigma_ang is None else sc.sigma_ang
        t_ang = s_ang if cfg.tracker_sigma_ang is None else cfg.tracker_sigma_ang
        pd = cfg.pd if sc.pd is None else sc.pd
        t_pd = pd if cfg.tracker_pd is None else cfg.tracker_pd
        rate = cfg.clutter_rate if sc.clutter_rate is None else sc.clutter_rate
        bounds = (cfg.r_min, 8000.0, 0.0, 1.0)  # clutter region around a radar
        if sc.kind == "radar":
            s_r = cfg.sigma_r if sc.sigma_r is None else sc.sigma_r
            t_r = s_r if cfg.tracker_sigma_r is None else cfg.tracker_sigma_r
            sensor = RadarSensor(
                s_r,
                s_ang,
                s_ang,
                position=sc.position,
                pd=pd,
                clutter_rate=rate,
                bounds=bounds,
                id=sid,
            )
            model = RadarSensor(
                t_r,
                t_ang,
                t_ang,
                position=sc.position,
                pd=t_pd,
                clutter_rate=rate,
                bounds=bounds,
                id=sid,
            )
        elif sc.kind == "camera":
            fov = {"boresight": sc.boresight, "half_fov": sc.half_fov, "max_range": sc.max_range}
            sensor = CameraSensor(s_ang, sc.position, pd=pd, fp_rate=rate, id=sid, **fov)
            model = CameraSensor(t_ang, sc.position, pd=t_pd, fp_rate=rate, id=sid, **fov)
        else:
            raise ValueError(f"unknown sensor kind {sc.kind!r}; expected 'radar' or 'camera'")
        if sc.capacity is not None:
            sensor = SteerableSensor(sensor, sc.capacity, sc.beam_half_width)
            model = SteerableSensor(model, sc.capacity, sc.beam_half_width)
        streams = named_stream(ss, f"sensor:{sid}"), named_stream(ss, f"clutter:{sid}")
        radars.append((sc, sensor, model, *streams))
    platforms, i = [], 0  # each platform sets the pose of the sensors it carries
    for pc in cfg.platforms or ():
        members = radars[i : i + len(pc.sensors)]
        plat = Platform(pc.id, pc.position, pc.heading, [s for r in members for s in r[1:3]])
        drone = None
        if pc.drone is not None:
            drone = Drone(pc.position, v_max=pc.drone.v_max, a_max=pc.drone.a_max)
        platforms.append((pc, plat, drone, members))
        i += len(pc.sensors)
    targets = simulate_scenario(
        cfg.n_targets,
        cfg.n_steps,
        cfg.dt,
        cfg.q,
        truth_rng,
        cfg.birth_pos,
        cfg.birth_vel,
        maneuver=cfg.maneuver,
        birth_spread=cfg.birth_spread,
    )

    P0 = np.diag([50.0**2] * 3 + [100.0**2] * 3)
    nodes = _make_nodes(cfg, ss, radars, platforms, P0)
    owner = {id(r): node for node in nodes for r in node.radars}
    tracker_of = {pc.id: owner[id(r)].tracker for pc, _, _, rs in platforms for r in rs[:1]}
    comm_rng = named_stream(ss, "comm") if cfg.decentralized is not None else None
    global_ids = GlobalIds()
    if cfg.decentralized is not None and cfg.imm is not None:
        raise ValueError("decentralized fusion writes x, P into filters; not with the IMM")

    planner_rng = named_stream(ss, "planner")
    goals = {pc.id: np.asarray(pc.position, float) for pc, _, _, _ in platforms}
    drones = [d for _, _, d, _ in platforms if d is not None]
    replan = min([pc.drone.replan_period for pc, _, d, _ in platforms if d] or [1])
    min_sep = np.inf
    history = []
    beam_use = []  # per steerable sensor and scan: beams on (clutter, all) tracks, capacity
    for k in range(cfg.n_steps + 1):
        t = k * cfg.dt
        scans = []
        if k > 0:
            min_sep = min(min_sep, _move_drones(platforms, cfg.dt, goals))
        steer_all = []
        for node in nodes:  # each node aims its own beams at its own predicted tracks
            steer = [r for r in node.radars if r[0].capacity is not None and _scans_at(r[0], k)]
            if steer:  # aim the tracker-side beams, then copy them to the truth side
                node.tracker.advance(t)
                node.policy.point([r[2] for r in steer], node.tracker.tracks)
                for r in steer:
                    r[1].axes = r[2].axes
                if cfg.diagnostics:
                    beam_use += [_beam_use(r[2], targets, k) for r in steer]
            steer_all += steer
        if k % replan == 0:
            _plan(platforms, goals, tracker_of, planner_rng, cfg.dt)
        for r in radars:
            sc, sensor, model, sensor_rng, clutter_rng = r
            if _scans_at(sc, k):
                Z, origin = generate_scan(sensor, targets, k, sensor_rng, clutter_rng)
                scans.append(Scan(sensor.id, t, Z, origin))
                node = owner[id(r)]
                before = node.evidence.before_scan() if node.evidence else None
                node.tracker.step(Z, sensor=model, t=t)
                if node.evidence:
                    node.evidence.after_scan(before, sensor.id, model.pd, sc.period, k)
        for node in nodes:
            node.tracker.advance(t)  # no-op if one of its sensors scanned at t

        adjacency = None
        if cfg.decentralized is not None:
            positions = [plat.position for _, plat, _, _ in platforms]
            dc = cfg.decentralized
            adjacency = comm_graph(positions, dc.comm_range, dc.dropout, comm_rng)
            for node in nodes:
                node.score.degree.append(len(neighbours(adjacency, node.index)))
            for node in nodes:
                _count_hits(node)
            sent = [node.shared_picture(dc.share_window * node.unit(dc), k) for node in nodes]
            extra = [_evidence_message(node, dc) for node in nodes]
            for node in nodes:
                node.inbox = [(j, sent[j]) for j in neighbours(adjacency, node.index)]
                if dc.fusion != "none":
                    _fuse_node(node, dc, global_ids, extra, k)

        truth = {t.id: t.state_at(k) for t in targets if t.state_at(k) is not None}
        matches = [
            node.score.add(truth, node.picture(), cfg.fast, cfg.diagnostics) for node in nodes
        ]
        if record:
            tracker = nodes[0].tracker
            tracks = [(t.id, t.status, t.kf.x.copy(), t.kf.P.copy()) for t in tracker.tracks]
            first = scans[0] if scans and scans[0].sensor_id == "radar0" else None
            history.append(
                {
                    "k": k,
                    "truth": truth,
                    "Z": first.Z if first else np.empty((0, 3)),  # radar0 only (animation)
                    "origin": first.origin if first else np.empty(0, int),
                    "scans": scans,
                    "tracks": tracks,  # node 0 (the only node when centralized)
                    "match": matches[0],
                    "platforms": {p.id: p.position.copy() for _, p, _, _ in platforms},
                    "drones": [p.id for _, p, d, _ in platforms if d is not None],
                    # (sensor position, aim point) of every beam used at this step
                    "beams": [
                        (r[2].position.copy(), a.copy()) for r in steer_all for a in r[2].aims
                    ],
                    "comm": adjacency,
                    # decentralized: every node's confirmed tracks with their global ids
                    "node_tracks": [
                        {global_ids.of((n.index, i)): x.copy() for i, (x, _) in n.picture().items()}
                        for n in nodes
                    ]
                    if cfg.decentralized is not None
                    else None,
                }
            )
        if progress is not None:
            progress(k, cfg.n_steps)

    per_node = [node.score.metrics(node.tracker) for node in nodes]
    if len(per_node) == 1:
        metrics = per_node[0]
    else:  # decentralized: every node's own picture is scored; report the node average
        metrics = {k: _nanmean([m[k] for m in per_node]) for k in per_node[0]}
        if cfg.diagnostics:
            ids = [pc.id for pc, *_ in platforms]
            is_drone = [pc.drone is not None for pc, *_ in platforms]
            metrics.update(_node_diagnostics(nodes, per_node, ids, is_drone))
    if cfg.diagnostics and beam_use:
        clutter, used, slots = np.sum(beam_use, axis=0)
        metrics["beams_clutter"] = float(clutter / slots)  # share of all beam time
        metrics["beams_idle"] = float(1 - used / slots)
    if len(drones) >= 2:  # closest approach between any two drones over the run [m]
        metrics["min_separation"] = float(min_sep)
    return metrics, history


def _beam_use(sensor, targets, k):
    """(beams aimed at clutter tracks, beams used, capacity) of one steerable scan. A
    track is clutter if its predicted position is over 100 m from every live target."""
    alive = [t.state_at(k)[:3] for t in targets if t.state_at(k) is not None]
    clutter = sum(all(np.linalg.norm(a - x) > 100.0 for x in alive) for a in sensor.aims)
    return clutter, len(sensor.aims), sensor.capacity


def _nanmean(values):
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    return float(v.mean()) if len(v) else float("nan")


class _Node:
    """A tracking node: its sensors, its tracker, its beam policy and its score.

    Centralized tracking is a single node owning every sensor.
    """

    def __init__(self, index, radars, tracker, policy):
        self.index, self.radars, self.tracker, self.policy = index, radars, tracker, policy
        self.score = _Score()
        self.inbox = []
        self.evidence = None  # swarm/evidence.py, when a sharing flag is on

    def unit(self, dc):
        """Steps per window unit: 1, or the node's own scan period (fastest sensor)."""
        if dc.window_unit == "steps":
            return 1
        if dc.window_unit == "scans":
            return min(r[0].period for r in self.radars)
        raise ValueError(f"unknown window_unit {dc.window_unit!r}")

    def local_picture(self, copy=False):
        """{track id: (x, P)} of the confirmed local tracks (what a node broadcasts)."""
        if copy:
            return {tr.id: (tr.kf.x.copy(), tr.kf.P.copy()) for tr in self.tracker.confirmed()}
        return {tr.id: (tr.kf.x, tr.kf.P) for tr in self.tracker.confirmed()}

    def shared_picture(self, window, k):
        """{id: (x, P, step of the last local hit)}, copies, of the confirmed tracks with
        a local hit in the last ``window`` steps."""
        return {
            tr.id: (tr.kf.x.copy(), tr.kf.P.copy(), k - tr.since_hit)
            for tr in self.tracker.confirmed()
            if tr.since_hit < window
        }

    def picture(self):
        """The track picture this node is scored on (local tracks without fusion)."""
        return self.local_picture()


def _node_diagnostics(nodes, per_node, ids, is_drone):
    """Per-node metrics, the best node, and connected vs isolated node-steps.

    A node-step is isolated when the node has no neighbour in that step's comm graph.
    The "_drones" keys repeat the isolation counts for drone nodes only, and
    "never_connected" counts drone nodes without a neighbour in any step of the run.
    """
    keys = ("ospa", "ospa_loc", "ospa_cut", "ospa_miss", "ospa_false", "false_tracks")
    out = {
        f"{k}@{i}": m[k] for i, m in zip(ids, per_node, strict=True) for k in keys + ("n_tracks",)
    }
    out["ospa_best"] = float(min(m["ospa"] for m in per_node))
    ospa_, tracks, iso = [], [], []
    for node in nodes:
        ospa_ += node.score.ospa
        tracks += node.score.n_confirmed
        iso += [d == 0 for d in node.score.degree]
    ospa_, tracks, iso = np.array(ospa_), np.array(tracks), np.array(iso, bool)
    out["isolated_frac"] = float(iso.mean())
    out["ospa_connected"] = _nanmean(ospa_[~iso])
    out["ospa_isolated"] = _nanmean(ospa_[iso])
    out["tracks_connected"] = _nanmean(tracks[~iso])  # confirmed tracks per node-step
    out["tracks_isolated"] = _nanmean(tracks[iso])
    # fraction of isolated node-steps in which the node holds at least one confirmed track
    out["isolated_with_tracks"] = _nanmean(tracks[iso] > 0) if iso.any() else float("nan")
    drones = [n for n, d in zip(nodes, is_drone, strict=True) if d]
    tr = np.array([t for n in drones for t in n.score.n_confirmed])
    di = np.array([d == 0 for n in drones for d in n.score.degree], bool)
    out["isolated_frac_drones"] = _nanmean(di)
    out["tracks_isolated_drones"] = _nanmean(tr[di])
    out["isolated_with_tracks_drones"] = _nanmean(tr[di] > 0) if di.any() else float("nan")
    never = [n for n in drones if not any(n.score.degree)]
    out["never_connected"] = float(len(never))
    # confirmed tracks per step held by never-connected drones (NaN if there are none)
    out["tracks_never_connected"] = _nanmean([t for n in never for t in n.score.n_confirmed])
    return out


class _Score:
    """Accumulates the per-step matching and errors of one track picture."""

    def __init__(self):
        self.ospa, self.alive, self.match, self.errors = [], [], [], []
        self.n_confirmed, self.nees, self.trace = [], [], []
        self.parts, self.degree = [], []  # OSPA parts (diagnostics); comm-graph degree

    def add(self, truth, picture, fast, parts=False):
        truth_pos = {i: x[:3] for i, x in truth.items()}
        track_pos = {i: x[:3] for i, (x, _) in picture.items()}
        m = match_truth_to_tracks(truth_pos, track_pos, d_max=100.0, fast=fast)
        self.alive.append(set(truth_pos))
        self.match.append(m)
        self.n_confirmed.append(len(picture))
        self.errors += [np.linalg.norm(truth_pos[a] - track_pos[b]) for a, b in m.items()]
        self.nees += [nees(truth[a], *picture[b]) for a, b in m.items()]
        self.trace += [np.trace(P[:3, :3]) for _, P in picture.values()]
        X = np.array(list(truth_pos.values())).reshape(-1, 3)
        Y = np.array(list(track_pos.values())).reshape(-1, 3)
        total, split = ospa_parts(X, Y, c=100.0, p=1)
        self.ospa.append(total)
        if parts:
            self.parts.append(split)
        return m

    def metrics(self, tracker):
        cont = continuity(self.alive, self.match)
        delays = [d for d in confirmation_delay(self.alive, self.match).values() if np.isfinite(d)]
        return {
            "ospa": float(np.mean(self.ospa)),
            "rmse": rmse(self.errors),
            "id_switches": id_switches(self.match),
            "continuity": float(np.mean(list(cont.values()))) if cont else float("nan"),
            "false_tracks": false_tracks(self.n_confirmed, self.match),
            # mean over targets that were ever matched; never-matched ones show in continuity
            "confirmation_delay": float(np.mean(delays)) if delays else float("nan"),
            # 6-D state NEES over matched truth/track pairs; about 6 if consistent
            "nees": float(np.mean(self.nees)) if self.nees else float("nan"),
            # JPDA: fraction of gate clusters resolved by the GNN fallback (0 with GNN,
            # where there are no JPDA clusters; not NaN, so equal runs compare equal)
            "jpda_fallback": tracker.stats["fallbacks"] / max(tracker.stats["clusters"], 1),
            # mean trace of the position covariance of confirmed tracks [m^2]
            "trace_p": float(np.mean(self.trace)) if self.trace else float("nan"),
        } | self._diagnostics()

    def _diagnostics(self):
        if not self.parts:
            return {}
        out = {f"ospa_{k}": float(np.mean([p[k] for p in self.parts])) for k in self.parts[0]}
        out["n_tracks"] = float(np.mean(self.n_confirmed))  # confirmed tracks per step
        return out


def _count_hits(node):
    """Steps since each track's last hit by this node's own sensors (``since_hit``)."""
    for t in node.tracker.tracks:
        seen = getattr(t, "seen_hits", None)
        if seen is None:  # a new local track: born from this node's measurements
            t.since_hit = 0
        else:
            t.since_hit = 0 if t.hits > seen else t.since_hit + 1
        t.seen_hits = t.hits


def _evidence_message(node, dc):
    """(looks of this step, unconfirmed tracks) that ``node`` sends; empties the outbox."""
    ev = node.evidence
    if ev is None:
        return [], {}
    looks, ev.outbox = ev.outbox, []
    window = dc.share_window * node.unit(dc)
    return looks, ev.tentative_picture(window) if dc.share_tentative else {}


def _fuse_node(node, dc, global_ids, extra, k):
    """Fuse every neighbour's snapshot into ``node``; age out stale imported tracks.

    An imported track is refreshed by a local hit or by a fusion; after ``max_stale``
    steps without either it is dropped, since the node's own sensors may never see it
    (misses only count inside the field of view).
    """
    tracker = node.tracker
    for t in tracker.tracks:
        t.fused_now = False
    ev = node.evidence
    for j, _ in node.inbox:  # evidence first: a refuted track is gone before it is fused
        if extra[j][0]:
            ev.apply_looks(extra[j][0], k)
    for j, received in node.inbox:
        if dc.share_looks:  # do not take back a track this node has just refuted
            received = {r: v for r, v in received.items() if ev.accept(j, r, v[2])}
        received = {r: v[:2] for r, v in received.items()}
        pairs, imported = fuse_into(tracker, received, dc.fusion, dc.ci_criterion)
        if ev is not None:
            by_id = {t.id: t for t in tracker.tracks}
            for rid, lid in pairs + imported:
                by_id[lid].sources.add((j, rid))
        if extra[j][1]:
            pairs = pairs + ev.apply_tentative(j, extra[j][1])
        for rid, lid in pairs + imported:
            global_ids.link((j, rid), (node.index, lid))
    keep = []
    for t in tracker.tracks:
        refreshed = t.fused_now or getattr(t, "since_hit", 0) == 0
        t.stale = 0 if refreshed else getattr(t, "stale", 0) + 1
        if not (t.imported and t.stale >= dc.max_stale * node.unit(dc)):
            keep.append(t)
    tracker.tracks = keep


def _make_tracker(cfg, radars, P0):
    return Tracker(
        radars[0][2],
        cv_F(cfg.dt),
        cv_Q(cfg.dt, _tracker_q(cfg)),
        make_imm_factory(cfg.imm, cfg.dt, cfg.filter_cls) if cfg.imm else cfg.filter_cls,
        gamma=None,  # chi2(0.99, dim_z) of each scan's sensor
        P0=P0,
        n_confirm=cfg.n_confirm,
        max_miss_confirmed=cfg.max_miss_confirmed,
        initiator=_make_initiators(cfg, radars),
        gnn_cost=cfg.gnn_cost,
        motion=lambda dt: (cv_F(dt), cv_Q(dt, _tracker_q(cfg))),
        association=cfg.association,
        jpda_cap=cfg.jpda_cap,
        fast=cfg.fast,
        gate_kernel=cfg.gate_kernel,
    )


def _make_policy(cfg, rng):
    motion = (cv_F(cfg.dt), cv_Q(cfg.dt, _tracker_q(cfg)))
    return Policy(
        cfg.policy, rng, cfg.auction_eps, motion, cfg.lookahead_horizon, cfg.learned_model
    )


def _make_nodes(cfg, ss, radars, platforms, P0):
    """One node with every sensor (centralized), or one node per platform."""
    if cfg.decentralized is None:
        policy = _make_policy(cfg, named_stream(ss, "policy"))
        return [_Node(0, radars, _make_tracker(cfg, radars, P0), policy)]
    if not platforms:
        raise ValueError("decentralized tracking needs platforms (one node per platform)")
    nodes = []
    for i, (pc, _, _, rs) in enumerate(platforms):
        policy = _make_policy(cfg, named_stream(ss, f"policy:{pc.id}"))
        node = _Node(i, rs, _make_tracker(cfg, rs, P0), policy)
        dc = cfg.decentralized
        if dc.share_looks or dc.share_tentative:
            if dc.fusion == "none":
                raise ValueError("evidence sharing needs track fusion ('ci' or 'naive')")
            pd = rs[0][2].pd
            node.evidence = Evidence(
                i, node.tracker, pd, dc.share_looks, dc.share_tentative, dc.reaccept_needs_hit
            )
        nodes.append(node)
    return nodes
