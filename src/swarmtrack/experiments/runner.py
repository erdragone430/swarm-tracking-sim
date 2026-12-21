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
from swarmtrack.metrics.ospa import ospa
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
    policy: str = "hungarian"  # beam pointing for steerable sensors (decision/policy.py)
    auction_eps: float = 1e-3  # epsilon of the auction policy [nats]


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
    flying = [(pc, plat, d) for pc, plat, d in platforms if d is not None]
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


def _plan(platforms, goals, tracker, rng, dt):
    """New goals for the "info" drones from the tracks their sensors are assigned to
    (steerable sensors) or see (others)."""
    for pc, plat, drone in platforms:
        if drone is None or pc.drone.controller != "info":
            continue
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


def simulate(cfg, seed, record=False):
    """Like ``run_once`` but returns ``(metrics, history)``.

    With ``record=True`` the history is a list with one dict per step:
    ``k``, ``truth`` {target id: state}, ``Z`` (radar0 measurements), ``origin`` (target id
    or -1 for clutter), ``scans`` (every ``Scan`` of the step, in processing order),
    ``tracks`` [(id, status, x, P)] and ``match`` {truth id: track id}.
    Recording only reads state, so the metrics are identical either way.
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
        platforms.append((pc, plat, drone))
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
    tracker = Tracker(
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

    policy = Policy(cfg.policy, named_stream(ss, "policy"), cfg.auction_eps)
    planner_rng = named_stream(ss, "planner")
    goals = {pc.id: np.asarray(pc.position, float) for pc, _, _ in platforms}
    drones = [d for _, _, d in platforms if d is not None]
    replan = min([pc.drone.replan_period for pc, _, d in platforms if d] or [1])
    min_sep = np.inf
    trace_values = []
    ospa_values, alive_hist, match_hist, errors = [], [], [], []
    n_confirmed_hist, nees_values, history = [], [], []
    for k in range(cfg.n_steps + 1):
        t = k * cfg.dt
        scans = []
        if k > 0:
            min_sep = min(min_sep, _move_drones(platforms, cfg.dt, goals))
        steer = [r for r in radars if r[0].capacity is not None and _scans_at(r[0], k)]
        if steer:  # aim the beams at the tracks predicted to t, then copy to the truth side
            tracker.advance(t)
            policy.point([r[2] for r in steer], tracker.tracks)
            for r in steer:
                r[1].axes = r[2].axes
        if k % replan == 0:
            _plan(platforms, goals, tracker, planner_rng, cfg.dt)
        for sc, sensor, model, sensor_rng, clutter_rng in radars:
            if _scans_at(sc, k):
                Z, origin = generate_scan(sensor, targets, k, sensor_rng, clutter_rng)
                scans.append(Scan(sensor.id, t, Z, origin))
                tracker.step(Z, sensor=model, t=t)
        tracker.advance(t)  # no-op if a sensor scanned at t

        truth = {t.id: t.state_at(k) for t in targets if t.state_at(k) is not None}
        confirmed = {tr.id: tr for tr in tracker.confirmed()}
        truth_pos = {i: x[:3] for i, x in truth.items()}
        track_pos = {i: tr.kf.x[:3] for i, tr in confirmed.items()}
        m = match_truth_to_tracks(truth_pos, track_pos, d_max=100.0, fast=cfg.fast)

        alive_hist.append(set(truth_pos))
        match_hist.append(m)
        n_confirmed_hist.append(len(confirmed))
        errors += [np.linalg.norm(truth_pos[a] - track_pos[b]) for a, b in m.items()]
        nees_values += [nees(truth[a], confirmed[b].kf.x, confirmed[b].kf.P) for a, b in m.items()]
        trace_values += [np.trace(tr.kf.P[:3, :3]) for tr in confirmed.values()]

        X = np.array(list(truth_pos.values())).reshape(-1, 3)
        Y = np.array(list(track_pos.values())).reshape(-1, 3)
        ospa_values.append(ospa(X, Y, c=100.0, p=1))
        if record:
            tracks = [(t.id, t.status, t.kf.x.copy(), t.kf.P.copy()) for t in tracker.tracks]
            first = scans[0] if scans and scans[0].sensor_id == "radar0" else None
            history.append(
                {
                    "k": k,
                    "truth": truth,
                    "Z": first.Z if first else np.empty((0, 3)),  # radar0 only (animation)
                    "origin": first.origin if first else np.empty(0, int),
                    "scans": scans,
                    "tracks": tracks,
                    "match": m,
                    "platforms": {p.id: p.position.copy() for _, p, _ in platforms},
                    # (sensor position, aim point) of every beam used at this step
                    "beams": [(r[2].position.copy(), a.copy()) for r in steer for a in r[2].aims],
                }
            )

    cont = continuity(alive_hist, match_hist)
    delays = [d for d in confirmation_delay(alive_hist, match_hist).values() if np.isfinite(d)]
    metrics = {
        "ospa": float(np.mean(ospa_values)),
        "rmse": rmse(errors),
        "id_switches": id_switches(match_hist),
        "continuity": float(np.mean(list(cont.values()))) if cont else float("nan"),
        "false_tracks": false_tracks(n_confirmed_hist, match_hist),
        # mean over targets that were ever matched; never-matched targets show up in continuity
        "confirmation_delay": float(np.mean(delays)) if delays else float("nan"),
        # 6-D state NEES over matched truth/track pairs; about 6 if the tracker is consistent
        "nees": float(np.mean(nees_values)) if nees_values else float("nan"),
        # JPDA: fraction of gate clusters resolved by the GNN fallback (0 with GNN, where
        # there are no JPDA clusters; not NaN, so equal runs still compare equal)
        "jpda_fallback": tracker.stats["fallbacks"] / max(tracker.stats["clusters"], 1),
        # mean trace of the position covariance of confirmed tracks [m^2] (sensor management)
        "trace_p": float(np.mean(trace_values)) if trace_values else float("nan"),
    }
    if len(drones) >= 2:  # closest approach between any two drones over the run [m]
        metrics["min_separation"] = float(min_sep)
    return metrics, history
