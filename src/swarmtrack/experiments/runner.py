from dataclasses import dataclass

import numpy as np
from joblib import Parallel, delayed
from scipy.stats import chi2

from swarmtrack.core.rng import named_stream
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
from swarmtrack.sensing.radar_sensor import RadarSensor
from swarmtrack.sensing.scan import generate_scan
from swarmtrack.tracking.initiation import TwoPointInitiator
from swarmtrack.tracking.tracker import Tracker
from swarmtrack.world.targets import ManeuverConfig, simulate_scenario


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


def run_many(cfg, n_runs, seed=0, n_jobs=1):
    """``n_runs`` independent runs; run i uses child i of ``SeedSequence(seed)``.

    ``n_jobs`` > 1 (or -1 for all cores) runs them in worker processes with joblib.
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


def _make_initiator(cfg, sensor):
    if cfg.init == "single":
        return None
    if cfg.init == "two_point":
        return TwoPointInitiator(sensor, cfg.dt, _tracker_q(cfg), v_max=cfg.v_max)
    raise ValueError(f"unknown init {cfg.init!r}; expected 'single' or 'two_point'")


def run_once(cfg, seed):
    """One simulation run; returns a dict of per-run metrics.

    ``seed`` (a SeedSequence or an int) is split into independent named streams:
    "truth" (target trajectories), "sensor:radar0" (detections and noise) and
    "clutter:radar0" (false alarms). See ``named_stream``.
    """
    return simulate(cfg, seed)[0]


def simulate(cfg, seed, record=False):
    """Like ``run_once`` but returns ``(metrics, history)``.

    With ``record=True`` the history is a list with one dict per step:
    ``k``, ``truth`` {target id: state}, ``Z`` (measurements), ``origin`` (target id or
    -1 for clutter), ``tracks`` [(id, status, x, P)] and ``match`` {truth id: track id}.
    Recording only reads state, so the metrics are identical either way.
    """
    ss = seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed)
    truth_rng = named_stream(ss, "truth")
    sensor_rng = named_stream(ss, "sensor:radar0")
    clutter_rng = named_stream(ss, "clutter:radar0")

    sensor = RadarSensor(cfg.sigma_r, cfg.sigma_ang, cfg.sigma_ang)  # generates the data
    t_r = cfg.sigma_r if cfg.tracker_sigma_r is None else cfg.tracker_sigma_r
    t_ang = cfg.sigma_ang if cfg.tracker_sigma_ang is None else cfg.tracker_sigma_ang
    model = RadarSensor(t_r, t_ang, t_ang)  # what the tracker believes
    targets = simulate_scenario(
        cfg.n_targets,
        cfg.n_steps,
        cfg.dt,
        cfg.q,
        truth_rng,
        cfg.birth_pos,
        cfg.birth_vel,
        maneuver=cfg.maneuver,
    )

    P0 = np.diag([50.0**2] * 3 + [100.0**2] * 3)
    tracker = Tracker(
        model,
        cv_F(cfg.dt),
        cv_Q(cfg.dt, _tracker_q(cfg)),
        make_imm_factory(cfg.imm, cfg.dt, cfg.filter_cls) if cfg.imm else cfg.filter_cls,
        gamma=chi2.ppf(0.99, 3),
        P0=P0,
        n_confirm=cfg.n_confirm,
        max_miss_confirmed=cfg.max_miss_confirmed,
        initiator=_make_initiator(cfg, model),
        gnn_cost=cfg.gnn_cost,
    )

    ospa_values, alive_hist, match_hist, errors = [], [], [], []
    n_confirmed_hist, nees_values, history = [], [], []
    for k in range(cfg.n_steps + 1):
        Z, origin = generate_scan(
            sensor,
            targets,
            k,
            pd=cfg.pd,
            clutter_rate=cfg.clutter_rate,
            bounds=(cfg.r_min, 8000.0, 0.0, 1.0),
            rng=sensor_rng,
            clutter_rng=clutter_rng,
        )
        tracker.step(Z)

        truth = {t.id: t.state_at(k) for t in targets if t.state_at(k) is not None}
        confirmed = {tr.id: tr for tr in tracker.confirmed()}
        truth_pos = {i: x[:3] for i, x in truth.items()}
        track_pos = {i: tr.kf.x[:3] for i, tr in confirmed.items()}
        m = match_truth_to_tracks(truth_pos, track_pos, d_max=100.0)

        alive_hist.append(set(truth_pos))
        match_hist.append(m)
        n_confirmed_hist.append(len(confirmed))
        errors += [np.linalg.norm(truth_pos[a] - track_pos[b]) for a, b in m.items()]
        nees_values += [nees(truth[a], confirmed[b].kf.x, confirmed[b].kf.P) for a, b in m.items()]

        X = np.array(list(truth_pos.values())).reshape(-1, 3)
        Y = np.array(list(track_pos.values())).reshape(-1, 3)
        ospa_values.append(ospa(X, Y, c=100.0, p=1))
        if record:
            tracks = [(t.id, t.status, t.kf.x.copy(), t.kf.P.copy()) for t in tracker.tracks]
            history.append(
                {"k": k, "truth": truth, "Z": Z, "origin": origin, "tracks": tracks, "match": m}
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
    }
    return metrics, history
