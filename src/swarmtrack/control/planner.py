"""Information-driven repositioning and collision avoidance (T13b; docs/notes/drones.md)."""

import numpy as np

from swarmtrack.decision.policy import info_gain


def repulsion(p, others, d_min=50.0, d_act=300.0, k_rep=10_000.0):
    """Repulsive velocity [m/s] away from every other drone closer than d_act.

    Barrier form: k_rep (1/(d - d_min) - 1/(d_act - d_min)) along the line of centres;
    zero at d_act and unbounded as d -> d_min, so once added to the goal velocity and
    saturated at v_max it dominates. d_act must exceed d_min by the stopping distance of
    both drones, 2 * v_max^2 / (2 a_max) (180 m at 30 m/s and 5 m/s^2), and k_rep must
    make the term exceed 2 v_max about that far out: with k_rep = 2000 two drones
    head-on at 30 m/s closed to 41 m; with 10 000 they stop 105 m apart (d_min 50 m).
    """
    v = np.zeros(3)
    for q in others:
        d = p - q
        dist = np.linalg.norm(d)
        if dist >= d_act:
            continue
        unit = d / dist if dist > 1e-9 else np.array([1.0, 0.0, 0.0])
        gap = max(dist - d_min, 1e-3)
        v += k_rep * (1.0 / gap - 1.0 / (d_act - d_min)) * unit
    return v


def expected_gain(sensor, position, tracks):
    """Total expected information gain of ``sensor`` placed at ``position`` on ``tracks``."""
    base = getattr(sensor, "base", sensor)
    saved = base.position
    base.position = np.asarray(position, float)
    try:
        return sum(info_gain(t.kf.P, base.jacobian(t.kf.x), base.R, base.pd) for t in tracks)
    finally:
        base.position = saved


def plan_goal(sensors, position, tracks, rng, n_candidates=16, step_len=750.0, standoff=1500.0):
    """Best of ``n_candidates`` positions sampled on a horizontal circle of radius
    ``step_len`` around ``position`` (plus staying put), scored by the summed expected
    information gain of the drone's sensors on ``tracks``. Candidates closer than
    ``standoff`` to any track are not allowed. Returns the chosen goal (3,)."""
    position = np.asarray(position, float)
    angles = rng.uniform(0, 2 * np.pi, n_candidates)
    ring = position + step_len * np.stack(
        [np.cos(angles), np.sin(angles), np.zeros(n_candidates)], axis=1
    )
    candidates = np.vstack([position[None], ring])
    if not tracks:
        return position
    track_pos = np.array([t.kf.x[:3] for t in tracks])
    best, best_score = position, -np.inf
    for c in candidates:
        if np.min(np.linalg.norm(track_pos - c, axis=1)) < standoff:
            continue
        score = sum(expected_gain(s, c, tracks) for s in sensors)
        if score > best_score:
            best, best_score = c, score
    return best
