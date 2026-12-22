from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from swarmtrack.decision.assignment import auction, greedy, hungarian
from swarmtrack.decision.policy import POLICIES, Policy, info_gain
from swarmtrack.experiments.config_io import load_config
from swarmtrack.experiments.runner import run_once
from swarmtrack.sensing.platform import SteerableSensor
from swarmtrack.sensing.radar_sensor import RadarSensor

BEAMS = load_config("configs/beams.toml")


def _total(V, pairs):
    return sum(V[i, j] for i, j in pairs)


def _valid(V, pairs):
    rows, cols = [p[0] for p in pairs], [p[1] for p in pairs]
    return len(pairs) == min(V.shape) and len(set(rows)) == len(rows) == len(set(cols))


def test_info_gain_nonnegative():
    rng = np.random.default_rng(0)
    for _ in range(50):
        A = rng.normal(size=(6, 6))
        P = A @ A.T + 1e-3 * np.eye(6)
        H = rng.normal(size=(3, 6))
        R = np.diag(rng.uniform(0.1, 10, 3))
        g = info_gain(P, H, R)
        assert g >= 0
        S = H @ P @ H.T + R
        P_post = P - P @ H.T @ np.linalg.solve(S, H @ P)
        direct = np.linalg.slogdet(P)[1] - np.linalg.slogdet(P_post)[1]
        assert g == pytest.approx(direct, rel=1e-8)
        assert info_gain(P, H, R, pd=0.5) == pytest.approx(0.5 * g)


@pytest.mark.parametrize("shape", [(5, 5), (4, 9), (9, 4), (1, 6), (6, 1), (20, 20)])
def test_auction_matches_hungarian_eps(shape):
    rng = np.random.default_rng(shape[0] * 100 + shape[1])
    eps = 1e-3
    for _ in range(10):
        V = rng.uniform(0, 10, shape)
        opt, pairs = _total(V, hungarian(V)), auction(V, eps)
        assert _valid(V, pairs)
        assert opt - min(shape) * eps <= _total(V, pairs) <= opt + 1e-9


@pytest.mark.parametrize("solver", [hungarian, auction, greedy])
@pytest.mark.parametrize("shape", [(3, 7), (7, 3)])
def test_rectangular_assignment(solver, shape):
    V = np.random.default_rng(1).uniform(0, 1, shape)
    assert _valid(V, solver(V))


def test_greedy_is_not_always_optimal():
    V = np.array([[10.0, 9.0], [9.0, 0.0]])
    assert _total(V, greedy(V)) == 10.0 < _total(V, hungarian(V)) == 18.0


def _tracks(n):
    P = np.diag([100.0] * 3 + [10.0] * 3)
    return [
        SimpleNamespace(
            id=i, kf=SimpleNamespace(x=np.array([3000.0, 300.0 * i, 800, 0, 0, 0]), P=P)
        )
        for i in range(n)
    ]


def _beam(capacity=1):
    return SteerableSensor(RadarSensor(5.0, 0.001, 0.001, pd=0.9), capacity=capacity)


def test_round_robin_cycles():
    policy, tracks, slots = Policy("round_robin"), _tracks(5), [_beam(), _beam()]
    served = []
    for _ in range(5):
        served.append(sorted(tracks[j].id for _, j in policy.choose(slots, tracks)))
    assert served == [[0, 1], [2, 3], [0, 4], [1, 2], [3, 4]]


def test_info_policy_prefers_the_uncertain_track():
    tracks = _tracks(3)
    tracks[2].kf.P = tracks[2].kf.P * 50
    for name in ("hungarian", "auction", "greedy"):
        assert Policy(name).choose([_beam()], tracks) == [(0, 2)]


def test_point_aims_beams_at_chosen_tracks():
    beam, tracks = _beam(capacity=2), _tracks(4)
    tracks[1].kf.P = tracks[1].kf.P * 50
    tracks[3].kf.P = tracks[3].kf.P * 20
    Policy("hungarian").point([beam], tracks)
    assert beam.in_fov(tracks[1].kf.x) and beam.in_fov(tracks[3].kf.x)
    assert not beam.in_fov(tracks[0].kf.x)


def test_unknown_policy():
    with pytest.raises(ValueError):
        Policy("oracle")


# "learned" needs a trained model: covered in tests/test_learned_assignment.py
@pytest.mark.parametrize("name", [p for p in POLICIES if p != "learned"])
def test_run_once_every_policy_end_to_end(name):
    m = run_once(replace(BEAMS, policy=name, n_steps=40), 0)
    assert np.isfinite(m["ospa"]) and np.isfinite(m["trace_p"])


def test_lookahead_candidates_are_valid_and_include_hungarian():
    from swarmtrack.decision.lookahead import candidates

    G = np.random.default_rng(3).uniform(0, 1, (2, 6))
    cands = candidates(G, top_m=3)
    assert tuple(sorted(hungarian(G))) in cands
    for c in cands:
        assert len({j for _, j in c}) == len(c) and len({i for i, _ in c}) == len(c)


def test_lookahead_rollout_matches_brute_force_on_one_step():
    """With horizon 1 the planner minimizes sum ln det P after the expected update:
    check it against all assignments."""
    import itertools

    from swarmtrack.decision.lookahead import _expected_update, lookahead_assign

    tracks = _tracks(4)
    for i, t in enumerate(tracks):
        t.kf.P = t.kf.P * (1 + 3 * i)
    slots = [_beam(), _beam()]
    F, Q = np.eye(6), np.zeros((6, 6))
    best = lookahead_assign(slots, tracks, F, Q, horizon=1, top_m=4)

    def cost(pairs):
        Ps = [t.kf.P for t in tracks]
        for i, j in pairs:
            Ps[j] = _expected_update(Ps[j], slots[i].jacobian(tracks[j].kf.x), slots[i].R, 0.9)
        return sum(np.linalg.slogdet(P)[1] for P in Ps)

    brute = min(
        (sorted(zip((0, 1), js, strict=True)) for js in itertools.permutations(range(4), 2)),
        key=cost,
    )
    assert cost(best) == pytest.approx(cost(brute))


def test_lookahead_policy_end_to_end():
    m = run_once(replace(BEAMS, policy="lookahead", n_steps=40), 0)
    assert np.isfinite(m["ospa"])
    with pytest.raises(ValueError):
        Policy("lookahead")  # needs the motion model
