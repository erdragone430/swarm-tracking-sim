from types import SimpleNamespace

import numpy as np

from swarmtrack.control.drone import Drone, saturate, track_velocity
from swarmtrack.control.planner import plan_goal, repulsion
from swarmtrack.sensing.radar_sensor import RadarSensor

DT = 0.1


def test_repulsion_keeps_separation():
    """Two drones at full speed head-on (and a near-miss variant), goals swapped."""
    for offset in (0.0, 20.0):
        a = Drone((0.0, 0.0, 100.0), velocity=(30.0, 0, 0), v_max=30.0, a_max=5.0)
        b = Drone((1000.0, offset, 100.0), velocity=(-30.0, 0, 0), v_max=30.0, a_max=5.0)
        goals = {id(a): b.p.copy(), id(b): a.p.copy()}
        d_min_seen = np.inf
        for _ in range(int(200 / DT)):
            for me, other in ((a, b), (b, a)):
                v = saturate(0.4 * (goals[id(me)] - me.p), me.v_max) + repulsion(me.p, [other.p])
                me.step(track_velocity(me, v), DT)
            d_min_seen = min(d_min_seen, np.linalg.norm(a.p - b.p))
        assert d_min_seen >= 50.0, (offset, d_min_seen)


def test_reposition_prefers_closer_geometry():
    """A radar's cross-range error grows with range, so it should move toward its track
    (but not inside the standoff)."""
    radar = RadarSensor(5.0, 0.001, 0.001, pd=0.9, position=(12000.0, 0.0, 1000.0))
    track = SimpleNamespace(
        id=0, kf=SimpleNamespace(x=np.array([5000.0, 0, 1000, 0, 0, 0]), P=np.eye(6) * 400.0)
    )
    rng = np.random.default_rng(0)
    goal = plan_goal([radar], radar.position, [track], rng, n_candidates=32)
    d_now = np.linalg.norm(radar.position - track.kf.x[:3])
    d_goal = np.linalg.norm(goal - track.kf.x[:3])
    assert d_goal < d_now - 400.0
    np.testing.assert_array_equal(radar.position, [12000.0, 0.0, 1000.0])  # restored
    near = plan_goal([radar], (6000.0, 0.0, 1000.0), [track], rng, step_len=900.0)
    assert np.linalg.norm(near - track.kf.x[:3]) >= 1500.0  # standoff respected


def test_no_tracks_means_stay():
    radar = RadarSensor(5.0, 0.001, 0.001)
    p = np.array([1.0, 2.0, 3.0])
    np.testing.assert_array_equal(plan_goal([radar], p, [], np.random.default_rng(0)), p)


def test_info_drones_end_to_end():
    from dataclasses import replace

    from swarmtrack.experiments.config_io import load_config
    from swarmtrack.experiments.runner import run_once, simulate

    cfg = replace(load_config("configs/drones.toml"), n_steps=40)
    m = run_once(cfg, 0)
    assert m["min_separation"] >= 50.0 and np.isfinite(m["trace_p"])
    _, hist = simulate(cfg, 0, record=True)
    moved = np.linalg.norm(hist[-1]["platforms"]["uav0"] - hist[0]["platforms"]["uav0"])
    assert moved > 100.0  # the planner actually moves the drone
    np.testing.assert_array_equal(hist[-1]["platforms"]["surveillance"], [0.0, 0.0, 0.0])


def test_repulsion_four_way_crossing():
    """Four drones swap places across a circle, so all paths meet at the centre."""
    angles = np.arange(4) * np.pi / 2 + 0.01
    starts = [np.array([800 * np.cos(a), 800 * np.sin(a), 100.0]) for a in angles]
    drones = [Drone(p, v_max=30.0, a_max=5.0) for p in starts]
    goals = [-p + np.array([0, 0, 200.0]) for p in starts]
    closest = np.inf
    for _ in range(int(300 / DT)):
        positions = [d.p.copy() for d in drones]
        for i, d in enumerate(drones):
            others = positions[:i] + positions[i + 1 :]
            v = saturate(0.4 * (goals[i] - d.p), d.v_max) + repulsion(d.p, others)
            d.step(track_velocity(d, v), DT)
        P = np.array([d.p for d in drones])
        closest = min(closest, min(np.linalg.norm(P[i] - P[j]) for i in range(4) for j in range(i)))
    assert closest >= 50.0, closest
