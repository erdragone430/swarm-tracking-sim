"""Urban pursuit: maps, line of sight, assignment, avoidance and the demo."""

from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

from swarmtrack.cli import main
from swarmtrack.control.drone import Drone
from swarmtrack.urban.citymap import (
    DENSITY_TOL,
    PRESETS,
    CityMap,
    MapConfig,
    crosses,
    generate,
    inside,
)
from swarmtrack.urban.pursuit import (
    Estimate,
    GroundCamera,
    Planner,
    PursuitConfig,
    _swaps,
    assign,
    base_positions,
    closest_approach,
    fly,
    safe_velocity,
    simulate,
    target_routes,
    wall_distance,
)
from swarmtrack.world.targets import TargetTruth

BOX = np.array([[40.0, 40.0, 60.0, 60.0, 10.0]])  # 20 x 20 m, 10 m high


# --- maps


@pytest.mark.parametrize("preset", PRESETS)
def test_same_map_seed_same_map(preset):
    a, b = generate(PRESETS[preset], 3), generate(PRESETS[preset], 3)
    np.testing.assert_array_equal(a.boxes, b.boxes)
    if preset != "open":
        assert not np.array_equal(a.boxes, generate(PRESETS[preset], 4).boxes)


@pytest.mark.parametrize("cfg", [*PRESETS.values(), MapConfig(density=0.2, size=400.0)])
def test_maps_keep_their_density_gaps_and_connected_streets(cfg):
    for seed in range(8):
        city = generate(cfg, seed)
        b = city.boxes
        assert abs(city.density - cfg.density) <= DENSITY_TOL
        assert not inside(base_positions(PursuitConfig(cfg, n_drones=20)), b).any()
        assert (b[:, :2] >= cfg.street).all() and (b[:, 2:4] <= cfg.size - cfg.street).all()
        for i in range(len(b)):
            for j in range(i):  # apart by a street in x or in y
                gap = np.maximum(b[i, :2] - b[j, 2:4], b[j, :2] - b[i, 2:4])
                assert gap.max() >= cfg.street - 1e-9
        dist, _ = city.streets.routes_from((1.0, 1.0))
        assert np.isfinite(dist[city.streets.free]).all()  # every start and goal is reachable


def test_suburb_has_few_large_buildings_of_different_heights():
    maps = [generate(PRESETS["suburb"], s) for s in range(20)]
    assert 12 <= np.mean([len(m.boxes) for m in maps]) <= 18
    assert all(np.ptp(m.boxes[:, 4]) > 1 for m in maps)


def test_too_dense_maps_fail_clearly():
    with pytest.raises(ValueError, match="density 0.6 is too high"):
        generate(MapConfig(density=0.6), 0, attempts=3)
    with pytest.raises(ValueError, match="do not fit"):
        generate(MapConfig(building_size=(295.0, 299.0)), 0)


def test_run_seed_does_not_change_the_map():
    cfg = PursuitConfig(n_drones=1, n_targets=1, n_steps=2)
    (_, a, m1), (_, b, m2) = simulate(cfg, 5, seed=1), simulate(cfg, 5, seed=2)
    np.testing.assert_array_equal(m1.boxes, m2.boxes)
    assert not np.array_equal(a[0]["truth"], b[0]["truth"])


# --- line of sight


@pytest.mark.parametrize(
    "a, b, blocked",
    [
        ((30, 50, 15), (70, 50, 0), True),  # through the building
        ((30, 50, 15), (30, 80, 0), False),  # past it
        ((50, 50, 15), (75, 50, 0), True),  # over the roof, but too steep down behind the edge
        ((58, 50, 15), (75, 50, 0), False),  # near the edge: over the roof
        ((30, 50, 25), (90, 50, 12), False),  # entirely above
        ((70, 50, 0), (30, 50, 15), True),  # symmetric
        ((50, 70, 15), (50, 62, 0), False),  # stops in front of the wall
        ((50, 30, 0), (50, 30, 15), False),  # vertical, outside
    ],
)
def test_line_of_sight(a, b, blocked):
    assert crosses(a, b, BOX) == blocked
    assert CityMap(MapConfig(), 0, BOX).visible(a, b) != blocked


def test_line_of_sight_agrees_with_sampling():
    rng, city = np.random.default_rng(0), generate(PRESETS["city"], 0)
    a = np.column_stack([rng.uniform(0, 100, (300, 2)), rng.uniform(0, 30, 300)])
    b = np.column_stack([rng.uniform(0, 100, (300, 2)), np.zeros(300)])
    s = np.linspace(0, 1, 2001)[:, None, None]
    p = a + s * (b - a)
    x = city.boxes
    hit = ((p[..., None, :2] > x[:, :2]) & (p[..., None, :2] < x[:, 2:4])).all(-1)
    hit = (hit & (p[..., 2:3] < x[:, 4])).any(-1).any(0)
    assert (city.visible(a, b) == ~hit).mean() > 0.99  # sampling misses the tiniest cuts


def test_camera_noise_matches_its_covariance():
    cfg = PursuitConfig()
    cam = GroundCamera(0, cfg, generate(PRESETS["open"], 0))
    cam.position = np.array([20.0, 20.0, 15.0])
    x, rng = np.array([40.0, 30.0, 0, 0, 0, 0]), np.random.default_rng(1)
    Z = np.array([cam.measure(x, rng) for _ in range(20_000)])
    np.testing.assert_allclose(Z.mean(0), x[:2], atol=0.03)
    np.testing.assert_allclose(np.cov(Z.T), cam.R_at(x), rtol=0.08)
    assert cam.in_fov(x) and not cam.in_fov([70.0, 70.0])  # out of range


def test_narrow_camera_sees_only_where_it_points():
    cfg = PursuitConfig(PRESETS["open"], fov=90.0)
    cam = GroundCamera(0, cfg, generate(cfg.map, 0))
    cam.position = np.array([150.0, 150.0, 15.0])
    e = Estimate(np.array([150.0, 170.0]), cfg, np.random.default_rng(0))
    cam.aim(e)  # north
    points = np.array([[150.0, 170], [160, 161], [161, 160], [150, 130], [150, 190]])
    assert cam.sees(points).tolist() == [True, True, False, False, False]
    e.cloud = np.column_stack([np.full(9, 130.0), np.full(9, 150.0), np.zeros((9, 2))])
    cam.aim(e)  # west, where the places are
    assert cam.sees(e.cloud[:, :2]).all()


# --- assignment


def test_one_target_per_drone_at_the_least_travel():
    cost = np.array([[1.0, 2.0], [1.5, 9.0]])
    assert assign(cost, [1, 1], {}, 0.0) == {0: [1], 1: [0]}


@pytest.mark.parametrize("n, m", [(3, 5), (5, 5), (2, 7), (1, 4), (4, 3), (7, 5), (9, 2)])
def test_targets_are_split_evenly(n, m):
    rng = np.random.default_rng(n * 10 + m)
    for _ in range(20):
        cost = rng.uniform(0, 100, (n, m))
        cost[0] *= 0.01  # a drone that is close to everything must not take everything
        pairs = assign(cost, rng.uniform(0, 5, m), {}, 8.0)
        load = [len(js) for js in pairs.values()]
        assert {j for js in pairs.values() for j in js} == set(range(m))
        assert min(load) >= 1 and max(load) - min(load) <= (1 if m > n else 0)


def test_spare_drones_support_the_least_certain_target():
    pairs = assign(np.ones((3, 2)), [0.2, 4.0], {}, 0.0)
    assert sorted(js[0] for js in pairs.values()) == [0, 1, 1]


def test_pairs_change_only_for_a_clear_gain():
    before = {0: [0], 1: [1]}
    assert assign(np.array([[10.0, 7.0], [7.0, 10.0]]), [1, 1], before, 8.0) == before
    assert assign(np.array([[30.0, 7.0], [7.0, 30.0]]), [1, 1], before, 8.0) == {0: [1], 1: [0]}


def test_keep_one_target_never_changes_and_leaves_the_rest():
    cfg = PursuitConfig(PRESETS["open"], n_drones=2, n_targets=4, n_steps=80, keep_one=True)
    m, history, _ = simulate(cfg, 0, 1000)
    assert all(h["pairs"] == history[0]["pairs"] for h in history)
    assert [len(js) for js in history[0]["pairs"].values()] == [1, 1]
    assert m["seen_worst"] <= m["seen"]


def test_swaps_count_settled_changes_of_target():
    own, crossed = {0: 0, 1: 1}, {0: 1, 1: 0}
    assert _swaps([own] * 9, 2, 3) == 0
    assert _swaps([own] * 9 + [crossed] * 2 + [own] * 9, 2, 3) == 0  # a flicker
    assert _swaps([own] * 9 + [crossed] * 5, 2, 3) == 2  # both estimates changed target
    assert _swaps([crossed] * 5, 2, 3) == 2  # wrong from the start
    assert _swaps([own] * 3 + [{}] * 5 + [{1: 0}] * 5, 2, 3) == 1


# --- motion


CFG = PursuitConfig()


def test_safe_velocity_stops_before_a_wall_but_lets_drones_leave():
    towards, now = np.array([10.0, 0.0, 0.0]), np.zeros(3)
    v = safe_velocity(towards, np.array([39.0, 50.0, 15.0]), now, BOX, [], CFG)
    assert v[0] <= 1e-9
    v = safe_velocity(-towards, np.array([39.0, 50.0, 15.0]), now, BOX, [], CFG)
    np.testing.assert_array_equal(v, -towards)
    far = safe_velocity(towards, np.array([-30.0, 50.0, 15.0]), now, BOX, [], CFG)
    np.testing.assert_array_equal(far, towards)


def test_safe_velocity_holds_when_squeezed_between_a_wall_and_a_drone():
    """Wall and drone on opposite sides: only sideways is safe."""
    p = np.array([50.0, 60 + CFG.wall_gap + CFG.gap_margin, 15.0])
    u = np.array([0.6, -0.8])  # away from the other drone, and into the wall
    other = np.append(p[:2] - (CFG.drone_gap + CFG.gap_margin) * u, 15.0)
    v = safe_velocity(np.array([-8.0, 0.0, 0.0]), p, np.zeros(3), BOX, [other], CFG)
    assert v[1] > -0.01 and v[:2] @ u > -0.01


def test_distances_are_checked_between_the_time_steps():
    a = np.array
    # two drones swap places in one step: far apart at both ends, touching in the middle
    assert closest_approach(a([0.0, 0]), a([8.0, 0]), a([8.0, 0]), a([0.0, 0])) == 0
    assert closest_approach(a([0.0, 0]), a([8.0, 0]), a([0.0, 3]), a([8.0, 3])) == 3
    # a move through a building, one that cuts a corner, one that passes a corner at 45 deg
    assert wall_distance(a([30.0, 50]), a([70.0, 50]), BOX)[0, 0] == 0
    assert wall_distance(a([38.0, 45]), a([45.0, 38]), BOX)[0, 0] == 0
    np.testing.assert_allclose(wall_distance(a([32.0, 40]), a([40.0, 32]), BOX), 32**0.5)
    np.testing.assert_allclose(wall_distance(a([30.0, 50]), a([35.0, 50]), BOX), 5.0)
    rng = np.random.default_rng(0)  # against dense sampling
    p0, p1 = rng.uniform(20, 80, (2, 200, 2))
    p = p0 + np.linspace(0, 1, 2001)[:, None, None] * (p1 - p0)
    sampled = np.linalg.norm(p - np.clip(p, BOX[0, :2], BOX[0, 2:4]), axis=-1).min(0)
    np.testing.assert_allclose(wall_distance(p0, p1, BOX)[:, 0], sampled, atol=0.05)


@pytest.mark.parametrize(
    "starts, goals, velocities",
    [
        ([(110, 150), (190, 150)], [(230, 150), (70, 150)], [(15, 0), (-15, 0)]),  # head-on
        ([(80, 150), (150, 80)], [(220, 150), (150, 220)], [(15, 0), (0, 15)]),  # crossing
        ([(80, 150), (220, 150)], [(150, 150), (150, 150)], [(0, 0), (0, 0)]),  # same goal
        ([(80, 140), (80, 160)], [(220, 150), (220, 156)], [(0, 0), (0, 0)]),  # converging
    ],
    ids=["head-on", "crossing", "same-goal", "converging"],
)
def test_drones_keep_the_safety_distance(starts, goals, velocities):
    cfg = PursuitConfig(PRESETS["open"])
    planner = Planner(cfg, generate(cfg.map, 0))
    drones = [
        Drone((*p, cfg.altitude), (*v, 0), cfg.v_max, cfg.a_max)
        for p, v in zip(starts, velocities, strict=True)
    ]
    goals, gap = np.array(goals, float), np.inf
    for k in range(250):
        if k % 3 == 0:
            planner.update_routes(drones)
        before = [d.p[:2].copy() for d in drones]
        fly(cfg, planner, drones, goals, np.zeros((2, 2)))
        (a0, b0), (a1, b1) = before, [d.p[:2] for d in drones]
        gap = min(gap, closest_approach(a0, a1, b0, b1))
    assert gap >= cfg.drone_gap
    away = np.linalg.norm([d.p[:2] - g for d, g in zip(drones, goals, strict=True)], axis=1)
    assert away.max() < 4.0  # and they arrive: no deadlock


def test_braking_comes_before_a_sideways_turn():
    """Flying at a wall at the highest safe speed while the goal is far to the side."""
    cfg = replace(CFG, map=PRESETS["open"])
    city = CityMap(cfg.map, 0, np.array([[100.0, 200.0, 200.0, 240.0, 20.0]]))
    planner, drone = Planner(cfg, city), Drone((170, 190, 15), (-13, 5, 0), cfg.v_max, cfg.a_max)
    planner.update_routes([drone])
    for _ in range(40):
        before = drone.p[:2].copy()
        fly(cfg, planner, [drone], np.array([[280.0, 190.0]]), np.zeros((1, 2)))
        assert wall_distance(before, drone.p[:2], city.boxes).min() >= cfg.wall_gap


def test_drones_stay_apart_when_their_targets_meet():
    """Two targets drive to the same point, wait there side by side and part again."""
    cfg = PursuitConfig(PRESETS["open"], n_drones=2, n_targets=2, n_steps=400)
    t = cfg.dt * np.arange(cfg.n_steps + 1)
    x = np.interp(t, [0, 12, 25, 40], [60.0, 1.0, 1.0, 80.0])
    y = np.full_like(t, 170.0)
    targets = []
    for i, side in enumerate((-1, 1)):
        states = [150 + side * x, y, 0 * t, side * np.gradient(x, t), 0 * t, 0 * t]
        targets.append(TargetTruth(i, 0, np.column_stack(states)))
    m, history, _ = simulate(cfg, 0, 0, targets=targets)
    assert m["violations"] == 0 and m["min_drone_gap"] >= cfg.drone_gap
    truth, drones = history[180]["truth"], history[180]["drones"]
    assert np.linalg.norm(truth[0] - truth[1]) < 2.5  # they did meet, with both drones there
    assert np.linalg.norm(drones[:, :2] - truth[0, :2], axis=1).max() < 25


def test_targets_drive_on_the_streets_and_slow_down_in_turns():
    cfg = PursuitConfig(map=PRESETS["city"])
    city = generate(cfg.map, 2)
    for t in target_routes(cfg, city, np.random.default_rng(0)):
        xy = t.states[:, :2]
        assert np.linalg.norm(xy[0] - cfg.map.size / 2) <= cfg.start_radius
        assert not inside(xy, city.boxes, 0.5).any()
        speed = np.linalg.norm(np.diff(xy, axis=0), axis=1) / cfg.dt
        assert speed.max() <= cfg.target_speed[1] + 1e-6
        assert np.median(speed) >= cfg.target_speed[0] - 0.5
        v = np.diff(xy, axis=0) / cfg.dt
        bend = np.abs(v[1:, 0] * v[:-1, 1] - v[1:, 1] * v[:-1, 0]) / cfg.dt
        sideways = bend / np.maximum(speed[:-1], 0.5)
        assert np.quantile(sideways, 0.99) < 1.3 * cfg.turn_accel
        turning, straight = speed[:-1][sideways > 2], speed[:-1][sideways < 0.5]
        assert len(turning) and turning.mean() < 0.9 * straight.mean()


@pytest.mark.parametrize("n_drones, n_targets", [(3, 5), (5, 5), (7, 5)])
def test_no_violations_and_targets_are_followed(n_drones, n_targets):
    cfg = PursuitConfig(PRESETS["city"], n_drones, n_targets, n_steps=250)
    m, history, city = simulate(cfg, map_seed=1000, seed=1000)
    assert m["collisions"] == 0 and m["violations"] == 0
    assert m["min_drone_gap"] >= cfg.drone_gap and m["min_wall_gap"] >= cfg.wall_gap
    seen = np.mean([h["sees"].any(axis=0).sum() for h in history[100:]])
    assert seen > 0.5 * min(n_drones, n_targets)


def test_a_drone_keeps_its_standoff_and_moves_with_the_target():
    cfg = PursuitConfig(PRESETS["open"], n_drones=1, n_targets=1, n_steps=400)
    history = simulate(cfg, 0, 1000)[1][150:]
    p = np.array([h["drones"][0, :2] for h in history])
    d = np.linalg.norm(p - [h["truth"][0, :2] for h in history], axis=1)
    assert 10 < d.mean() < 15 and ((d > 8) & (d < 17)).mean() > 0.95
    speed = np.linalg.norm(np.diff(p, axis=0), axis=1) / cfg.dt
    assert (speed < 1.0).mean() < 0.05


def test_a_lost_target_is_ruled_out_where_cameras_look():
    cfg = PursuitConfig(PRESETS["open"])
    city = generate(cfg.map, 0)
    e = Estimate(np.array([150.0, 150.0]), cfg, np.random.default_rng(0))
    cam = GroundCamera(0, cfg, city)
    cam.position = np.array([130.0, 150.0, 15.0])
    for _ in range(60):
        e.search(city, [cam])
    assert (np.linalg.norm(e.cloud[:, :2] - [130, 150], axis=1) > 35).mean() > 0.8
    assert e.x[0] > 160 and e.spread > 3 * cfg.cue_sigma


def test_runs_are_reproducible_and_methods_share_targets():
    cfg = PursuitConfig(n_drones=2, n_targets=2, n_steps=60)
    (a, ha, _), (b, _, _) = simulate(cfg, 1, 1), simulate(cfg, 1, 1)
    np.testing.assert_equal(a, b)
    other = simulate(replace(cfg, method="nearest"), 1, 1)[1]
    np.testing.assert_array_equal(ha[-1]["truth"], other[-1]["truth"])


def test_decisions_do_not_use_the_true_positions():
    """Without detections, a slow and a fast target with the same cue get the same flight."""
    cfg = PursuitConfig(PRESETS["open"], n_drones=2, n_targets=1, n_steps=60, pd=0, false_rate=0)
    t = cfg.dt * np.arange(cfg.n_steps + 1)
    runs = []
    for v in (1.5, 8.0):  # same start, so the same cue
        states = np.column_stack([180 + v * t, 170 + 0 * t, 0 * t, v + 0 * t, 0 * t, 0 * t])
        runs.append(simulate(cfg, 1, 1, targets=[TargetTruth(0, 0, states)])[1][-1])
    assert np.linalg.norm(runs[0]["truth"] - runs[1]["truth"]) > 30  # the worlds differ
    np.testing.assert_array_equal(runs[0]["drones"], runs[1]["drones"])


# --- demo


def test_urban_demo_end_to_end(tmp_path, capsys):
    out = tmp_path / "urban.gif"
    argv = "demo --scenario urban --drones 2 --targets 2 --steps 40 --no-open --out".split()
    main([*argv, str(out)])
    text = capsys.readouterr().out
    assert str(out) in text and "Targets in view:" in text and "Collisions:       0" in text
    assert "Safety violations: 0" in text
    with Image.open(out) as gif:
        assert gif.n_frames > 10


def test_slow_drones_get_a_warning(tmp_path, capsys):
    argv = "demo --scenario urban --drones 1 --targets 1 --steps 37 --no-open --drone-speed".split()
    main([*argv, "11", "--out", str(tmp_path / "a.gif")])
    assert "less than 1.5 times faster" in capsys.readouterr().err
    main([*argv, "12", "--out", str(tmp_path / "b.gif")])
    assert "Warning" not in capsys.readouterr().err
