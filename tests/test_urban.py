"""Urban pursuit: maps, line of sight, assignment, avoidance and the demo."""

from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

from swarmtrack.cli import main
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
    GroundCamera,
    PursuitConfig,
    assign,
    safe_velocity,
    simulate,
    target_routes,
)

BOX = np.array([[40.0, 40.0, 60.0, 60.0, 10.0]])  # 20 x 20 m, 10 m high


# --- maps


@pytest.mark.parametrize("preset", PRESETS)
def test_same_map_seed_same_map(preset):
    a, b = generate(PRESETS[preset], 3), generate(PRESETS[preset], 3)
    np.testing.assert_array_equal(a.boxes, b.boxes)
    if preset != "open":
        assert not np.array_equal(a.boxes, generate(PRESETS[preset], 4).boxes)


@pytest.mark.parametrize("cfg", [*PRESETS.values(), MapConfig(density=0.2, size=140.0)])
def test_maps_keep_their_density_gaps_and_connected_streets(cfg):
    for seed in range(8):
        city = generate(cfg, seed)
        b = city.boxes
        assert abs(city.density - cfg.density) <= DENSITY_TOL
        assert (b[:, :2] >= cfg.street).all() and (b[:, 2:4] <= cfg.size - cfg.street).all()
        for i in range(len(b)):
            for j in range(i):  # apart by a street in x or in y
                gap = np.maximum(b[i, :2] - b[j, 2:4], b[j, :2] - b[i, 2:4])
                assert gap.max() >= cfg.street - 1e-9
        dist, _ = city.streets.routes_from((1.0, 1.0))
        assert np.isfinite(dist[city.streets.free]).all()  # every start and goal is reachable


def test_suburb_has_about_eight_to_ten_buildings_of_different_heights():
    maps = [generate(PRESETS["suburb"], s) for s in range(20)]
    assert 8 <= np.mean([len(m.boxes) for m in maps]) <= 10
    assert all(np.ptp(m.boxes[:, 4]) > 1 for m in maps)


def test_too_dense_maps_fail_clearly():
    with pytest.raises(ValueError, match="density 0.6 is too high"):
        generate(MapConfig(density=0.6), 0, attempts=3)
    with pytest.raises(ValueError, match="do not fit"):
        generate(MapConfig(building_size=(95.0, 99.0)), 0)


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


# --- motion


def test_safe_velocity_stops_before_a_wall_but_lets_drones_leave():
    towards, now = np.array([10.0, 0.0, 0.0]), np.zeros(3)
    v = safe_velocity(towards, np.array([39.0, 50.0, 15.0]), now, BOX, [], 8.0)
    assert v[0] <= 1e-9
    v = safe_velocity(-towards, np.array([39.0, 50.0, 15.0]), now, BOX, [], 8.0)
    np.testing.assert_array_equal(v, -towards)
    far = safe_velocity(towards, np.array([10.0, 50.0, 15.0]), now, BOX, [], 8.0)
    np.testing.assert_array_equal(far, towards)


def test_targets_walk_on_the_streets_at_their_speed():
    cfg = PursuitConfig(map=PRESETS["city"], n_steps=600)
    city = generate(cfg.map, 2)
    for t in target_routes(cfg, city, np.random.default_rng(0)):
        xy = t.states[:, :2]
        assert not inside(xy, city.boxes, 0.5).any()
        steps = np.linalg.norm(np.diff(xy, axis=0), axis=1) / cfg.dt
        assert steps.max() <= cfg.target_speed[1] + 1e-6  # corners are cut, never faster
        assert np.median(steps) >= cfg.target_speed[0] - 1e-6


@pytest.mark.parametrize("n_drones, n_targets", [(3, 5), (5, 5), (7, 5)])
def test_no_collisions_and_targets_are_found(n_drones, n_targets):
    cfg = PursuitConfig(PRESETS["city"], n_drones, n_targets, n_steps=200)
    m, history, city = simulate(cfg, map_seed=1000, seed=1000)
    assert m["collisions"] == 0 and m["min_drone_gap"] > 1.0 and m["min_wall_gap"] > 0.3
    assert history[-1]["sees"].any(axis=0).sum() >= 3


def test_runs_are_reproducible_and_methods_share_targets():
    cfg = PursuitConfig(n_drones=2, n_targets=2, n_steps=60)
    (a, ha, _), (b, _, _) = simulate(cfg, 1, 1), simulate(cfg, 1, 1)
    np.testing.assert_equal(a, b)
    other = simulate(replace(cfg, method="nearest"), 1, 1)[1]
    np.testing.assert_array_equal(ha[-1]["truth"], other[-1]["truth"])


def test_decisions_do_not_use_the_true_positions():
    """Without detections, a slow and a fast target with the same cue get the same flight."""
    cfg = PursuitConfig(n_drones=2, n_targets=1, n_steps=60, pd=0.0, false_rate=0.0)
    slow = simulate(replace(cfg, target_speed=(1.5, 1.5)), 1, 1)[1]
    fast = simulate(replace(cfg, target_speed=(3.0, 3.0)), 1, 1)[1]
    assert np.linalg.norm(slow[-1]["truth"] - fast[-1]["truth"]) > 3.0  # the worlds differ
    np.testing.assert_array_equal(slow[-1]["drones"], fast[-1]["drones"])


# --- demo


def test_urban_demo_end_to_end(tmp_path, capsys):
    out = tmp_path / "urban.gif"
    argv = "demo --scenario urban --drones 2 --targets 2 --steps 40 --no-open --out".split()
    main([*argv, str(out)])
    text = capsys.readouterr().out
    assert str(out) in text and "Targets in view:" in text and "Collisions:       0" in text
    with Image.open(out) as gif:
        assert gif.n_frames > 10
