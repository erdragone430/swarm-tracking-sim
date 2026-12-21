import numpy as np
import pytest

from swarmtrack.control.drone import Drone, goto, orbit

DT = 0.1


def test_limits_respected():
    rng = np.random.default_rng(0)
    d = Drone((0, 0, 0), v_max=20.0, a_max=3.0)
    for _ in range(2000):
        a = d.step(rng.normal(0, 50, 3), DT)  # wild commands
        assert np.linalg.norm(a) <= 3.0 + 1e-12
        assert np.linalg.norm(d.v) <= 20.0 + 1e-12
    for target in [(5000, 0, 0), (-300, 800, 100), (0, 0, 0)]:
        for _ in range(3000):
            v_before = d.v.copy()
            d.step(goto(d, target), DT)
            assert np.linalg.norm(d.v) <= 20.0 + 1e-12
            assert np.linalg.norm(d.v - v_before) / DT <= 3.0 + 1e-9


@pytest.mark.parametrize("target", [(1000.0, 0.0, 0.0), (-2000.0, 1500.0, 300.0), (3.0, -2.0, 1.0)])
def test_waypoint_converges(target):
    d = Drone((0, 0, 0), velocity=(10, -5, 0), v_max=30.0, a_max=5.0)
    for _ in range(int(300 / DT)):
        d.step(goto(d, target), DT)
    assert np.linalg.norm(d.p - target) < 1.0
    assert np.linalg.norm(d.v) < 0.5


def test_orbit_radius():
    center, radius = np.array([1000.0, -500.0, 200.0]), 400.0
    d = Drone((0, 0, 0), v_max=30.0, a_max=5.0)
    errors = []
    for _ in range(int(600 / DT)):
        d.step(orbit(d, center, radius, speed=20.0), DT)
        rel = d.p - center
        errors.append(abs(np.hypot(rel[0], rel[1]) - radius))
    late = np.array(errors[-int(100 / DT) :])  # last 100 s
    assert late.max() < 2.0
    assert abs(d.p[2] - center[2]) < 1.0
    assert np.linalg.norm(d.v) == pytest.approx(20.0, abs=0.5)


def _orbiting_radar(controller="orbit"):
    from swarmtrack.experiments.runner import Config, DroneConfig, PlatformConfig

    drone = DroneConfig(controller=controller, center=(0.0, 0.0, 0.0), radius=500.0, speed=25.0)
    return Config(n_steps=60, platforms=(PlatformConfig("uav0", (500.0, 0.0, 0.0), drone=drone),))


def test_sensor_positions_follow_the_drone():
    from swarmtrack.experiments.runner import simulate

    _, hist = simulate(_orbiting_radar(), 0, record=True)
    pos = np.array([h["platforms"]["uav0"] for h in hist])
    assert np.ptp(pos[:, 0]) > 500  # it really moves
    rho = np.hypot(pos[20:, 0], pos[20:, 1])
    assert np.all(np.abs(rho - 500.0) < 2.0)
    n_checked = 0
    for h in hist:  # every detection's range is measured from where the drone is now
        for z, o in zip(h["Z"], h["origin"], strict=True):
            if o >= 0:
                true_r = np.linalg.norm(h["truth"][o][:3] - h["platforms"]["uav0"])
                assert abs(z[0] - true_r) < 5 * 20.0
                n_checked += 1
    assert n_checked > 50


def test_hovering_drone_equals_static_platform():
    from dataclasses import replace

    from swarmtrack.experiments.runner import run_once

    hover = _orbiting_radar("hold")
    static = replace(hover, platforms=(replace(hover.platforms[0], drone=None),))
    assert run_once(hover, 1) == run_once(static, 1)


def test_drone_from_toml(tmp_path):
    from swarmtrack.experiments.config_io import load_config

    f = tmp_path / "d.toml"
    f.write_text(
        '[[platforms]]\nid = "uav0"\nposition = [500.0, 0.0, 0.0]\n'
        '[platforms.drone]\ncontroller = "orbit"\ncenter = [0.0, 0.0, 0.0]\nradius = 500.0\n'
        '[[platforms.sensors]]\nkind = "radar"\n'
    )
    cfg = load_config(f)
    assert cfg.platforms[0].drone.controller == "orbit"
    assert cfg.platforms[0].drone.center == (0.0, 0.0, 0.0)
