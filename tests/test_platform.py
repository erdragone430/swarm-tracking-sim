from dataclasses import replace

import numpy as np
import pytest

from swarmtrack.experiments.runner import Config, PlatformConfig, SensorConfig, run_once
from swarmtrack.sensing.camera import CameraSensor
from swarmtrack.sensing.platform import Platform, SteerableSensor
from swarmtrack.sensing.radar_sensor import RadarSensor
from swarmtrack.sensing.scan import generate_scan
from swarmtrack.world.targets import TargetTruth


def test_sensor_inherits_platform_pose():
    radar = RadarSensor(20.0, 0.005, 0.005)
    cam = CameraSensor(0.001, boresight=(0.3, 0.1))  # boresight relative to the heading
    beam = SteerableSensor(RadarSensor(20.0, 0.005, 0.005))
    p = Platform("p0", (100.0, 200.0, 50.0), heading=1.0, sensors=[radar, cam, beam])
    for s in (radar, cam, beam):
        np.testing.assert_array_equal(s.position, [100.0, 200.0, 50.0])
    assert cam.boresight == pytest.approx((1.3, 0.1))
    p.set_pose((0.0, 0.0, 10.0), heading=3.0)
    np.testing.assert_array_equal(beam.position, [0.0, 0.0, 10.0])
    assert cam.boresight[0] == pytest.approx(3.3 - 2 * np.pi)  # wrapped
    radar.position[0] = 5.0  # sensors hold copies, not the platform's array
    assert p.position[0] == 0.0


def _target(i, pos):
    return TargetTruth(id=i, birth_step=0, states=np.array([[*pos, 0.0, 0.0, 0.0]], float))


def test_capacity_limits_observations():
    beam = SteerableSensor(RadarSensor(20.0, 0.005, 0.005, pd=1.0), capacity=1)
    targets = [_target(i, p) for i, p in enumerate([(3000, 0, 500), (0, 3000, 500), (-3000, 0, 9)])]
    with pytest.raises(ValueError):
        beam.point_at([(3000, 0, 500), (0, 3000, 500)])
    rng = np.random.default_rng(0)
    Z, origin = generate_scan(beam, targets, 0, rng)
    assert len(Z) == 0  # not pointed anywhere yet
    beam.point_at([(2990.0, 30.0, 505.0)])  # e.g. a predicted track position
    Z, origin = generate_scan(beam, targets, 0, rng)
    assert list(origin) == [0]
    assert beam.in_fov(targets[0].states[0]) and not beam.in_fov(targets[1].states[0])


def test_steerable_clutter_is_thinned_to_the_beam():
    base = RadarSensor(20.0, 0.005, 0.005, clutter_rate=2000.0, bounds=(500, 8000, 0, 1))
    beam = SteerableSensor(base, capacity=2, beam_half_width=0.2)
    beam.point_at([(3000, 0, 1000), (0, -3000, 1000)])
    C = beam.clutter(np.random.default_rng(1))
    assert 0 < len(C) < 2000
    d = [base.to_cartesian(z) for z in C]
    assert all(beam.in_fov(np.r_[x, 0, 0, 0]) for x in d)
    assert beam.clutter_density() == base.clutter_density()  # thinning keeps the density


def test_run_once_with_static_platform_gives_the_baseline():
    base = run_once(Config(), 3)
    with_platform = run_once(Config(platforms=(PlatformConfig(),)), 3)
    assert with_platform == base  # bitwise


def test_camera_boresight_is_relative_to_the_platform_heading():
    cam = dict(kind="camera", position=(8000.0, -2000.0, 0.0), sigma_ang=0.001)
    absolute = Config(sensors=(SensorConfig(), SensorConfig(**cam, boresight=(1.97, 0.23))))
    mounted = Config(
        platforms=(
            PlatformConfig("p0", (0.0, 0.0, 0.0), 0.0, (SensorConfig(),)),
            PlatformConfig(
                "p1", (8000.0, -2000.0, 0.0), 1.5, (SensorConfig(**cam, boresight=(0.47, 0.23)),)
            ),
        )
    )
    a, b = run_once(replace(absolute, n_steps=40), 0), run_once(replace(mounted, n_steps=40), 0)
    assert b == pytest.approx(a, rel=1e-12, nan_ok=True)


def test_sensors_and_platforms_are_exclusive():
    with pytest.raises(ValueError):
        run_once(Config(sensors=(SensorConfig(),), platforms=(PlatformConfig(),)), 0)


def test_platforms_from_toml(tmp_path):
    from swarmtrack.experiments.config_io import load_config

    f = tmp_path / "p.toml"
    f.write_text(
        '[[platforms]]\nid = "p0"\nposition = [0.0, 0.0, 0.0]\nheading = 0.5\n'
        '[[platforms.sensors]]\nkind = "camera"\nboresight = [0.1, 0.2]\n'
    )
    cfg = load_config(f)
    assert cfg.platforms[0].heading == 0.5
    assert cfg.platforms[0].sensors[0] == SensorConfig(kind="camera", boresight=(0.1, 0.2))
