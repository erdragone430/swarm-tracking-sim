import json

import numpy as np
import pytest

from swarmtrack.estimation.models import ct_F, cv_F
from swarmtrack.experiments.config_io import config_from_dict
from swarmtrack.experiments.results import config_to_dict
from swarmtrack.experiments.runner import Config, run_many
from swarmtrack.world.targets import (
    ACCEL,
    CV,
    TURN,
    ManeuverConfig,
    simulate_maneuvering_target,
    simulate_scenario,
)

X0 = np.array([4000.0, 3000.0, 1500.0, 60.0, 40.0, 2.0])
ONLY_TURNS = ManeuverConfig(p_turn=1.0, p_accel=0.0, segment_steps=(50, 50))
ONLY_ACCEL = ManeuverConfig(p_turn=0.0, p_accel=1.0, segment_steps=(50, 50))


def _heading(states):
    return np.unwrap(np.arctan2(states[:, 4], states[:, 3]))


def test_ct_F_reduces_to_cv():
    np.testing.assert_allclose(ct_F(1.0, 1e-12), cv_F(1.0))
    np.testing.assert_allclose(ct_F(0.5, 1e-5), cv_F(0.5), atol=1e-5)


def test_ct_preserves_speed_and_heading_rate():
    states, modes = simulate_maneuvering_target(
        X0, 1.0, 40, 0.0, np.random.default_rng(0), ONLY_TURNS
    )
    assert np.all(modes == TURN)
    speed = np.linalg.norm(states[:, 3:5], axis=1)
    np.testing.assert_allclose(speed, speed[0], rtol=1e-9)
    rate = np.diff(_heading(states))
    assert np.allclose(rate, rate[0], atol=1e-9)
    assert 0.05 <= abs(rate[0]) <= 0.15
    np.testing.assert_allclose(states[:, 5], X0[5])  # vertical velocity unchanged


def test_ct_position_is_arc():
    # A turn of 2*pi/omega seconds brings the target back to its start in x-y.
    omega = 2 * np.pi / 20
    x = X0.copy()
    for _ in range(20):
        x = ct_F(1.0, omega) @ x
    np.testing.assert_allclose(x[:2], X0[:2], atol=1e-8)


def test_ca_segment_constant_along_track_acceleration():
    states, modes = simulate_maneuvering_target(
        X0,
        1.0,
        10,
        0.0,
        np.random.default_rng(1),
        ONLY_ACCEL,  # stays in speed band
    )
    assert np.all(modes == ACCEL)
    acc = np.diff(states[:, 3:], axis=0)
    assert np.allclose(acc, acc[0], atol=1e-9)
    assert 1.0 <= np.linalg.norm(acc[0]) <= 4.0
    direction = X0[3:] / np.linalg.norm(X0[3:])
    assert abs(abs(acc[0] @ direction) - np.linalg.norm(acc[0])) < 1e-9  # along the track


def test_cv_mode_with_no_maneuvers():
    m = ManeuverConfig(p_turn=0.0, p_accel=0.0)
    _, modes = simulate_maneuvering_target(X0, 1.0, 30, 0.5, np.random.default_rng(2), m)
    assert np.all(modes == CV)


def test_maneuver_off_matches_cv_bitwise():
    a = simulate_scenario(3, 60, 1.0, 0.5, np.random.default_rng(3))
    b = simulate_scenario(3, 60, 1.0, 0.5, np.random.default_rng(3), maneuver=None)
    for ta, tb in zip(a, b, strict=True):
        assert np.array_equal(ta.states, tb.states) and tb.modes is None


def test_maneuver_config_from_toml_dict_and_json():
    cfg = config_from_dict({"maneuver": {"p_turn": 0.7, "omega_range": [0.1, 0.2]}})
    assert cfg.maneuver == ManeuverConfig(p_turn=0.7, omega_range=(0.1, 0.2))
    json.dumps(config_to_dict(cfg))  # serializable for result files


def test_run_once_with_maneuvers_is_harder():
    """Sanity: a CV tracker does worse when the targets maneuver (same seeds)."""
    base = Config(n_steps=60)
    hard = Config(n_steps=60, maneuver=ManeuverConfig(omega_range=(0.1, 0.2)))
    ospa = [np.mean([r["ospa"] for r in run_many(c, 8, 0, n_jobs=1)]) for c in (base, hard)]
    assert ospa[1] > ospa[0]


@pytest.mark.parametrize("seed", range(5))
def test_scenario_with_maneuvers_builds(seed):
    targets = simulate_scenario(
        3, 100, 1.0, 0.5, np.random.default_rng(seed), maneuver=ManeuverConfig()
    )
    for t in targets:
        assert len(t.modes) == len(t.states) - 1


def test_braking_never_stops_or_reverses():
    brake = ManeuverConfig(p_turn=0.0, p_accel=1.0, segment_steps=(60, 60), accel_range=(4.0, 4.0))
    for seed in range(20):
        states, _ = simulate_maneuvering_target(
            X0, 1.0, 60, 0.0, np.random.default_rng(seed), brake
        )
        speed = np.linalg.norm(states[:, 3:], axis=1)
        assert speed.min() > 20.0 - 4.0 - 1e-9  # at most one step past the lower bound
        assert speed.max() < 150.0 + 4.0 + 1e-9
        assert np.all(states[1:, 3:] @ X0[3:] > 0)  # never reverses


def test_mixed_fraction_of_maneuvering_targets():
    import numpy as np

    from swarmtrack.world.targets import ManeuverConfig, simulate_scenario

    def n_maneuvering(fraction, seed):
        ts = simulate_scenario(
            40,
            60,
            1.0,
            0.5,
            np.random.default_rng(seed),
            maneuver=ManeuverConfig(fraction=fraction),
        )
        return sum(t.modes is not None for t in ts)

    assert n_maneuvering(1.0, 0) == 40
    assert n_maneuvering(0.0, 0) == 0
    assert 10 < n_maneuvering(0.5, 0) < 30
