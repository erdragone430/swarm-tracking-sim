from dataclasses import replace

import numpy as np
import pytest

from swarmtrack.experiments.config_io import load_config
from swarmtrack.experiments.runner import (
    Config,
    DecentralizedConfig,
    PlatformConfig,
    SensorConfig,
    run_once,
    simulate,
)


def _two_radars(**dc):
    """Two static radar platforms, each a node with its own tracker."""
    platforms = (
        PlatformConfig("a", (0.0, 0.0, 0.0), sensors=(SensorConfig(),)),
        PlatformConfig("b", (8000.0, 0.0, 0.0), sensors=(SensorConfig(),)),
    )
    return Config(n_steps=50, platforms=platforms, decentralized=DecentralizedConfig(**dc))


def test_local_trackers_run_inside_the_loop():
    m, hist = simulate(_two_radars(), 0, record=True)
    assert np.isfinite(m["ospa"]) and m["continuity"] > 0.5  # both nodes track on their own
    full = ~np.eye(2, dtype=bool)
    assert all(np.array_equal(h["comm"], full) for h in hist)  # range inf, dropout 0


def test_out_of_range_nodes_cannot_talk():
    _, hist = simulate(_two_radars(comm_range=5000.0), 0, record=True)
    assert not any(h["comm"].any() for h in hist)


def test_decentralized_is_reproducible_and_streams_are_separate():
    a, b = run_once(_two_radars(dropout=0.3), 1), run_once(_two_radars(dropout=0.3), 1)
    assert a == b
    # dropout only changes the comm stream; without fusion the local tracking is unchanged
    assert run_once(_two_radars(dropout=0.0), 1) == a


def test_decentralized_needs_platforms():
    with pytest.raises(ValueError):
        run_once(Config(decentralized=DecentralizedConfig()), 0)


def test_drone_nodes_run_in_closed_loop():
    cfg = replace(load_config("configs/drones.toml"), n_steps=40)
    m = run_once(replace(cfg, decentralized=DecentralizedConfig()), 0)
    assert np.isfinite(m["ospa"]) and m["min_separation"] > 50.0
