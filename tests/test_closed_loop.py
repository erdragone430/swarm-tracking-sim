from dataclasses import replace

import numpy as np

from swarmtrack.experiments.closed_loop import run_closed_loop
from swarmtrack.experiments.config_io import load_config
from swarmtrack.experiments.runner import DroneConfig, PlatformConfig, run_once


def _equal(a, b):
    """Deep equality for nested dicts/lists/tuples with numpy arrays and NaNs."""
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_equal(a[k], b[k]) for k in a)
    if isinstance(a, list | tuple):
        return len(a) == len(b) and all(_equal(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, np.ndarray):
        return np.array_equal(a, b, equal_nan=True)
    if isinstance(a, float) and np.isnan(a):
        return isinstance(b, float) and np.isnan(b)
    return a == b


def test_closed_loop_reproducible():
    cfg = replace(load_config("configs/drones.toml"), n_steps=40)
    a, b = run_closed_loop(cfg, 3), run_closed_loop(cfg, 3)
    assert _equal(a, b)
    c = run_closed_loop(cfg, 4)
    assert not _equal(a["metrics"], c["metrics"])
    assert a["history"][10]["beams"]  # beams are recorded


def test_closed_loop_static_equals_open_loop():
    """Drones that hold their position reproduce the T12b open-loop run bitwise."""
    beams = replace(load_config("configs/beams.toml"), n_steps=60)
    hold = DroneConfig(controller="hold")
    platforms = tuple(
        PlatformConfig(f"p{i}", sc.position, 0.0, (sc,), drone=hold if sc.capacity else None)
        for i, sc in enumerate(beams.sensors)
    )
    closed = replace(beams, sensors=None, platforms=platforms)
    for seed in range(3):
        m = run_closed_loop(closed, seed)["metrics"]
        assert m.pop("min_separation") > 1000.0  # two hovering drones, 8 km apart
        assert m == run_once(beams, seed)
