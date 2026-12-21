import numpy as np
import pytest

from swarmtrack.experiments.runner import Config, run_once
from swarmtrack.experiments.scenarios import COMM, swarm
from swarmtrack.experiments.sweep import sweep, sweep_table


def test_swarm_builder():
    cfg = swarm(Config(), n_drones=4, n_targets=5, comm="medium")
    assert cfg.n_targets == 5 and len(cfg.platforms) == 5
    assert (cfg.decentralized.comm_range, cfg.decentralized.dropout) == COMM["medium"]
    ring = np.array([p.position for p in cfg.platforms[1:]])
    np.testing.assert_allclose(np.hypot(ring[:, 0] - 4000, ring[:, 1] - 3000), 6000.0)
    assert swarm(Config(), comm="central").decentralized is None


@pytest.mark.slow
def test_tiny_swarm_sweep():
    grid = {"n_drones": (2, 3), "comm": ("central", "poor")}
    cells = sweep(Config(n_steps=40), grid, 3, 2000, build=lambda b, **p: swarm(b, **p))
    rows = sweep_table(cells)
    assert len(cells) == 4 and all(len(r) == 3 for _, r in cells)
    assert {r["metric"] for r in rows} >= {"ospa", "min_separation"}
    assert all(np.isfinite(r["mean"]) for r in rows if r["metric"] == "ospa")
    assert run_once(swarm(Config(n_steps=40), 2, comm="perfect"), 0)["min_separation"] > 50
