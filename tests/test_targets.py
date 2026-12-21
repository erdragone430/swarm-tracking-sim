import numpy as np
import pytest

from swarmtrack.world.targets import MIN_SCENARIO_STEPS, simulate_scenario


def test_min_scenario_steps_is_tight():
    # At the minimum length, scenarios build for many seeds (the latest birth step
    # is hit often with 5 targets x 200 seeds) ...
    for seed in range(200):
        simulate_scenario(5, MIN_SCENARIO_STEPS, 1.0, 0.5, np.random.default_rng(seed))
    assert MIN_SCENARIO_STEPS == 37


@pytest.mark.parametrize("n_steps", [0, 1, 20, MIN_SCENARIO_STEPS - 1])
def test_too_short_scenario_raises_clear_error(n_steps):
    with pytest.raises(ValueError, match="too short"):
        simulate_scenario(3, n_steps, 1.0, 0.5, np.random.default_rng(0))
