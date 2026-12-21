from dataclasses import dataclass

import numpy as np

from swarmtrack.estimation.models import cv_F


@dataclass
class TargetTruth:
    id: int
    birth_step: int
    states: np.ndarray

    def state_at(self, k):
        """State at step k, or None if the target does not exist at k."""
        i = k - self.birth_step
        if 0 <= i < len(self.states):
            return self.states[i]
        return None


def simulate_cv_target(x0, dt, n_steps, q, rng):
    """True trajectory of a nearly-constant-velocity target (random white acceleration).

    Returns an array (n_steps + 1, 6): the state at each step.
    """
    F = cv_F(dt)
    states = np.empty((n_steps + 1, 6))
    states[0] = x0
    for k in range(n_steps):
        a = np.sqrt(q) * rng.standard_normal(3)
        noise = np.concatenate([dt**2 / 2 * a, dt * a])
        states[k + 1] = F @ states[k] + noise
    return states


MIN_LIFE = 20  # minimum target lifetime in steps
# The latest birth is n_steps // 2 - 1 and must still leave MIN_LIFE steps,
# i.e. ceil(n_steps / 2) >= MIN_LIFE - 1.
MIN_SCENARIO_STEPS = 2 * (MIN_LIFE - 1) - 1  # = 37


def simulate_scenario(
    n_targets, n_steps, dt, q, rng, birth_pos=(4000, 3000, 1500), birth_vel=(60, 40, 0)
):
    """Targets born uniformly in [0, n_steps // 2), each living at least MIN_LIFE steps.

    Raises ValueError if n_steps is too short for every possible birth step to fit
    MIN_LIFE steps before the end of the scenario (n_steps < MIN_SCENARIO_STEPS).
    """
    if n_steps < MIN_SCENARIO_STEPS:
        raise ValueError(
            f"n_steps={n_steps} is too short: need n_steps >= {MIN_SCENARIO_STEPS} so that a "
            f"target born as late as step n_steps // 2 - 1 can live {MIN_LIFE} steps"
        )
    targets = []
    for i in range(n_targets):
        birth = rng.integers(0, n_steps // 2)
        life = rng.integers(MIN_LIFE, n_steps - birth + 1)
        pos = rng.normal(birth_pos, 300)
        vel = rng.normal(birth_vel, 10)
        x0 = np.concatenate([pos, vel])
        states = simulate_cv_target(x0, dt, life, q, rng)
        targets.append(TargetTruth(i, birth, states))
    return targets
