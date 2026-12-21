from dataclasses import dataclass

import numpy as np

from swarmtrack.estimation.models import ct_F, cv_F


@dataclass
class TargetTruth:
    id: int
    birth_step: int
    states: np.ndarray
    modes: np.ndarray | None = None  # per transition: 0 = CV, 1 = turn, 2 = accel (or None)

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


CV, TURN, ACCEL = 0, 1, 2


@dataclass(frozen=True)
class ManeuverConfig:
    """Random maneuver segments for the truth generator.

    Each segment lasts a uniform number of steps in ``segment_steps`` and is a
    coordinated turn with probability ``p_turn`` (|omega| uniform in ``omega_range``
    rad/s, random sign), a constant along-track acceleration with probability
    ``p_accel`` (|a| uniform in ``accel_range`` m/s^2, random sign), and constant
    velocity otherwise. Process noise q is added on top in every segment.
    An acceleration segment stops accelerating (continues at constant velocity) once the
    speed leaves ``speed_range``, so braking never stops or reverses a target.
    ``fraction``: probability that a target maneuvers at all; the others fly the
    nearly-constant-velocity generator (mixed scenarios). With 1.0 no extra random
    number is drawn, so maneuvering scenarios stay bitwise reproducible.
    """

    p_turn: float = 0.5
    p_accel: float = 0.2
    segment_steps: tuple = (10, 30)
    omega_range: tuple = (0.05, 0.15)
    accel_range: tuple = (1.0, 4.0)
    speed_range: tuple = (20.0, 150.0)
    fraction: float = 1.0  # probability that a target maneuvers (mixed scenarios)


def simulate_maneuvering_target(x0, dt, n_steps, q, rng, m):
    """Trajectory made of CV / coordinated-turn / constant-acceleration segments.

    Returns (states (n_steps + 1, 6), modes (n_steps,)) where modes[k] is the segment
    kind of the transition k -> k + 1.
    """
    states = np.empty((n_steps + 1, 6))
    modes = np.empty(n_steps, dtype=int)
    states[0] = x0
    k = 0
    while k < n_steps:
        length = int(rng.integers(m.segment_steps[0], m.segment_steps[1] + 1))
        u = rng.random()
        if u < m.p_turn:
            mode, F = TURN, ct_F(dt, rng.uniform(*m.omega_range) * rng.choice([-1.0, 1.0]))
            acc = np.zeros(3)
        elif u < m.p_turn + m.p_accel:
            mode, F = ACCEL, cv_F(dt)
            v = states[k, 3:]
            acc = rng.uniform(*m.accel_range) * rng.choice([-1.0, 1.0]) * v / np.linalg.norm(v)
        else:
            mode, F, acc = CV, cv_F(dt), np.zeros(3)
        for _ in range(min(length, n_steps - k)):
            if mode == ACCEL:
                speed, along = np.linalg.norm(states[k, 3:]), acc @ states[k, 3:]
                too_slow = speed < m.speed_range[0] and along < 0
                too_fast = speed > m.speed_range[1] and along > 0
                if too_slow or too_fast:
                    acc = np.zeros(3)  # leave the speed band no further
            a = acc + np.sqrt(q) * rng.standard_normal(3)
            states[k + 1] = F @ states[k] + np.concatenate([dt**2 / 2 * a, dt * a])
            modes[k] = mode
            k += 1
    return states, modes


MIN_LIFE = 20  # minimum target lifetime in steps
# The latest birth is n_steps // 2 - 1 and must still leave MIN_LIFE steps,
# i.e. ceil(n_steps / 2) >= MIN_LIFE - 1.
MIN_SCENARIO_STEPS = 2 * (MIN_LIFE - 1) - 1  # = 37


def simulate_scenario(
    n_targets,
    n_steps,
    dt,
    q,
    rng,
    birth_pos=(4000, 3000, 1500),
    birth_vel=(60, 40, 0),
    maneuver=None,
    birth_spread=300.0,
):
    """Targets born uniformly in [0, n_steps // 2), each living at least MIN_LIFE steps.

    maneuver: None for nearly-constant-velocity targets (the original generator, bitwise),
    or a ManeuverConfig for CV / turn / acceleration segments. birth_spread: std [m] of
    the birth positions around birth_pos.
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
        pos = rng.normal(birth_pos, birth_spread)
        vel = rng.normal(birth_vel, 10)
        x0 = np.concatenate([pos, vel])
        if maneuver is None or (maneuver.fraction < 1.0 and rng.random() >= maneuver.fraction):
            targets.append(TargetTruth(i, birth, simulate_cv_target(x0, dt, life, q, rng)))
        else:
            states, modes = simulate_maneuvering_target(x0, dt, life, q, rng, maneuver)
            targets.append(TargetTruth(i, birth, states, modes))
    return targets
