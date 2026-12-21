"""Two-point track initialization: position and velocity from two measurements."""

import numpy as np
from scipy.optimize import linear_sum_assignment


def cartesian_cov(sensor, z, eps=1e-6):
    """Covariance of ``sensor.to_cartesian(z)``: J R J^T, J by central differences.

    ponytail: numerical Jacobian of the inverse model; an analytic one per sensor is
    the upgrade if this ever shows up in a profile (it runs once per new track).
    """
    J = np.empty((3, len(z)))
    for i in range(len(z)):
        dz = np.zeros(len(z))
        dz[i] = eps * max(1.0, abs(z[i]))
        J[:, i] = (sensor.to_cartesian(z + dz) - sensor.to_cartesian(z - dz)) / (2 * dz[i])
    return J @ sensor.R @ J.T


def velocity_process_var(n_steps, dt, q):
    """Per-axis variance of v_end - (p_end - p_start) / (n_steps * dt) under the CV model.

    With accelerations a_j ~ N(0, q) held over steps j = 0..n-1, the average velocity
    misses the final velocity by dt * sum_j ((j + 1/2) / n) a_j. For n = 1 this is
    q dt^2 / 4.
    """
    j = np.arange(n_steps)
    return q * dt**2 * float(np.sum(((j + 0.5) / n_steps) ** 2))


def two_point_state(p1, R1, p2, R2, dt_total, vel_process_var=0.0):
    """State [p2, (p2 - p1) / dt] and its covariance from two Cartesian positions.

    p1, p2: positions with covariances R1, R2 (independent measurement errors).
    vel_process_var: extra per-axis velocity variance from process noise between the
    two scans (see ``velocity_process_var``); 0 ignores process noise.
    """
    x = np.concatenate([p2, (p2 - p1) / dt_total])
    P = np.zeros((6, 6))
    P[:3, :3] = R2
    P[:3, 3:] = P[3:, :3] = R2 / dt_total
    P[3:, 3:] = (R1 + R2) / dt_total**2 + vel_process_var * np.eye(3)
    return x, P


class TwoPointInitiator:
    """Turns unassociated measurements into new tracks using two scans.

    A free measurement first becomes a *candidate*. A free measurement at one of the
    next ``max_age`` scans whose implied speed is below ``v_max`` is paired with it
    (Hungarian on implied speed) and yields a track state via ``two_point_state``.
    Candidates that find no partner within ``max_age`` scans are dropped.
    """

    def __init__(self, sensor, dt, q, v_max=200.0, max_age=2):
        self.sensor, self.dt, self.q = sensor, dt, q
        self.v_max, self.max_age = v_max, max_age
        self.candidates = []  # (scan index, position, cartesian covariance)
        self.k = 0

    def step(self, Z_free):
        """Process this scan's free measurements; return a list of new (x0, P0)."""
        pos = [self.sensor.to_cartesian(z) for z in Z_free]
        new_states, used = [], set()

        if self.candidates and pos:
            speed = np.array(
                [
                    [np.linalg.norm(p - p1) / ((self.k - k1) * self.dt) for p in pos]
                    for k1, p1, _ in self.candidates
                ]
            )
            ok = speed < self.v_max
            rows, cols = linear_sum_assignment(np.where(ok, speed, 1e9))
            matched = set()
            for i, j in zip(rows, cols, strict=True):
                if not ok[i, j]:
                    continue
                k1, p1, R1 = self.candidates[i]
                n = self.k - k1
                R2 = cartesian_cov(self.sensor, Z_free[j])
                var_v = velocity_process_var(n, self.dt, self.q)
                new_states.append(two_point_state(p1, R1, pos[j], R2, n * self.dt, var_v))
                matched.add(i)
                used.add(j)
            self.candidates = [c for i, c in enumerate(self.candidates) if i not in matched]

        self.k += 1
        # keep candidates that can still be paired at the next scan
        self.candidates = [c for c in self.candidates if self.k - c[0] <= self.max_age]
        for j, z in enumerate(Z_free):
            if j not in used:
                self.candidates.append((self.k - 1, pos[j], cartesian_cov(self.sensor, z)))
        return new_states
