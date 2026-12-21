"""Two-point track initialization: position and velocity from two measurements."""

import numpy as np
from scipy.optimize import linear_sum_assignment

from swarmtrack.sensing.camera import triangulate, triangulation_cov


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

    def __init__(self, sensor, dt, q, v_max=200.0, max_age=2, fast=False):
        """fast: vectorized speed matrix (equal to the loop up to rounding, see scaling.md)."""
        self.sensor, self.dt, self.q, self.fast = sensor, dt, q, fast
        self.v_max, self.max_age = v_max, max_age
        self.candidates = []  # (scan index, position, cartesian covariance)
        self.k = 0

    def step(self, Z_free, sensor=None):
        """Process this scan's free measurements; return a list of new (x0, P0)."""
        pos = [self.sensor.to_cartesian(z) for z in Z_free]
        covs = [cartesian_cov(self.sensor, z) for z in Z_free]
        return self.step_points(pos, covs)

    def step_points(self, pos, covs):
        """Like ``step`` for Cartesian points with covariances (e.g. triangulated)."""
        new_states, used = [], set()

        if self.candidates and pos:
            if self.fast:
                k1s = np.array([c[0] for c in self.candidates])
                P1 = np.array([c[1] for c in self.candidates])
                dist = np.linalg.norm(np.asarray(pos)[None, :, :] - P1[:, None, :], axis=-1)
                speed = dist / ((self.k - k1s) * self.dt)[:, None]
            else:  # reference implementation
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
                var_v = velocity_process_var(n, self.dt, self.q)
                new_states.append(two_point_state(p1, R1, pos[j], covs[j], n * self.dt, var_v))
                matched.add(i)
                used.add(j)
            self.candidates = [c for i, c in enumerate(self.candidates) if i not in matched]

        self.k += 1
        # keep candidates that can still be paired at the next scan
        self.candidates = [c for c in self.candidates if self.k - c[0] <= self.max_age]
        for j, p in enumerate(pos):
            if j not in used:
                self.candidates.append((self.k - 1, p, covs[j]))
        return new_states


class TriangulationInitiator:
    """Starts tracks from two cameras: cross-camera pairs -> triangulated points ->
    two-point velocity, as in ``TwoPointInitiator`` (see camera_sensor.md).

    Both cameras must scan at the same times, camera a first. Each frame's free
    bearings of camera a are kept until camera b's frame at the same time. A pair
    (one bearing from each) is a candidate if its rays pass close to each other,
    normalized miss^2 / (s^2 sigma_a^2 + t^2 sigma_b^2) < gamma (s, t: depths), both
    depths are positive and the point lies in both fields of view. Candidates are
    assigned with Hungarian on that normalized miss, so each bearing is used once.
    Wrong pairs that still intersect (ghosts) pass this test; they must be weeded out
    by the two-point speed gate and by track confirmation.
    """

    def __init__(self, cam_a, cam_b, dt, q, v_max=200.0, gamma=6.63, fast=False):
        self.cam_a, self.cam_b, self.gamma = cam_a, cam_b, gamma
        self.points = TwoPointInitiator(None, dt, q, v_max=v_max, fast=fast)
        self.pending = None  # camera a's free bearings of the current frame

    def pair(self, Za, Zb):
        """Indices (i, j) of camera-a / camera-b bearings that form a plausible point."""
        if len(Za) == 0 or len(Zb) == 0:
            return []
        cost = np.full((len(Za), len(Zb)), np.inf)
        for i, za in enumerate(Za):
            for j, zb in enumerate(Zb):
                p, miss, s, t = triangulate(self.cam_a, za, self.cam_b, zb)
                if not (s > 0 and t > 0):
                    continue
                if not (self.cam_a.in_fov(p) and self.cam_b.in_fov(p)):
                    continue
                var = s**2 * self.cam_a.R[0, 0] + t**2 * self.cam_b.R[0, 0]
                cost[i, j] = miss**2 / var
        ok = cost < self.gamma
        rows, cols = linear_sum_assignment(np.where(ok, cost, 1e9))
        return [(i, j) for i, j in zip(rows, cols, strict=True) if ok[i, j]]

    def step(self, Z_free, sensor):
        if sensor.id == self.cam_a.id:
            self.pending = Z_free
            return []
        Za, self.pending = self.pending, None
        Za = np.empty((0, 2)) if Za is None else Za
        pairs = self.pair(Za, Z_free)
        pos = [triangulate(self.cam_a, Za[i], self.cam_b, Z_free[j])[0] for i, j in pairs]
        covs = [triangulation_cov(self.cam_a, Za[i], self.cam_b, Z_free[j]) for i, j in pairs]
        return self.points.step_points(pos, covs)
