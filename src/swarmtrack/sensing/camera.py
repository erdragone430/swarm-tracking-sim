"""Bearing-only camera: measures [azimuth, elevation], no range (see camera_sensor.md)."""

import numpy as np

from swarmtrack.core.angles import wrap_angle, wrap_components


def direction(az, el):
    """Unit vector for azimuth/elevation (world-aligned axes)."""
    return np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])


class CameraSensor:
    """Camera at ``position`` looking along ``boresight`` = (az, el) [rad].

    It sees targets within ``half_fov`` = (half az, half el) of the boresight and closer
    than ``max_range``, detects them with probability pd, and adds Poisson(fp_rate) false
    positives uniform over the image. It has no ``to_cartesian``: one bearing cannot
    start a track.
    """

    dim_z = 2
    angle_idx = (0,)  # azimuth wraps; elevation stays within [-pi/2, pi/2]
    az_el_idx = (0, 1)  # where azimuth and elevation sit in z

    def __init__(
        self,
        sigma,
        position=(0.0, 0.0, 0.0),
        boresight=(0.0, 0.0),
        half_fov=(np.pi / 3, np.pi / 4),
        max_range=15000.0,
        pd=1.0,
        fp_rate=0.0,
        id="camera0",
    ):
        self.position = np.asarray(position, float)
        self.R = sigma**2 * np.eye(2)
        self.boresight, self.half_fov, self.max_range = boresight, half_fov, max_range
        self.pd, self.fp_rate, self.id = pd, fp_rate, id

    def h(self, x):
        dx, dy, dz = x[:3] - self.position
        return np.array([np.arctan2(dy, dx), np.arctan2(dz, np.hypot(dx, dy))])

    def jacobian(self, x):
        dx, dy, dz = x[:3] - self.position
        r2 = dx**2 + dy**2 + dz**2
        rho = np.hypot(dx, dy)
        H = np.zeros((2, 6))
        H[0, :3] = [-dy / rho**2, dx / rho**2, 0.0]
        H[1, :3] = [-dx * dz / (r2 * rho), -dy * dz / (r2 * rho), rho / r2]
        return H

    def measure(self, x, rng):
        z = self.h(x) + np.sqrt(np.diag(self.R)) * rng.standard_normal(2)
        return wrap_components(z, self.angle_idx)

    def clutter_density(self):
        """False positives per unit image area (rad^2)."""
        return self.fp_rate / (4 * self.half_fov[0] * self.half_fov[1])

    def in_fov(self, x):
        d = x[:3] - self.position
        if np.linalg.norm(d) > self.max_range:
            return False
        az, el = self.h(x)
        return (
            abs(wrap_angle(az - self.boresight[0])) <= self.half_fov[0]
            and abs(el - self.boresight[1]) <= self.half_fov[1]
        )

    def clutter(self, rng):
        """False positives of one frame, uniform over the image; shape (n, 2)."""
        n = rng.poisson(self.fp_rate)
        (az0, el0), (haz, hel) = self.boresight, self.half_fov
        Z = [
            [rng.uniform(az0 - haz, az0 + haz), rng.uniform(el0 - hel, el0 + hel)] for _ in range(n)
        ]
        return wrap_components(np.array(Z).reshape(-1, 2), self.angle_idx)


def triangulate(cam_a, za, cam_b, zb):
    """Closest-approach triangulation of two bearing rays.

    Returns (midpoint, miss distance, depth along ray a, depth along ray b). Parallel
    rays give depth NaN.
    """
    ua, ub = direction(*za), direction(*zb)
    w0 = cam_a.position - cam_b.position
    b, d, e = ua @ ub, ua @ w0, ub @ w0
    denom = 1.0 - b**2
    if denom < 1e-12:
        return np.full(3, np.nan), np.inf, np.nan, np.nan
    s, t = (b * e - d) / denom, (e - b * d) / denom
    pa, pb = cam_a.position + s * ua, cam_b.position + t * ub
    return (pa + pb) / 2, float(np.linalg.norm(pa - pb)), s, t


def triangulation_cov(cam_a, za, cam_b, zb, eps=1e-7):
    """Covariance of the triangulated midpoint: J diag(R_a, R_b) J^T, J numerically."""
    z = np.concatenate([za, zb])
    J = np.empty((3, 4))
    for i in range(4):
        dz = np.zeros(4)
        dz[i] = eps
        plus = triangulate(cam_a, (z + dz)[:2], cam_b, (z + dz)[2:])[0]
        minus = triangulate(cam_a, (z - dz)[:2], cam_b, (z - dz)[2:])[0]
        J[:, i] = (plus - minus) / (2 * eps)
    R = np.zeros((4, 4))
    R[:2, :2], R[2:, 2:] = cam_a.R, cam_b.R
    return J @ R @ J.T
