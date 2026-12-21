import numpy as np

from swarmtrack.core.angles import wrap_components


class RadarSensor:
    """3-D radar measuring [range, azimuth, elevation]; implements ``Sensor``.

    pd: detection probability. clutter_rate: mean number of false alarms per scan, drawn
    uniformly over bounds = (r_min, r_max, el_min, el_max) and all azimuths. The field
    of view is unlimited (360 degrees, any range).
    """

    dim_z = 3
    angle_idx = (1,)  # azimuth wraps; elevation stays within [-pi/2, pi/2]
    az_el_idx = (1, 2)  # where azimuth and elevation sit in z

    def __init__(
        self,
        sigma_r,
        sigma_az,
        sigma_el,
        position=None,
        pd=1.0,
        clutter_rate=0.0,
        bounds=(500.0, 8000.0, 0.0, 1.0),
        id="radar0",
    ):
        self.position = np.zeros(3) if position is None else np.asarray(position, float)
        self.R = np.diag([sigma_r**2, sigma_az**2, sigma_el**2])
        self.pd, self.clutter_rate, self.bounds, self.id = pd, clutter_rate, bounds, id

    def clutter_density(self):
        """False alarms per unit measurement volume (m rad^2), as the tracker assumes."""
        r_min, r_max, el_min, el_max = self.bounds
        return self.clutter_rate / ((r_max - r_min) * 2 * np.pi * (el_max - el_min))

    def in_fov(self, x):
        return True

    def clutter(self, rng):
        """False alarms of one scan, shape (n, 3)."""
        n_false = rng.poisson(self.clutter_rate)
        r_min, r_max, el_min, el_max = self.bounds
        Z = [
            [rng.uniform(r_min, r_max), rng.uniform(-np.pi, np.pi), rng.uniform(el_min, el_max)]
            for _ in range(n_false)
        ]
        return np.array(Z).reshape(-1, 3)

    def h(self, state):
        """Noise-free measurement [range, azimuth, elevation]."""
        d = state[:3] - self.position
        r = np.sqrt(d[0] ** 2 + d[1] ** 2 + d[2] ** 2)
        az = np.arctan2(d[1], d[0])
        el = np.arctan2(d[2], np.sqrt(d[0] ** 2 + d[1] ** 2))
        return np.array([r, az, el])

    def jacobian(self, state):
        dx, dy, dz = state[:3] - self.position
        r = np.sqrt(dx**2 + dy**2 + dz**2)
        rho = np.sqrt(dx**2 + dy**2)

        H = np.zeros((3, 6))
        H[0, :3] = [dx / r, dy / r, dz / r]
        H[1, :3] = [-dy / rho**2, dx / rho**2, 0]
        H[2, :3] = [-dx * dz / (r**2 * rho), -dy * dz / (r**2 * rho), rho / r**2]
        return H

    def measure(self, state, rng):
        noise = np.sqrt(np.diag(self.R)) * rng.standard_normal(3)
        z = self.h(state) + noise
        return wrap_components(z, self.angle_idx)

    def to_cartesian(self, z):
        r, az, el = z
        return self.position + np.array(
            [r * np.cos(el) * np.cos(az), r * np.cos(el) * np.sin(az), r * np.sin(el)]
        )
