import numpy as np
from swarmtrack.core.angles import wrap_angle


class RadarSensor:
    def __init__(self, sigma_r, sigma_az, sigma_el, position=None):
        self.position = np.zeros(3) if position is None else np.asarray(position, float)
        self.R = np.diag([sigma_r**2, sigma_az**2, sigma_el**2])

    def h(self, state):
        """ Measure w/o noise: [distance, azimut, elevation]."""
        d = state[:3] - self.position
        r = np.sqrt(d[0]**2 + d[1]**2 + d[2]**2)
        az = np.arctan2(d[1], d[0])
        el = np.arctan2(d[2], np.sqrt(d[0]**2 + d[1]**2))
        return np.array([r, az, el])
    
    def jacobian(self, state):
        dx, dy, dz = state[:3] - self.position
        r = np.sqrt(dx**2 + dy**2 + dz**2)
        rho = np.sqrt(dx**2 + dy**2)

        H = np.zeros((3,6))
        H[0, :3] = [dx / r, dy / r, dz / r]
        H[1, :3] = [-dy / rho**2, dx / rho**2, 0]
        H[2, :3] = [-dx * dz / (r**2 * rho), -dy * dz / (r**2 * rho), rho / r**2]
        return H
     
    def measure(self, state, rng):
        noise = np.sqrt(np.diag(self.R)) * rng.standard_normal(3)
        z = self.h(state) + noise
        z[1] = wrap_angle(z[1])
        return z



    def to_cartesian(self, z):
        r, az, el = z
        return self.position + np.array([r * np.cos(el) * np.cos(az), 
                                        r * np.cos(el) * np.sin(az),
                                        r * np.sin(el)])
