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
    
    def measure(self, state, rng):
        noise = np.sqrt(np.diag(self.R)) * rng.standard_normal(3)
        z = self.h(state) + noise
        z[1] = wrap_angle(z[1])
        return z
