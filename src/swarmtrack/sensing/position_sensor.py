import numpy as np


class PositionSensor:
    def __init__(self, sigma: float):
        self.sigma = sigma
        self.H = np.hstack([np.eye(3), np.zeros((3, 3))])
        self.R = sigma**2 * np.eye(3)

    def measure(self, state, rng):
        return self.H @ state + self.sigma * rng.standard_normal(3)
