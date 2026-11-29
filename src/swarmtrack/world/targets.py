import numpy as np
from swarmtrack.estimation.models import cv_F

def simulate_cv_target(x0, dt, n_steps, q, rng):
    """ Real trajectory of target with constant velocity
        and random acceleration 
        
        Return array (n_steps + 1, 6): state ad each moment
    """
    F = cv_F(dt)
    states = np.empty((n_steps + 1, 6))
    states[0] = x0
    for k in range(n_steps):
        a = np.sqrt(q) * rng.standard_normal(3)
        noise = np.concatenate([dt**2 / 2 * a, dt * a])
        states[k + 1] = F @ states[k] + noise
    return states

