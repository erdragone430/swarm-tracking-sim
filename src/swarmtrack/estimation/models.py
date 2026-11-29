import numpy as np

def cv_F(dt: float) -> np.ndarray:
    """Transition matrix model with constant velocity

    State: [px, py, pz, vx, vy, vz]
    """
    I = np.eye(3)
    Z = np.zeros((3,3))
    return np.block([[I, dt * I ], [Z, I]])


def cv_Q(dt: float, q: float) -> np.ndarray:
    I = np.eye(3)
    return q * np.block([[ dt**4 / 4 * I, dt**3 / 2 *I ], [ dt**3 / 2 *I, dt**2 * I ]])



