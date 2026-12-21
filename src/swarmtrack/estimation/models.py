import numpy as np


def cv_F(dt: float) -> np.ndarray:
    """Transition matrix of the constant-velocity model.

    State: [px, py, pz, vx, vy, vz]
    """
    I = np.eye(3)
    Z = np.zeros((3, 3))
    return np.block([[I, dt * I], [Z, I]])


def cv_Q(dt: float, q: float) -> np.ndarray:
    I = np.eye(3)
    return q * np.block([[dt**4 / 4 * I, dt**3 / 2 * I], [dt**3 / 2 * I, dt**2 * I]])


def ct_F(dt: float, omega: float) -> np.ndarray:
    """Exact transition of a coordinated turn at rate ``omega`` [rad/s] in the x-y plane.

    The horizontal velocity rotates by ``omega * dt`` each step at constant speed; z
    moves at constant velocity. ``omega -> 0`` gives the CV matrix.
    """
    if abs(omega) < 1e-9:
        return cv_F(dt)
    s, c = np.sin(omega * dt), np.cos(omega * dt)
    F = cv_F(dt)
    F[0, 3], F[0, 4] = s / omega, -(1 - c) / omega
    F[1, 3], F[1, 4] = (1 - c) / omega, s / omega
    F[3, 3], F[3, 4] = c, -s
    F[4, 3], F[4, 4] = s, c
    return F
