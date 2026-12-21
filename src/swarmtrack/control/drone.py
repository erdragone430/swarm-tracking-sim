"""Point-mass drone (double integrator with |v| and |a| limits) and its controllers."""

import numpy as np


def saturate(v, limit):
    """Scale v down to norm ``limit`` if it is longer."""
    n = np.linalg.norm(v)
    return v * (limit / n) if n > limit else v


class Drone:
    """Double integrator p'' = a with |a| <= a_max and |v| <= v_max [m, s].

    ``step(a_cmd, dt)`` integrates with semi-implicit Euler (velocity first, then
    position), saturating the command and the new velocity, so the limits hold exactly
    at every step.
    """

    def __init__(self, position, velocity=(0.0, 0.0, 0.0), v_max=30.0, a_max=5.0):
        self.p = np.asarray(position, float).copy()
        self.v = np.asarray(velocity, float).copy()
        self.v_max, self.a_max = v_max, a_max

    def step(self, a_cmd, dt):
        a = saturate(np.asarray(a_cmd, float), self.a_max)
        self.v = saturate(self.v + a * dt, self.v_max)
        self.p = self.p + self.v * dt
        return a

    @property
    def heading(self):
        """Direction of horizontal motion [rad]; None when (almost) hovering."""
        return float(np.arctan2(self.v[1], self.v[0])) if np.hypot(*self.v[:2]) > 1e-6 else None


def track_velocity(drone, v_des, k_v=1.0):
    """Acceleration that drives the velocity to v_des (first order, time constant 1/k_v)."""
    return k_v * (saturate(np.asarray(v_des, float), drone.v_max) - drone.v)


def goto(drone, target, k_p=0.4, k_v=1.0, v_extra=None):
    """Waypoint controller: PD with saturation, written as a cascade.

    v_des = sat(k_p (target - p), v_max); a = sat(k_v (v_des - v), a_max). Expanded,
    a = k_v k_p (target - p) - k_v v: a PD law whose velocity command saturates far away.
    With k_v >= 4 k_p it is critically damped or slower, so it does not overshoot when
    the limits are not active. v_extra (e.g. collision avoidance) is added to the
    saturated goal velocity, and the sum is saturated again, so a large v_extra wins.
    """
    v_des = k_p * (np.asarray(target, float) - drone.p)
    if v_extra is not None:
        v_des = saturate(v_des, drone.v_max) + v_extra
    return track_velocity(drone, v_des, k_v)


def orbit(drone, center, radius, speed, k_r=0.5, k_v=1.0):
    """Orbit controller: circle of ``radius`` around ``center`` in its horizontal plane,
    counter-clockwise at ``speed``. Desired velocity = tangential speed plus a
    proportional correction of the radial and altitude errors, plus the centripetal
    acceleration -speed^2/rho as feedforward. Without it the velocity loop lags the
    turning velocity and the drone settles about speed^2 / (rho k_v k_r) outside the
    circle (2.5 m at 25 m/s on 500 m)."""
    c = np.asarray(center, float)
    d = drone.p - c
    rho = np.hypot(d[0], d[1])
    radial = np.array([d[0], d[1], 0.0]) / rho if rho > 1e-9 else np.array([1.0, 0.0, 0.0])
    tangent = np.array([-radial[1], radial[0], 0.0])
    v_des = speed * tangent + k_r * (radius - rho) * radial
    v_des[2] = -k_r * d[2]
    centripetal = -(speed**2 / max(rho, 1e-9)) * radial
    return track_velocity(drone, v_des, k_v) + centripetal
