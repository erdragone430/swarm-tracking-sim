"""Interacting Multiple Model (IMM) filter.

Each mode runs its own Kalman-family filter (EKF or UKF) with its own motion model.
Every step the modes are *mixed* (each mode restarts from a probability-weighted blend
of all modes), predicted with their own model, updated with the same measurement, and
re-weighted by how well each one predicted it.

Variant A (``ImmConfig.estimate_omega=False``): CV plus coordinated turns at fixed
rates, all linear and 6-D. Variant B (``estimate_omega=True``): CV plus one turn model
whose rate omega is part of a 7-D state; see ``CTOmegaModel``.
"""

from dataclasses import dataclass

import numpy as np

from swarmtrack.estimation.models import ct_F, cv_F, cv_Q
from swarmtrack.estimation.ukf import UnscentedKalmanFilter, sigma_points


@dataclass(frozen=True)
class ImmConfig:
    """IMM settings (see ``docs/notes/imm.md``).

    omegas: turn rates [rad/s] of the fixed-rate CT models (variant A).
    estimate_omega: use one CT model with omega in the state instead (variant B).
    p_stay: probability of staying in the same mode for one step; the rest is spread
        evenly over the other modes.
    q_cv, q_ct: white-acceleration variance of the CV and CT models [m^2/s^4].
    sigma_omega: random-walk std of omega [rad/s per sqrt(s)] (variant B).
    omega0_std: prior std of omega for new tracks and for the CV mode's padded omega.
    """

    omegas: tuple = (0.1, -0.1)
    estimate_omega: bool = False
    p_stay: float = 0.95
    q_cv: float = 0.5
    q_ct: float = 0.5
    sigma_omega: float = 0.01
    omega0_std: float = 0.1


class LinearModel:
    """x' = F x + w, w ~ N(0, Q)."""

    def __init__(self, F, Q):
        self.F, self.Q = F, Q

    def predict(self, filt):
        filt.predict(self.F, self.Q)


def _ab(omega, T):
    """a = sin(wT)/w, b = (1 - cos wT)/w and their derivatives in w; series near w = 0."""
    wT = omega * T
    if abs(wT) < 1e-3:  # series: no 0/0 and no cancellation in 1 - cos
        a = T * (1 - wT**2 / 6)
        b = omega * T**2 / 2 * (1 - wT**2 / 12)
        da = -omega * T**3 / 3
        db = T**2 / 2 - omega**2 * T**4 / 8
    else:
        s, c = np.sin(wT), np.cos(wT)
        a, b = s / omega, (1 - c) / omega
        da = (T * c * omega - s) / omega**2
        db = (T * s * omega - (1 - c)) / omega**2
    return a, b, da, db


def ct7_f(x, dt):
    """Coordinated turn with the rate in the state: x = [p (3), v (3), omega]."""
    omega = x[6]
    a, b, _, _ = _ab(omega, dt)
    s, c = np.sin(omega * dt), np.cos(omega * dt)
    vx, vy = x[3], x[4]
    return np.array(
        [
            x[0] + a * vx - b * vy,
            x[1] + b * vx + a * vy,
            x[2] + dt * x[5],
            c * vx - s * vy,
            s * vx + c * vy,
            x[5],
            omega,
        ]
    )


def ct7_jacobian(x, dt):
    """d ct7_f / dx (7 x 7), analytic, valid at omega = 0."""
    omega, vx, vy = x[6], x[3], x[4]
    a, b, da, db = _ab(omega, dt)
    s, c = np.sin(omega * dt), np.cos(omega * dt)
    J = np.zeros((7, 7))
    J[:6, :6] = cv_F(dt)
    J[0, 3], J[0, 4] = a, -b
    J[1, 3], J[1, 4] = b, a
    J[3, 3], J[3, 4] = c, -s
    J[4, 3], J[4, 4] = s, c
    J[0, 6] = da * vx - db * vy
    J[1, 6] = db * vx + da * vy
    J[3, 6] = -dt * (s * vx + c * vy)
    J[4, 6] = dt * (c * vx - s * vy)
    J[6, 6] = 1.0
    return J


class CTOmegaModel:
    """Nearly-coordinated turn, 7-D state with omega as a random walk.

    Prediction is nonlinear: linearized (EKF mode filters) or unscented (UKF ones).
    """

    def __init__(self, dt, q, sigma_omega):
        self.dt = dt
        self.Q = np.zeros((7, 7))
        self.Q[:6, :6] = cv_Q(dt, q)
        self.Q[6, 6] = sigma_omega**2 * dt

    def predict(self, filt):
        if isinstance(filt, UnscentedKalmanFilter):
            X = sigma_points(filt.x, filt.P, filt.lam)
            Y = np.array([ct7_f(p, self.dt) for p in X])
            x = filt.Wm @ Y
            d = Y - x
            filt.x, filt.P = x, (d.T * filt.Wc) @ d + self.Q
        else:
            J = ct7_jacobian(filt.x, self.dt)
            filt.x = ct7_f(filt.x, self.dt)
            filt.P = J @ filt.P @ J.T + self.Q


class PaddedSensor:
    """A sensor seen from a state with extra trailing components (e.g. omega).

    h only reads the position, so it is unchanged; the Jacobian gets zero columns.
    """

    def __init__(self, sensor, n):
        self.sensor, self.n = sensor, n

    def __getattr__(self, name):  # R, angle_idx, dim_z, ...: as the wrapped sensor
        return getattr(self.sensor, name)

    def h(self, x):
        return self.sensor.h(x)

    def jacobian(self, x):
        H = np.zeros((self.sensor.R.shape[0], self.n))
        H[:, :6] = self.sensor.jacobian(x)
        return H


class IMMFilter:
    """IMM over Kalman-family mode filters, with the KalmanFilter interface.

    ``x`` and ``P`` are the combined (moment-matched) 6-D estimate. ``predict`` ignores
    the F, Q passed by the Tracker: each mode uses its own model.
    """

    def __init__(self, x0, P0, models, PI, base_cls, mu0, pad_var=None, dt=None):
        n = len(x0) + (0 if pad_var is None else 1)
        x, P = np.zeros(n), np.zeros((n, n))
        x[: len(x0)], P[: len(x0), : len(x0)] = x0, P0
        if pad_var is not None:
            P[-1, -1] = pad_var  # omega starts at 0 with this variance
        self.n, self.models, self.PI = n, models, np.asarray(PI, float)
        self.filters = [base_cls(x, P) for _ in models]
        self.mu = np.asarray(mu0, float)
        self.dt = dt  # the step the models were built for

    def _combined(self):
        xs = np.array([f.x for f in self.filters])
        x = self.mu @ xs
        P = sum(
            m * (f.P + np.outer(f.x - x, f.x - x))
            for m, f in zip(self.mu, self.filters, strict=True)
        )
        return x, P

    @property
    def x(self):
        return self._combined()[0][:6]

    @property
    def P(self):
        return self._combined()[1][:6, :6]

    def _sensor(self, sensor):
        return sensor if self.n == 6 else PaddedSensor(sensor, self.n)

    def predict(self, F=None, Q=None, dt=None):
        """Mix, then predict every mode with its own model (F, Q are ignored).

        ponytail: models and PI are built for one step dt; another dt raises. Rebuild
        the models per dt (and use PI^(dt/step)) if irregular scan times are needed.
        """
        if dt is not None and self.dt is not None and not np.isclose(dt, self.dt):
            raise NotImplementedError(f"IMM built for dt={self.dt}, got dt={dt}")
        c = self.PI.T @ self.mu  # predicted mode probabilities
        W = self.PI * self.mu[:, None] / np.where(c > 0, c, 1.0)[None, :]  # W[i, j] = mu_i|j
        xs = np.array([f.x for f in self.filters])
        mixed = []
        for j in range(len(self.filters)):
            x0 = W[:, j] @ xs
            P0 = sum(
                W[i, j] * (f.P + np.outer(f.x - x0, f.x - x0)) for i, f in enumerate(self.filters)
            )
            mixed.append((x0, P0))
        for f, (x0, P0), model in zip(self.filters, mixed, self.models, strict=True):
            f.x, f.P = x0, P0
            model.predict(f)
        self.mu = c

    def predict_measurement(self, sensor):
        """Predicted measurement and innovation covariance of the combined estimate."""
        x, P = self._combined()
        return type(self.filters[0])(x, P).predict_measurement(self._sensor(sensor))

    def update(self, z, sensor):
        """Update every mode and re-weight the modes by their measurement likelihood."""
        sensor = self._sensor(sensor)
        log_lik = np.empty(len(self.filters))
        results = []
        for j, f in enumerate(self.filters):
            y, S = f.update(z, sensor)
            results.append((y, S))
            log_lik[j] = -0.5 * (y @ np.linalg.solve(S, y) + np.linalg.slogdet(2 * np.pi * S)[1])
        w = np.log(np.maximum(self.mu, 1e-300)) + log_lik
        w = np.exp(w - w.max())
        self.mu = w / w.sum()
        return results[int(np.argmax(self.mu))]


def make_imm_factory(cfg, dt, base_cls):
    """Callable (x0, P0) -> IMMFilter for the Tracker, built from an ImmConfig."""
    if cfg.estimate_omega:
        F7, Q7 = np.zeros((7, 7)), np.zeros((7, 7))
        F7[:6, :6], Q7[:6, :6] = cv_F(dt), cv_Q(dt, cfg.q_cv)
        Q7[6, 6] = cfg.omega0_std**2  # CV mode: omega reset to 0 +- omega0_std each step
        models = [LinearModel(F7, Q7), CTOmegaModel(dt, cfg.q_ct, cfg.sigma_omega)]
        pad_var = cfg.omega0_std**2
    else:
        models = [LinearModel(cv_F(dt), cv_Q(dt, cfg.q_cv))]
        models += [LinearModel(ct_F(dt, w), cv_Q(dt, cfg.q_ct)) for w in cfg.omegas]
        pad_var = None
    M = len(models)
    PI = np.full((M, M), (1 - cfg.p_stay) / (M - 1)) if M > 1 else np.ones((1, 1))
    np.fill_diagonal(PI, cfg.p_stay if M > 1 else 1.0)
    mu0 = np.full(M, 1.0 / M)

    def factory(x0, P0):
        return IMMFilter(x0, P0, models, PI, base_cls, mu0, pad_var, dt)

    return factory
