"""Interacting Multiple Model (IMM) filter.

Each mode runs its own Kalman-family filter (EKF or UKF) with its own motion model.
Every step the modes are *mixed* (each mode restarts from a probability-weighted blend
of all modes), predicted with their own model, updated with the same measurement, and
re-weighted by how well each one predicted it.

Variant A (``ImmConfig.estimate_omega=False``): CV plus coordinated turns at fixed
rates, all linear and 6-D. Variant B (``estimate_omega=True``): CV plus one turn model
whose rate omega is part of a 7-D state (not implemented yet).
"""

from dataclasses import dataclass

import numpy as np

from swarmtrack.estimation.models import ct_F, cv_F, cv_Q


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


class IMMFilter:
    """IMM over Kalman-family mode filters, with the KalmanFilter interface.

    ``x`` and ``P`` are the combined (moment-matched) 6-D estimate. ``predict`` ignores
    the F, Q passed by the Tracker: each mode uses its own model.
    """

    def __init__(self, x0, P0, models, PI, base_cls, mu0, pad_var=None):
        n = len(x0) + (0 if pad_var is None else 1)
        x, P = np.zeros(n), np.zeros((n, n))
        x[: len(x0)], P[: len(x0), : len(x0)] = x0, P0
        if pad_var is not None:
            P[-1, -1] = pad_var  # omega starts at 0 with this variance
        self.n, self.models, self.PI = n, models, np.asarray(PI, float)
        self.filters = [base_cls(x, P) for _ in models]
        self.mu = np.asarray(mu0, float)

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
        return sensor

    def predict(self, F=None, Q=None):
        """Mix, then predict every mode with its own model."""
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
        raise NotImplementedError("variant B (omega in the state) is not implemented yet")
    models = [LinearModel(cv_F(dt), cv_Q(dt, cfg.q_cv))]
    models += [LinearModel(ct_F(dt, w), cv_Q(dt, cfg.q_ct)) for w in cfg.omegas]
    pad_var = None
    M = len(models)
    PI = np.full((M, M), (1 - cfg.p_stay) / (M - 1)) if M > 1 else np.ones((1, 1))
    np.fill_diagonal(PI, cfg.p_stay if M > 1 else 1.0)
    mu0 = np.full(M, 1.0 / M)

    def factory(x0, P0):
        return IMMFilter(x0, P0, models, PI, base_cls, mu0, pad_var)

    return factory
