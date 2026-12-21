# Kalman filter (KF)

**Code:** `src/swarmtrack/estimation/kalman.py` (`KalmanFilter`)

## What it is
A recursive estimator for a linear system with Gaussian noise. It keeps a Gaussian belief over the state, a mean $x$ and covariance $P$, and updates it every time step in two moves:

- **predict**: push the belief forward with the motion model (uncertainty grows);
- **update**: fuse a measurement (uncertainty shrinks).

## Why we need it
Sensors are noisy and only see part of the state. A radar measures position but not velocity. The KF combines a motion model with many noisy measurements into an estimate that is better than any single measurement, and it also says how uncertain that estimate is. Gating, association and sensor management all depend on that uncertainty $P$.

## Key equations
Model: $x_{k+1} = F x_k + w_k$ with $w_k \sim \mathcal N(0, Q)$, and $z_k = H x_k + v_k$ with $v_k \sim \mathcal N(0, R)$.

Predict:
$$x^- = F x, \qquad P^- = F P F^\top + Q$$

Update:
$$y = z - H x^- \quad\text{(innovation)}$$
$$S = H P^- H^\top + R \quad\text{(innovation covariance)}$$
$$K = P^- H^\top S^{-1} \quad\text{(gain)}$$
$$x = x^- + K y, \qquad P = (I - KH) P^- (I - KH)^\top + K R K^\top$$

The code uses this last form, the **Joseph form**. Algebraically it equals $(I-KH)P^-$, but it stays symmetric and positive semi-definite when rounding errors creep in.

## Intuition
- $K$ is a ratio of "how unsure am I about the prediction" to "how unsure is the measurement", per direction. A large $P^-$ or a small $R$ makes $K$ large, so the filter trusts the measurement more.
- $S$ is the covariance of the measurement you *expect* to see. It is what gating uses to decide whether a measurement could belong to a track.
- Velocity is never measured. It becomes observable because $F$ couples position and velocity: two positions over time imply a velocity.

## Failure modes
- **Wrong noise model.** If $Q$ is too small the filter becomes overconfident: it ignores data, lags behind maneuvers, and NEES goes up. If $Q$ is too large the estimates are noisy. The NEES/NIS tests check this (see `consistency.md`).
- **Bad initialization.** If $P_0$ is too small for the real initial error, the filter can take a long time to recover.
- **Numerical issues.** `np.linalg.inv(S)` is fine for 3×3 matrices. For larger or ill-conditioned $S$, a Cholesky solve would be better.
- **Linear only.** The KF needs linear $F$ and $H$. The radar's $h$ is nonlinear, which is why the EKF and UKF exist.
