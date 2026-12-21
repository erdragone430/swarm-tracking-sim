# Constant-velocity (CV) motion model

**Code:** `src/swarmtrack/estimation/models.py` (`cv_F`, `cv_Q`); the truth generator `simulate_cv_target` in `src/swarmtrack/world/targets.py` uses the same model.

## What it is
State $x = [p_x, p_y, p_z, v_x, v_y, v_z]$. The target keeps its velocity apart from a random acceleration $a_k \sim \mathcal N(0, q I_3)$, held constant over each step of length $\Delta t$ (the "discrete white-noise acceleration" model).

## Why we need it
It is the simplest model that can predict where a moving target will be at the next scan. Prediction is what makes gating and association possible.

## Key equations
$$F = \begin{bmatrix} I & \Delta t\,I \\ 0 & I \end{bmatrix},\qquad
G = \begin{bmatrix} \tfrac{\Delta t^2}{2} I \\ \Delta t\, I \end{bmatrix},\qquad
Q = q\, G G^\top = q \begin{bmatrix} \tfrac{\Delta t^4}{4} I & \tfrac{\Delta t^3}{2} I \\ \tfrac{\Delta t^3}{2} I & \Delta t^2 I \end{bmatrix}$$
The truth generator draws $a_k$ and adds $G a_k$, so in the default setup the filter's model **matches the truth exactly**. That is why the consistency tests can expect NEES ≈ 6.

## Intuition
$q$ is the acceleration variance (m²/s⁴). The default $q = 0.5$ means roughly 0.7 m/s² of random acceleration per axis. $Q$ is rank 3: the noise enters only through acceleration, so position and velocity noise are perfectly correlated within one step.

## Failure modes
- **Maneuvers.** A coordinated turn is a sustained, *correlated* acceleration. A CV filter with a small $q$ lags behind and can lose the track. Raising $q$ helps with turns but makes straight flight noisier, which motivates IMM (task T04).
- **Mismatch.** When the true $q$ differs from the filter's $q$, the filter becomes inconsistent (see `consistency.md`).
- **$\Delta t$ dependence.** $Q$ scales as $\Delta t^2$ to $\Delta t^4$. With asynchronous sensors (variable $\Delta t$) it has to be recomputed for each interval.
