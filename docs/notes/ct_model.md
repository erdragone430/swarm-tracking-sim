# Coordinated-turn (CT) motion model

**Code:** `ct_F` in `src/swarmtrack/estimation/models.py` (fixed rate, used by the truth generator and IMM variant A); `ct7_f` / `ct7_jacobian` / `CTOmegaModel` in `src/swarmtrack/estimation/imm.py` (rate in the state, variant B).

## What it is
A target moving at constant speed in the horizontal plane while its heading changes at a constant rate ω [rad/s]. The vertical channel stays constant-velocity.

## Why we need it
Turns are the most common maneuver, and to a CV model they look like a large, persistent, *correlated* acceleration. A model that knows about turns predicts them correctly instead of treating them as noise.

## Key equations
Exact discretization over a step $T$ for constant ω, with $a = \sin(\omega T)/\omega$, $b = (1-\cos\omega T)/\omega$, $s = \sin\omega T$, $c = \cos\omega T$:
$$\begin{bmatrix}x'\\y'\\v_x'\\v_y'\end{bmatrix} = \begin{bmatrix}1&0&a&-b\\0&1&b&a\\0&0&c&-s\\0&0&s&c\end{bmatrix}\begin{bmatrix}x\\y\\v_x\\v_y\end{bmatrix}$$
For **fixed** ω (variant A) this is linear, so a plain Kalman filter predicts it exactly.

With ω **in the state** (variant B), $x = [p, v, \omega]$ and $f(x)$ is nonlinear in ω. The EKF needs $\partial f/\partial\omega$:
$$\frac{\partial a}{\partial\omega} = \frac{T\omega\cos\omega T - \sin\omega T}{\omega^2},\qquad \frac{\partial b}{\partial\omega} = \frac{T\omega\sin\omega T - (1 - \cos\omega T)}{\omega^2}$$

**Near ω = 0** these are 0/0. For $|\omega T| < 10^{-3}$ the code switches to series: $a \approx T(1 - (\omega T)^2/6)$, $b \approx \omega T^2/2\,(1 - (\omega T)^2/12)$, $\partial a/\partial\omega \approx -\omega T^3/3$, $\partial b/\partial\omega \approx T^2/2 - \omega^2T^4/8$. These have no division and no cancellation in $1 - \cos$. The tests compare the Jacobian with finite differences at ω = 0, 1e-7 and −2e-4 (series branch) and at 0.08, −0.15 and 0.6 (closed form), and check continuity at the switch.

## Intuition
$a$ and $b$ are how far the target moves along and across its initial heading in one step. As ω → 0, $a \to T$ and $b \to 0$, which is straight flight.

## Failure modes
- **Wrong ω** (variant A): the predicted arc bends too much or too little, so the turn mode needs process noise to absorb the difference.
- **ω observability** (variant B): ω is only seen through the curvature of the path. It takes a few scans to estimate, and with noisy angles at long range it stays uncertain.
- **Speed and climb changes** are not modelled. They go into process noise.
