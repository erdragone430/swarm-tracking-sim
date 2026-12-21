# Track initialization (single-point vs. two-point)

**Code:** `src/swarmtrack/tracking/initiation.py` (`TwoPointInitiator`, `two_point_state`, `cartesian_cov`, `velocity_process_var`); selected with `Config.init` (`"single"` default, `"two_point"`) and wired in `Tracker(initiator=...)`.

## What it is
How a new track gets its first state $x_0$ and covariance $P_0$ from measurements that no existing track claimed.

- **Single-point (default).** One measurement gives the position. The velocity is unknown and set to 0, with a broad prior: $P_0 = \operatorname{diag}(50^2 I, 100^2 I)$.
- **Two-point.** A free measurement $z_1$ becomes a *candidate*. If a free measurement $z_2$ appears at one of the next two scans, and the speed it implies is below $v_{max}$ (200 m/s by default), the pair starts a track with velocity *measured* from the displacement. Candidates and measurements are paired with Hungarian on the implied speed.

## Why we need it
A zero-velocity guess for a target moving at 72 m/s is wrong by 72 m/s. The broad $P_0$ makes the gate at the next scan very large (σ ≈ 112 m per axis), and large gates are where clutter and neighbouring targets get in, causing wrong associations and ID switches. Two-point init starts with a velocity error of a few tens of m/s and a covariance that fits it.

## Key equations
Measurements are converted to Cartesian positions $p_i$ = `to_cartesian(z_i)`, with covariance $R_i^c = J R J^\top$ ($J$ is the Jacobian of `to_cartesian`, computed by central differences). With $\Delta t = n\,dt$ the time between the two scans:
$$x_0 = \begin{bmatrix} p_2 \\ (p_2 - p_1)/\Delta t \end{bmatrix},\qquad
P_0 = \begin{bmatrix} R_2^c & R_2^c/\Delta t \\ R_2^c/\Delta t & (R_1^c + R_2^c)/\Delta t^2 + \sigma^2_{proc} I \end{bmatrix}$$
The off-diagonal block arises because the same noise $n_2$ is in both the position and the velocity estimate.

**Process-noise term.** $(p_2 - p_1)/\Delta t$ is the *average* velocity over the interval, not the velocity at the end. Under the CV model with accelerations $a_j \sim \mathcal N(0, q)$ held for each of the $n$ steps,
$$v_{end} - \frac{p_2 - p_1}{\Delta t} = dt \sum_{j=0}^{n-1} \frac{j + 1/2}{n}\, a_j
\quad\Rightarrow\quad \sigma^2_{proc} = q\,dt^2 \sum_{j=0}^{n-1}\Big(\frac{j+1/2}{n}\Big)^2$$
which is $q\,dt^2/4$ for $n = 1$. This term is uncorrelated with the measurement noise, so it simply adds to the velocity block. In the default scenario ($q = 0.5$, radar at about 5 km) it is about 0.1 m²/s², against roughly 10³ m²/s² from $(R_1^c + R_2^c)/\Delta t^2$, so it is negligible there. It matters for highly maneuvering targets or very accurate sensors. `tests/test_initiation.py` shows that with a large $q$, NEES ≈ 6 *with* the term and clearly above 6 *without* it.

## Intuition
Two noisy points define a line, and its slope (the velocity) is uncertain by about $\sqrt 2\,\sigma_{pos}/\Delta t$. That is still far better than "somewhere between −200 and +200 m/s". A longer baseline ($\Delta t$) gives a better velocity estimate, which is why pairing across one missed scan ($n = 2$) is allowed.

## Failure modes
- **One scan of latency.** A candidate is not a track. A two-point track is created with `hits = 2`, so it confirms at the same scan as a single-point track would (`n_confirm = 3`). When the second detection is missed, though, the candidate must wait.
- **Clutter pairs.** Two clutter points closer than $v_{max}\,\Delta t$ create a bogus track. In dense clutter, a tighter $v_{max}$ or a gate based on prior velocity information helps.
- **Crossing or nearby births.** Candidates from several targets can be paired the wrong way round. Hungarian on implied speed resolves most cases but not all.
- **Non-invertible sensors.** A bearing-only camera has no `to_cartesian`, so it cannot start tracks this way. It needs triangulation from two cameras (task T06).
- **Linearized $R^c$.** At long range the polar-to-Cartesian conversion is curved ("banana" shaped), and $J R J^\top$ underestimates the spread.
