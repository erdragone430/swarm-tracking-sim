# Radar sensor

**Code:** `src/swarmtrack/sensing/radar_sensor.py` (`RadarSensor`); angle wrapping in `src/swarmtrack/core/angles.py`. There is also a simpler linear `PositionSensor`, used in `examples/demo_kf.py`.

## What it is
A sensor at position $p_s$ that measures, for a target at $p$, with $d = p - p_s$:
$$h(x) = \begin{bmatrix} r \\ \text{az} \\ \text{el}\end{bmatrix} = \begin{bmatrix} \|d\| \\ \operatorname{atan2}(d_y, d_x) \\ \operatorname{atan2}\big(d_z, \sqrt{d_x^2+d_y^2}\big)\end{bmatrix},\qquad R = \operatorname{diag}(\sigma_r^2, \sigma_{az}^2, \sigma_{el}^2)$$
The defaults are $\sigma_r = 20$ m and $\sigma_{az} = \sigma_{el} = 5$ mrad. `measure` adds Gaussian noise and wraps the azimuth into $[-\pi, \pi)$. `to_cartesian` inverts $h$ (used to start new tracks), and `jacobian` is derived in `ekf.md`.

## Why we need it
It is the project's main sensor. Measuring in polar coordinates makes the problem nonlinear, which is the real-world reason EKFs and UKFs exist.

## Intuition
The noise region is not a sphere. At range $r$, an angular error $\sigma$ becomes a cross-range error of about $r\sigma$. At 5 km that is 25 m, comparable to the 20 m range error. At 50 km it would be 250 m, and the uncertainty would look like a thin "banana" or pancake. The farther away the target, the more cross-range dominates.

## Failure modes
- **Wrap-around.** Azimuth jumps from +π to −π. Every subtraction of angles (innovation, sigma-point spread, gating) has to wrap the difference. Elevation stays in $[-\pi/2, \pi/2]$ and does not wrap.
- **Zenith singularity.** Directly above the sensor, azimuth is undefined and the Jacobian's $1/\rho$ terms blow up.
- **Biased conversion.** `to_cartesian` of a noisy measurement is a biased estimate of the position at long range: averaging over a curved arc pulls the point inward. Here this only affects track initialization.
- **Idealizations.** The sensor's own position is assumed perfectly known (no navigation error), there are no range or angle biases, and there is no range-rate (Doppler) channel.
