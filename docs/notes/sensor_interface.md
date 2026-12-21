# Sensor interface

**Code:** `src/swarmtrack/sensing/sensor.py` (`Sensor` protocol), `RadarSensor`, `generate_scan`, `core/angles.py: wrap_components`.

## What it is
Everything the tracker and the scan generator need to know about a sensor, behind one `typing.Protocol`:

| member | meaning |
|---|---|
| `id`, `position` | name, and where the sensor is |
| `dim_z`, `angle_idx` | measurement size, and which components are angles |
| `h(x)`, `jacobian(x)`, `R` | measurement model z = h(x) + v, v ~ N(0, R) |
| `measure(x, rng)` | one noisy measurement |
| `pd`, `in_fov(x)` | detection probability, field of view |
| `clutter(rng)` | false alarms of one scan, shape (n, dim_z) |
| `to_cartesian(z)` *(optional)* | only for sensors that can start a track alone (radar, not a camera) |

## Why we need it
Before this, the EKF, UKF and gate all did `y[1] = wrap_angle(y[1])`: they silently assumed a radar whose component 1 is azimuth. A camera measures [azimuth, elevation], so its angles sit at indices 0 and 1, and that hard-coded line would wrap the wrong value. Now every residual goes through `wrap_components(y, sensor.angle_idx)`, the gate threshold is χ²₀.₉₉(dim_z), and `generate_scan` takes Pd, FOV and clutter from the sensor. Adding a sensor means implementing the protocol and nothing else.

## Key equation
For an angular component, the residual must be the *short way round*: wrap(a) = ((a + π) mod 2π) − π. Without it, a target at azimuth π − 0.001 and a measurement at −π + 0.001 would be 6.28 rad apart instead of 0.002.

Elevation is not wrapped. It lives in [−π/2, π/2] and never crosses a seam in this geometry.

## Failure modes
- Forgetting an angle in `angle_idx` gives huge, rare residuals at the ±π seam: lost tracks on targets that cross it.
- A protocol is checked only by static type checkers and by `test_radar_implements_sensor_protocol`, not at runtime.

The refactor is pure: runs before and after are bitwise identical (EKF, UKF, IMM A and B, with clutter).
