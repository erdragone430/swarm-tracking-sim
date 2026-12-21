# Drones: dynamics and controllers

**Code:** `src/swarmtrack/control/drone.py` (`Drone`, `goto`, `orbit`); runner: `DroneConfig` on a `PlatformConfig`.

## What it is
The "act" step. A drone is a sensor platform that moves. The model is deliberately the simplest that still has inertia: a **point-mass double integrator** with speed and acceleration limits,

$$ \dot p = v,\qquad \dot v = a,\qquad |a| \le a_{\max},\quad |v| \le v_{\max}. $$

Real multirotors have attitude dynamics, drag and wind. For deciding *where* to fly over tens of seconds, the limits on speed and turn acceleration are what matter.

Integration uses semi-implicit Euler: the velocity is updated first, then the position. The command is saturated before the update and the new velocity after it, so the limits hold **exactly** at every step (`test_limits_respected`). The runner uses 10 substeps per simulation step.

## Controllers
- **Waypoint** (`goto`): a cascade. The desired velocity is $v_d = \mathrm{sat}(k_p (p^* - p), v_{\max})$ and the acceleration is $a = \mathrm{sat}(k_v (v_d - v), a_{\max})$. Unsaturated, this is the PD law $a = k_v k_p (p^* - p) - k_v v$. With $k_v \ge 4 k_p$ it is critically damped or slower, so no overshoot (defaults $k_p = 0.4$, $k_v = 1$, i.e. damping ratio 0.79). Far away, the velocity saturates and the drone cruises at $v_{\max}$.
- **Orbit** (`orbit`): the desired velocity is tangential at the orbit speed, plus proportional corrections of the radial and altitude errors, plus the **centripetal feedforward** $-v^2/\rho\,\hat r$.
- **Hold**: a waypoint at the start position.

## Why the feedforward matters
Without it, the first-order velocity loop lags the turning velocity command by about ω/k_v. That produces a constant outward drift of v·ω/k_v, which the radial correction can only balance with a constant error:

$$ e \approx \frac{v^2}{\rho\,k_v k_r} $$

This is 2.5 m at 25 m/s on a 500 m orbit, and it failed the < 2 m acceptance criterion in a test. With the feedforward, the late radial error is 0.10–0.45 m for 20–30 m/s on 200–500 m orbits.

## In the simulator
A `PlatformConfig(drone=DroneConfig(...))` moves its platform every step before the sensors scan, and the platform carries its sensors' positions along, so measurements are taken from where the drone is. The heading follows the horizontal velocity and is kept while hovering. A hovering drone reproduces the static platform bitwise.

## Failure modes
- **Turns too tight for the limits.** An orbit needs $v^2/\rho \le a_{\max}$; beyond that, the drone flies a wider circle.
- **The feedforward assumes the drone is on the circle**; far from it, the proportional term dominates and the approach is slower.
- **Known positions.** The drone's own position is known exactly (no navigation error), as stated in the README limitations.
