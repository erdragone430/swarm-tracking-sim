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

## Information-driven repositioning
**Code:** `src/swarmtrack/control/planner.py` (`plan_goal`, `expected_gain`, `repulsion`); controller `"info"`.

Every `replan_period` steps (5), each drone samples 16 candidate positions on a horizontal circle it can reach before the next replan (radius v_max · 5 s = 750 m), plus staying put. It scores each candidate by the **expected information gain** of its sensors on the tracks its beams are assigned to, the same quantity the beam policy uses ([sensor_management.md](sensor_management.md)):

$$ \text{score}(c) = \sum_{t} P_d\,\big(\ln\det(H_c P_t H_c^\top + R) - \ln\det R\big), $$

where H_c is the sensor Jacobian evaluated as if the sensor were at c. Candidates closer than a 1500 m standoff to any track are excluded. The drone flies to the best one. For a radar, the gain grows as it gets closer, because cross-range error is range × angle error; for bearing-only sensors, geometry (the crossing angle between sensors) would matter more.

## Collision avoidance
A repulsive velocity from every other drone closer than d_act:

$$ v_{\text{rep}} = k_{\text{rep}}\Big(\frac{1}{d - d_{\min}} - \frac{1}{d_{\text{act}} - d_{\min}}\Big)\,\hat u $$

It is zero at d_act and unbounded as d → d_min. It is added to the saturated goal velocity before the velocity loop saturates again, so near d_min it overrides the goal. Sizing matters. Two drones closing head-on at 2·v_max need 2 · v_max²/(2 a_max) = 180 m to stop, so the term must exceed ~2 v_max that far out. With k_rep = 2000 m²/s, two drones head-on at 30 m/s closed to **41 m** (below d_min = 50 m). With 10 000 m²/s they stop 105 m apart. Tests: head-on, near-miss and a four-way crossing through a common centre.

## Result
`configs/drones.toml`: the beams scenario, with the two precise one-beam radars on drones starting at (8000, 0, 500) and (0, 8000, 500), and a static surveillance radar. 100 paired runs, seed 15 (`uv run python examples/compare_drones.py 100 15 16`, `docs/results/drones_*`):

| drones | OSPA [m] | RMSE\* [m] | trace(P_pos) [m²] |
|---|---|---|---|
| hold (static) | 32.13 ± 0.62 | 10.14 ± 0.22 | 111.7 ± 3.2 |
| info (repositioning) | 31.83 ± 0.64 | 9.66 ± 0.24 | 101.6 ± 3.2 |
| paired difference | −0.30 ± 0.15 | −0.48 ± 0.13 | −10.1 ± 1.5 |

All three differences are significant after Bonferroni (10 metrics). The gain is real but modest (−9% position uncertainty). The targets fly at ~72 m/s and the drones at most 30 m/s, so the drones cannot follow them; they can only shorten the range for a while.

**Separation.** In the main scenario the two drones never came closer than ~8 km, so separation was never at stake. In a stress variant (three drones starting 400 m apart, each planning on its own; 100 runs, seed 16), 14 runs entered the 300 m repulsion range. The closest approach over all runs was 232.9 m, against d_min = 50 m.

\* RMSE counts only truth–track pairs matched within 100 m.

## Failure modes
- **Turns too tight for the limits.** An orbit needs $v^2/\rho \le a_{\max}$; beyond that, the drone flies a wider circle.
- **The feedforward assumes the drone is on the circle**; far from it, the proportional term dominates and the approach is slower.
- **Known positions.** The drone's own position is known exactly (no navigation error), as stated in the README limitations.
- **Myopic planning.** Goals are scored on the current tracks and covariances, one replan ahead. A target the drone cannot keep up with is chased and then lost.
- **Deadlock.** Repulsion between drones with opposed goals on one line can stall them (a classic potential-field problem). Separation still holds, but the goals may not be reached.
