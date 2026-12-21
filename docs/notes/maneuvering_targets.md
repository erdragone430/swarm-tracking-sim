# Maneuvering targets

**Code:** `src/swarmtrack/world/targets.py` (`ManeuverConfig`, `simulate_maneuvering_target`, mode constants `CV`, `TURN`, `ACCEL`); `ct_F` in `src/swarmtrack/estimation/models.py`. Enabled with `Config.maneuver = ManeuverConfig(...)` or the `[maneuver]` table in `configs/maneuvering.toml`.

## What it is
A truth generator in which each target flies a sequence of **segments**. Each segment lasts 10–30 steps (uniform) and is one of:

- a **coordinated turn** (probability 0.5): the horizontal velocity rotates at a constant rate ω, with |ω| uniform in [0.05, 0.15] rad/s (about 3–9°/s) and a random sign; speed is constant;
- a **constant along-track acceleration** (probability 0.2): $a$ along the velocity direction at the start of the segment, with |a| uniform in [1, 4] m/s² and a random sign (speeding up or braking), active only while the speed stays within [20, 150] m/s;
- **constant velocity** otherwise.

The small random acceleration (q) of the CV model is added on top in every segment. `TargetTruth.modes[k]` records the segment kind of the transition k → k+1, which is useful for scoring mode estimation (IMM, task T04) and for plots.

## Why we need it
Real targets turn and accelerate. A filter built for nearly constant velocity has to treat a turn as noise. Either it lags behind (small q) or it is noisy all the time (large q). This scenario is the test bed for maneuver-aware filtering (IMM) in T04.

## Key equations
Coordinated turn, exact for constant ω over a step of length $T$ (with $s = \sin\omega T$, $c = \cos\omega T$):
$$\begin{aligned}
x' &= x + \tfrac{s}{\omega} v_x - \tfrac{1-c}{\omega} v_y, &\quad v_x' &= c\,v_x - s\,v_y,\\
y' &= y + \tfrac{1-c}{\omega} v_x + \tfrac{s}{\omega} v_y, &\quad v_y' &= s\,v_x + c\,v_y,
\end{aligned}$$
and $z$ is constant-velocity. As $\omega \to 0$, this tends to the CV matrix. The centripetal acceleration is $\omega \|v_{xy}\|$, so at 72 m/s, ω = 0.15 rad/s is about 10.8 m/s² (1.1 g).

Acceleration segment: $p' = p + vT + \tfrac{1}{2}aT^2$, $v' = v + aT$ with a fixed vector $a$.

## Intuition
To a CV filter, a turn looks like a *persistent* acceleration of several m/s². Compare that with the filter's assumed white acceleration of σ = √q ≈ 0.7 m/s². The prediction is systematically off to the outside of the turn, the innovations are biased, NEES climbs, and in the worst case the true detection falls outside the gate.

## Failure modes / limitations
- **Abrupt mode switches.** The turn rate jumps instantly at segment boundaries. Real aircraft roll into a turn over a second or two.
- **Turns only in the horizontal plane;** climbs come only from process noise.
- **Truth draws shift.** Enabling maneuvers draws extra random numbers from the `truth` stream, so the targets differ from the CV scenario with the same seed. Comparisons between *trackers* on the maneuvering scenario stay paired; comparisons "CV vs. maneuvering scenario" do not.
- **Speed band.** An acceleration segment stops accelerating once the speed leaves [20, 150] m/s (`speed_range`), and the target continues at constant velocity. Without this, braking at 4 m/s² for up to 30 steps would stop a 72 m/s target and reverse it, which happened in about half of the long braking segments.
