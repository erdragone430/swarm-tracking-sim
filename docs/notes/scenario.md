# Scenario generator (truth, detections, clutter)

**Code:** `src/swarmtrack/world/targets.py` (`TargetTruth`, `simulate_cv_target`, `simulate_scenario`) and `src/swarmtrack/sensing/scan.py` (`generate_scan`).

## What it is
A simulator of the "world" the tracker has to explain:

1. **Truth.** `simulate_scenario` creates `n_targets` CV targets. Each one is born at a step drawn uniformly from $[0, n_{steps}/2)$ and lives for $\mathcal U\{20, \dots, n_{steps} - \text{birth}\}$ steps. Its start position is drawn from $\mathcal N(\text{birth\_pos}, 300^2 I)$ and its velocity from $\mathcal N(\text{birth\_vel}, 10^2 I)$. `state_at(k)` returns `None` outside the target's lifetime.
2. **Scan.** At each step `generate_scan` does the following:
   - each live target is **detected** with probability $P_d$ (a Bernoulli draw), and a detection is a noisy radar measurement;
   - the number of **false alarms** (clutter) is Poisson($\lambda$), and they are spread uniformly over the box $r \in [r_{min}, r_{max}]$, az $\in [-\pi, \pi)$, el $\in [\text{el}_{min}, \text{el}_{max}]$;
   - the result is returned together with `origin` (target id, or −1 for clutter). Only metrics and tests may look at `origin`. The tracker never sees it.

## Why we need it
Tracking is hard because of three things: *missed detections*, *false alarms*, and *unknown, changing target numbers*. This generator controls each of them with one parameter ($P_d$, $\lambda$, and the birth/death times), so experiments can vary one difficulty at a time.

## Key numbers (defaults)
$P_d = 0.9$, $\lambda = 3$ per scan, 3 targets, 100 steps, targets near (4000, 3000, 1500) m moving at about 72 m/s.

## Intuition
"Uniform in (r, az, el)" is **not** uniform in space. The density per m³ is proportional to $1/(r^2 \cos \text{el})$, so clutter is much denser close to the radar. The default targets are at about 5 km, where clutter is sparse, so the scenario is fairly easy for gating.

## Failure modes / limitations
- Randomness comes from separate named streams (`truth`, `sensor:<id>`, `clutter:<id>`, see `experiments.md`). Truth is a single stream, so turning on an option that draws more truth randomness (for example maneuvers) changes the later targets' trajectories too.
- `simulate_scenario` fails for `n_steps < 37`: the minimum lifetime of 20 steps makes the range of possible lifetimes empty.
- Measurements are **not shuffled**: detections come first in target order, then clutter. The tracker doesn't use `origin`, but the order still leaks into tie-breaking in assignment and into the order in which new track IDs are given out. A tracker must never rely on that order.
- Births happen only around one point (`birth_pos`) and there are no maneuvers (task T03).
