# Sensor management: platforms, steerable beams, information-driven pointing

**Code:** `src/swarmtrack/sensing/platform.py` (`Platform`, `SteerableSensor`), `src/swarmtrack/decision/` (`policy.py`, `assignment.py`). Study: `examples/compare_policies.py` on `configs/beams.toml`.

## What it is
The "decide" step of sense → decide → act. Some sensors cannot look everywhere at once: a tracking radar forms one narrow beam per scan, and a gimballed camera points at one thing. With more targets than beams, something must choose **which track each beam looks at**. Without such a capacity limit there would be nothing to decide.

## Platforms
A `Platform(id, position, heading, sensors)` carries sensors. The sensors take their position from it, and a camera's boresight azimuth is given relative to the platform heading, so the FOV moves and turns with the platform. `set_pose` moves everything (used by mobile drones later). `Config.platforms` is an alternative to `Config.sensors`. Sensor IDs and random streams are the same either way, so a static platform with one radar reproduces the baseline bitwise.

## Steerable sensors
`SteerableSensor(base, capacity, beam_half_width)` wraps any sensor. Each scan, `point_at(positions)` aims at most `capacity` beams. A target is in view if the base sensor sees it **and** it lies within `beam_half_width` of a beam axis.
- Beams point at **positions** (predicted track positions), never at target IDs, so no truth leaks into the decision.
- The tracker uses the same `in_fov`, so a track counts a miss only when a beam was actually pointed at it.
- Clutter is the base sensor's clutter thinned to the beams. Thinning a Poisson process keeps its density, so `clutter_density`, which the tracker uses in JPDA and the likelihood-ratio cost, stays correct.

## The cost: expected information gain
For a track with predicted covariance P⁻ and a sensor with Jacobian H, noise R and detection probability P_d, a detection gives P⁺ = (I − KH)P⁻. The information gain is the drop in log-volume of the uncertainty ellipsoid:

$$ g = P_d\,(\ln\det P^- - \ln\det P^+) = P_d\,(\ln\det S - \ln\det R),\qquad S = H P^- H^\top + R $$

The second form follows from the matrix determinant lemma. It is cheap (one 3 × 3 determinant) and visibly ≥ 0, since S ⪰ R. It prefers tracks that are uncertain *in the directions this sensor measures well*, so geometry matters: a radar's precise range direction differs from one site to another.

The other candidate was the drop in trace(P). It was rejected because the trace adds m² and (m/s)² and depends on units; the log-det does not.

## Policies
All beam slots of the sensors scanning at a step are assigned jointly, one slot per track:
- **hungarian:** the assignment that maximizes total gain (optimal).
- **auction:** Bertsekas' ε-auction on the same gains, within n·ε of the optimum ([auction.md](auction.md)).
- **greedy:** repeatedly takes the largest remaining gain.
- **random**, **nearest** (tracks closest to a sensor first), **round_robin** (cycle over track IDs): baselines that ignore uncertainty.

Steered beams never search, so new targets must come from a non-steerable sensor. In the study, a surveillance radar starts tracks.

## Result
`configs/beams.toml`: 6 targets; a surveillance radar at the origin scans every 5 steps; two precise radars (σ_r 5 m, 1 mrad) at (8000, 0, 0) and (0, 8000, 0) have one beam each. 200 paired runs, seed 14 (`uv run python examples/compare_policies.py 200 14`, `docs/results/policies_*`). The table shows absolute means ± 95% CI; differences to Hungarian are paired, with Bonferroni over 5 pairs × 9 metrics.

| policy | OSPA [m] | RMSE\* [m] | trace(P_pos) [m²] | false tracks / step | continuity |
|---|---|---|---|---|---|
| hungarian | 31.90 ± 0.55 | 10.15 ± 0.18 | 114.1 ± 3.1 | 0.227 | 0.772 |
| auction | 31.92 ± 0.55 | 10.15 ± 0.18 | 114.1 ± 3.1 | 0.228 | 0.772 |
| greedy | 32.12 ± 0.56 | 10.29 ± 0.18 | 116.8 ± 3.2 | 0.229 | 0.770 |
| round_robin | 34.24 ± 0.58 | 10.67 ± 0.25 | 142.3 ± 4.6 | 0.315 | 0.755 |
| random | 35.18 ± 0.56 | 12.36 ± 0.31 | 201.9 ± 9.4 | 0.322 | 0.747 |
| nearest | 42.02 ± 0.65 | 26.55 ± 0.85 | 1742 ± 88 | 0.469 | 0.728 |

![Policies](../figures/policies.png)

- **Information-driven pointing wins clearly.** Against round robin, the best baseline: OSPA −2.34 ± 0.23 m, false tracks −0.088 per step, trace(P) −28 m² (all significant after Bonferroni). Random costs +3.28 ± 0.26 m OSPA; nearest +10.1 ± 0.5 m, because it keeps serving the same nearby tracks and starves the rest.
- **The solver hardly matters.** Auction equals Hungarian within the ε bound (OSPA +0.018 ± 0.026 m). Greedy is +0.22 ± 0.16 m OSPA (not significant after Bonferroni) and +2.7 ± 1.3 m² trace(P) (significant): with 2 beams and 6 tracks, greedy is rarely wrong.
- **One trade-off:** round robin has slightly *fewer* ID switches than Hungarian (−0.10 ± 0.06, significant). Visiting every track regularly keeps all tracks fresh, while the gain policy concentrates on the most uncertain ones.
- Continuity is low for all policies (~0.75). Confirmation needs three surveillance hits, 5 steps apart, unless a beam helps a tentative track.

\* RMSE counts only truth–track pairs matched within 100 m; read it with OSPA and continuity.

## Failure modes
- **Myopic.** The gain looks one scan ahead and ignores that a track left alone grows uncertain faster. Multi-step (non-myopic) scheduling would value round robin's regularity.
- **Beams narrower than the prediction.** If the predicted position error exceeds the beam width, the beam misses the target, and the tracker counts a miss on a track that was actually there.
- **Search.** All beams track; none search. Without a surveillance sensor, new targets are never found.
