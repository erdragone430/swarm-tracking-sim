# Camera sensor (bearing-only) and fusion

**Code:** `src/swarmtrack/sensing/camera.py` (`CameraSensor`, `triangulate`, `triangulation_cov`), `TriangulationInitiator` in `tracking/initiation.py`, `SensorConfig(kind="camera")`. Experiment: `examples/compare_camera.py`.

## What it is
A camera measures only the **direction** to a target, z = [azimuth, elevation], with noise σ (1 mrad here). It sees targets inside its field of view: half-angles around a boresight direction, plus a maximum range. It detects with probability P_d and adds false positives uniformly over the image.

## Why it matters
Angles from a camera are far more precise than radar angles (1 mrad vs. 5 mrad here), but the camera gives **no range**. One camera can refine an existing track's cross-range position, but it can never start a 3-D track: a bearing is a whole ray. So `CameraSensor` has no `to_cartesian`, and the tracker only lets it update tracks.

## Key equations
Measurement (world-aligned axes, d = target − camera):
$$az = \operatorname{atan2}(d_y, d_x),\qquad el = \operatorname{atan2}(d_z, \sqrt{d_x^2 + d_y^2})$$
The Jacobian rows are the radar's azimuth and elevation rows (`test_camera_h_jacobian_fd`).

**Triangulation** with two cameras. Each bearing is a ray $c + s\,u$. The closest points of rays a and b solve a 2×2 linear system for the depths s, t; the estimate is their midpoint. The **miss distance** $|p_a - p_b|$ says how well the rays agree. Its noise scale is roughly $s^2\sigma_a^2 + t^2\sigma_b^2$ (lateral error grows with depth), so the gate is
$$\frac{\text{miss}^2}{s^2\sigma_a^2 + t^2\sigma_b^2} < \chi^2_{0.99}(1) = 6.63,\quad s > 0,\ t > 0,\ \text{point inside both fields of view.}$$
Candidate pairs are assigned with Hungarian on this cost, so each bearing is used once. The midpoint's covariance is $J\,\mathrm{diag}(R_a, R_b)\,J^\top$, with J numerical (checked against Monte Carlo in `test_triangulation_two_cameras`). Triangulated points then go through the same two-point stage as radar detections, which gives velocity from two frames.

## Ghosts
With several targets, a bearing from camera a and a bearing *of a different target* from camera b can also intersect: a **ghost**. In 3-D, two random rays almost never meet exactly. So the gate rejects most ghosts: targets 360 m apart give ghost rays that miss by ~95 m, far outside the gate (`test_ghost_pair_rejected_by_gate`). Close targets (60 m) produce ghosts that pass the gate. Then the assignment must choose the exact pairs, which it does when the geometry allows (`test_cross_camera_association_two_targets`). Remaining ghosts must die in confirmation: a ghost moves inconsistently, so later frames don't keep it alive.

## Measured
Baseline scenario, fresh seed 10, 1000 paired runs, Bonferroni over 14 comparisons. Radar at the origin; camera A at the origin and camera B at (8000, −2000, 0), both aimed at the middle of the target area. Data: `docs/results/camera_*`. RMSE counts only pairs matched within 100 m.

| sensors | OSPA [m] | RMSE [m] | ID switches | continuity | false tracks/step | conf. delay | NEES |
|---|---|---|---|---|---|---|---|
| radar | 28.15 | 27.79 | 0.069 | 0.941 | 0.113 | 2.38 | 6.16 |
| radar + camera B | 16.57 | 17.88 | 0.046 | 0.966 | 0.056 | 1.35 | 6.16 |
| cameras A + B | 12.92 | **7.87** | 0.011 | 0.936 | 0.056 | 2.60 | 6.13 |
| cameras A + B + radar | **9.44** | 7.61 | 0.027 | 0.964 | 0.030 | 1.48 | 6.23 |

- **Radar + one camera:** OSPA −11.58 ± 0.16, RMSE −9.92 ± 0.16, confirmation 1.0 step sooner, NEES unchanged (6.16). The camera adds precise cross-range information and the filter stays consistent.
- **Two cameras alone** are already very accurate. 1 mrad at ~5 km is ~5 m laterally, and two viewpoints 77° apart turn that into ~8 m in 3-D, 3.5× better than the radar.
- **Adding the radar to two cameras:** OSPA −3.49 ± 0.09, mostly from faster confirmation (−1.12 steps) and better continuity (+0.028). RMSE improves only −0.27 ± 0.07, since the cameras dominate accuracy. ID switches are slightly *up* (+0.016 ± 0.010): the radar's own clutter tracks occasionally interfere.
- **Ghost tracks vs. number of targets** (two cameras, exploratory, no CIs compared): false tracks per step 0.018 / 0.056 / 0.098 / 0.165 for 1 / 3 / 5 / 8 targets. That is about 0.02 per target, rising only slightly, with confirmation delay flat at ~2.6 steps. The gate plus confirmation keep ghosts in check at this target spacing (births spread ±300 m). The metric does not tell ghost tracks from tracks started by two false positives.

## Failure modes
- **Bad geometry.** Nearly parallel rays (a target far away along the baseline) give huge triangulation errors; the covariance grows to match, but tracks start late or not at all.
- **Dense targets.** When targets are closer than the ghost-gate scale (~100 m here), ghost pairs pass the gate and the assignment can pick them.
- **Same-time frames required.** Triangulation needs both cameras' frames at the same time; unsynchronized cameras need a different initiator.
- **Camera noise worse than radar angles** would remove most of the gain. Only 1 mrad was tested.
