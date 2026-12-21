# Multi-sensor fusion (several radars, timestamped scans)

**Code:** `SensorConfig` / `Config.sensors` and the scan loop in `experiments/runner.py`; `Scan` in `sensing/scan.py`; `Tracker.step(Z, sensor, t)` and `Tracker.advance(t)`. Experiment: `examples/compare_sensors.py`.

## What it is
Several sensors feed **one** tracker. Each sensor produces timestamped scans `Scan(sensor_id, t, Z, origin)` on its own schedule (period, offset in steps). The tracker processes scans in time order: predict every track to the scan time, then gate → associate → update against *that* sensor's measurement model. This is **sequential (measurement-level) fusion**, one scan at a time.

## Why sequential updates are enough
For a linear-Gaussian model, updating with sensor 1 and then sensor 2 gives exactly the same posterior as one update with the stacked measurement $[z_1; z_2]$, $H = [H_1; H_2]$, $R = \mathrm{diag}(R_1, R_2)$, as long as the two noises are independent (`test_sequential_update_equals_stacked_update`). So sensors can be added without building joint measurement vectors, and they need not scan at the same time. With nonlinear sensors (EKF) the equivalence is approximate, because the second update re-linearizes at the improved estimate, which is if anything better.

## Key rules
- **Time.** dt = t_scan − t_previous. dt = 0 (a second scan at the same time) skips the prediction. If no sensor scans at a step, `advance(t)` predicts the tracks so the metrics compare states at the same time.
- **Misses** count per scan of a sensor whose field of view contains the track. With two synchronous radars a target is "seen" twice per step, so both `n_confirm` (hits) and `max_miss` (misses) run twice as fast in steps.
- **Births** only from sensors with `to_cartesian` (radars, not bearing-only cameras). Each radar has its own two-point initiator, pairing measurements from two of *its own* scans.
- **Common random numbers.** Radar i draws from its own streams `sensor:radar<i>` and `clutter:radar<i>`. Adding a radar leaves the truth and the other radars' measurements bitwise unchanged (tested).

## Measured
Radar 0 at the origin; radar 1 at (8000, 0, 0); default noise. Fresh seed 9, 1000 paired runs, Bonferroni over 14 comparisons per scenario. Data: `docs/results/sensors_*`. RMSE counts only pairs matched within 100 m. CV-EKF, tracker q = truth q.

| scenario | setup | OSPA [m] | RMSE [m] | ID switches | continuity | conf. delay [steps] | NEES |
|---|---|---|---|---|---|---|---|
| straight | one radar | 28.17 | 27.80 | 0.076 | 0.942 | 2.41 | 6.17 |
| straight | two, synchronous | **17.74** | **18.49** | 0.075 | 0.969 | 1.29 | 6.15 |
| straight | two, alternating at half rate | 27.19 | 24.25 | 0.133 | 0.920 | 3.37 | 6.32 |
| maneuvering | one radar | 41.98 | 42.56 | 6.90 | 0.854 | 2.41 | 55.0 |
| maneuvering | two, synchronous | 28.66 | 33.47 | **7.54** | 0.947 | 1.29 | **63.0** |
| maneuvering | two, alternating at half rate | 42.19 | 40.44 | 7.04 | 0.801 | 3.38 | 55.5 |

Paired differences against one radar:
- **Two synchronous radars** on straight flight: OSPA −10.43 ± 0.15, RMSE −9.30 ± 0.17, confirmation 1.12 steps sooner, NEES unchanged (still consistent).
- On maneuvering targets: OSPA −13.33 ± 0.18 (mostly better continuity, +0.093). But **ID switches +0.65 ± 0.08 and NEES +8.0 ± 0.6**. Twice the data shrinks P while the CV model's turn error stays the same, so the filter becomes *more* overconfident and swaps more. More data does not fix a wrong motion model; the IMM does (see `imm.md`).
- **Alternating at half rate** (same number of scans per second as one radar, but two viewpoints): RMSE improves (−3.55 ± 0.21 straight, −2.12 ± 0.21 maneuvering), because the two geometries complement each other's poor range-vs-cross-range accuracy. But confirmation is about 1 step later (+0.96) and continuity drops (−0.023 / −0.053). Each radar's initiator needs two of its own scans, now 2 steps apart, and a track can't be continued from the other radar's first detection. On maneuvering targets OSPA is no better (+0.20 ± 0.18).

## Failure modes
- **Per-sensor initiation** wastes the other sensor's detections at birth. Cross-sensor initiation (pairing a radar-0 and a radar-1 detection) is the fix if staggered sensors matter.
- **Q over a split interval.** `cv_Q` assumes the acceleration is constant over each step. Q(dt₁) followed by Q(dt₂) is *not* Q(dt₁ + dt₂), whereas F composes exactly (`test_variable_dt_predict_composes`). Irrelevant for the schedules here (dt is always 0 or one step). Arbitrary scan times would call for the continuous white-noise Q.
- **IMM and irregular dt.** The IMM is built for one step and refuses other dt values.
- **Independent noise assumed.** Correlated errors between sensors (shared clock or registration bias) would make sequential fusion overconfident.
- **Perfect registration.** Sensor positions and clocks are known exactly.
