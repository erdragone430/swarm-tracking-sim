# Findings in full

Every result of the project with its numbers, conditions and commands. The [README](../../README.md) shows the strongest ones. Numbers come from committed files in `docs/results/` (a JSON file records command, git revision and seed). Negative results are reported as they came out. Findings 1–10 are the tracking core, 11 decides where sensors look, 12–14 move the drones and decentralize tracking, 15 learns beam assignment, 16 is camera perception, 17 follows targets through a city.

## 1. Where the ID switches came from

The first version of the tracker averaged about 1 ID switch per run on just 3 well-separated targets. The chain of causes was:
- New tracks started with zero velocity, which gives a huge predicted uncertainty.
- The assignment cost (squared Mahalanobis distance) *rewards* huge uncertainty, so fresh tracks stole detections from established ones.

Two independent fixes address the same cause: **two-point initialization** (velocity measured from two scans) and a **Gaussian-likelihood assignment cost** (d² + ln|2πS|). Each alone removes most of the switches. Once two-point initialization is in place, the likelihood cost adds nothing measurable. Two-point initialization is now the default. Details: [track_initialization.md](track_initialization.md).

1000 paired runs, seed 0, mean difference ± 95% CI:

| change | ID switches / run | OSPA [m], clutter 3/scan | OSPA [m], clutter 30/scan |
|---|---|---|---|
| two-point vs. single-point init | 1.016 → 0.057 (−0.96 ± 0.09) | −1.46 ± 0.13 | −8.38 ± 0.29 |
| likelihood vs. Mahalanobis cost (single-point init) | −0.93 ± 0.09 | −1.32 ± 0.13 | −0.52 ± 0.15 |
| likelihood vs. Mahalanobis cost (two-point init) | −0.01 ± 0.02 | −0.01 ± 0.03 | −0.01 ± 0.03 |

Commands: `uv run python examples/compare_init.py 1000 0` and `uv run python examples/compare_gnn_cost.py 1000 0`. Data: `docs/results/init_*`, `docs/results/gnn_cost_*`.

## 2. Tuning track management is a trade-off, not an optimum

Sweeping the confirmation threshold and the coasting length (1000 runs per cell; `uv run python examples/sweep_tracking.py 1000 2`):
- Longer coasting raises OSPA (+7.9 m at 12 missed scans vs. 5) and false tracks.
- Very short coasting lowers OSPA but adds ID switches.
- Stricter confirmation lowers continuity (0.968 → 0.885 from 2 to 5 required hits, at 5 missed scans; per-cell summary in `docs/results/sweep_nconfirm_maxmiss.csv`).

Details: [track_management.md](track_management.md). Figures: `docs/figures/sweep_*.png`.

![OSPA over the sweep grid](../figures/sweep_ospa_heatmap.png)

## 3. EKF vs. UKF: no difference once initialization is right

On 1000 paired runs per scenario the two filters are statistically equivalent at the default sensor noise. A UKF advantage in ID switches at high angle noise was confirmed on fresh seeds with the old zero-velocity initialization (−0.073 ± 0.031 per run), but **not** with two-point initialization (−0.008 ± 0.017; both intervals corrected for 2 comparisons). Details: [ukf.md](ukf.md).

## 4. Maneuvering targets: an IMM pays off, and a smarter turn model does not add much

Targets that turn at 0.05–0.15 rad/s and accelerate at up to 4 m/s² break a constant-velocity filter: OSPA rises from 28 to 42 m and ID switches from 0.06 to 6.9 per run. All filters were tuned on separate seeds (seed 1000), including the CV filter's own q, so the baseline is fair. On fresh seeds (1000 paired runs each):

| maneuvering targets | OSPA [m] | RMSE\* [m] | ID switches |
|---|---|---|---|
| CV, q = truth | 41.5 | 42.4 | 6.84 |
| CV, tuned q (100) | 34.2 | 37.7 | 0.16 |
| IMM A: CV + turns at ±0.1 rad/s | **31.6** | **33.7** | 0.25 |

- IMM A − tuned CV: OSPA −2.63 ± 0.10 m (seed 6).
- The price on straight flight: IMM A − CV is +1.31 ± 0.07 m OSPA (+4.7% of CV's mean) and +2.25 m RMSE (+8.2%). That is mostly a tuning artifact. Re-tuned on a mix of straight and maneuvering targets, the cost drops to +0.53 ± 0.05 m OSPA (+1.9%) and +0.93 ± 0.07 m RMSE (+3.3%), while the gain over tuned CV on maneuvering targets stays at −2.78 ± 0.15 m (seed 13).
- IMM B estimates the turn rate in the state (7-D, nonlinear prediction). It is **not** better than A: B − A is −0.04 ± 0.06 m OSPA on maneuvering targets and +0.12 ± 0.02 m on straight flight (seed 7). With the large process noise the tuner prefers for the turn mode, the exact rate stops mattering. B is ahead only at low process noise, where both are worse overall.

![CV filter and IMM on the same turning targets (seed 0)](../media/cv_vs_imm.gif)

*Same targets, same measurements, seed 0: the CV filter with the true q loses and replaces a track 10 times, the IMM never. The tuned CV filter also keeps every track in this run, but with a larger error than the IMM. `uv run python examples/animate_demo.py 0`.*

Details, equations and failure modes: [imm.md](imm.md). Commands: `uv run python examples/compare_imm.py 1000 6`, `uv run python examples/compare_imm_b.py 1000 7`, `uv run python examples/compare_imm_mixed.py 1000 13`; tuning (seeds ≥ 1000) with `examples/tune_imm.py`.

## 5. More sensors help, unless the motion model is wrong

A second radar at (8000, 0, 0), scanning in sync, cuts OSPA by 10.4 ± 0.2 m on straight flight. With the CV filter on maneuvering targets it also cuts OSPA (−13.3 m), but it *raises* ID switches (+0.65 ± 0.08) and NEES (+8). Twice the data makes the filter more confident, while its model error stays the same. Two radars alternating at half rate improve RMSE but confirm tracks about a step later, because each radar's initiator waits for two of its own scans. Details: [multi_sensor_fusion.md](multi_sensor_fusion.md). Command: `uv run python examples/compare_sensors.py 1000 9`.

## 6. A wrong R hurts much more than a wrong q, and only in one direction

Telling the tracker the measurement noise is half its true variance costs +5.7 m OSPA and +2.4 ID switches per run. Doubling it slightly *helps* (−0.2 m, fewer ID switches), because wider gates lose fewer true detections. A factor of 2 on q costs at most 0.3 m. Details: [consistency.md](consistency.md). Command: `uv run python examples/robustness.py 1000 8`.

## 7. Cameras: precise angles, no range

A bearing-only camera (1 mrad) cannot start a track alone, but it sharpens radar tracks: radar + one camera cuts OSPA by 11.6 ± 0.2 m. Two cameras triangulating on their own reach 7.9 m RMSE, 3.5× better than the radar. Adding the radar to them mostly buys faster confirmation (−1.1 steps). Ghost intersections between wrong bearing pairs are mostly rejected by a ray-miss gate; false tracks grow about linearly with the number of targets (up to 8 tested). Details: [camera_sensor.md](camera_sensor.md). Command: `uv run python examples/compare_camera.py 1000 10`.

## 8. JPDA does not help here

Exact JPDA (enumeration per gate cluster) makes no difference at 3–60 clutter points per scan. The radar is so precise that a gate almost never contains a false alarm: 0.08% of clusters held more than one measurement (console output, not saved in a file). In a deliberately crowded, noisy scenario (8 targets, 4× the angle noise) it is *worse* than GNN, with +0.52 ± 0.10 ID switches per run, consistent with track coalescence. A likelihood-ratio GNN cost, which prices "missed + clutter" against each pairing, slightly reduces ID switches there (−0.07 ± 0.03). Details: [jpda.md](jpda.md). Command: `uv run python examples/compare_jpda.py 200 11 1000 12` (200 runs per clutter level on seed 11, 1000 crowded runs on seed 12).

## 9. Hundreds of targets

An opt-in fast path (`Config.fast`) uses a KD-tree pre-gate, vectorized gating, per-component assignment and vectorized matching. It runs 13.9× faster than the reference loops at 300 targets (137 vs. 1907 ms per scan; one run, seed 0) and makes the same associations at every scan, checked on 200 seeded runs. The loops stay the default so earlier results remain bitwise reproducible. Details: [scaling.md](scaling.md). Command: `uv run python examples/bench_scaling.py`.

## 10. C++ helps the kernel, not the tracker

An optional nanobind extension (`cpp/`, `uv sync --group cpp`) gates all tracks against all measurements in one call. It matches the Python reference to 1e-12 and runs 6–7.7× faster than the batched NumPy version (32.6 vs. 195 ms for 1000 × 1030 pairs). End to end at 300 targets it gains only 3–12% over NumPy across three runs (only the last one is saved: 70.4 vs. 79.6 ms per scan): batching gives the gain, and the remaining time is per-track Python work. Without a compiler the package falls back to NumPy automatically. Details: [cpp_acceleration.md](cpp_acceleration.md). Command: `uv run python examples/bench_kernels.py`.

## 11. Point the beams where the information is

With steerable sensors (one beam each) and more targets than beams, assigning beams to tracks by expected information gain, Pd·(ln det S − ln det R), beats every simple rule. Against round robin it gives −2.34 ± 0.23 m OSPA and 20% less position uncertainty; against random, −3.28 ± 0.26 m; "nearest first" is worst (+10.1 m). The solver hardly matters: an ε-auction matches the Hungarian optimum, and greedy is within noise on OSPA. Round robin does keep slightly fewer ID switches (−0.10 ± 0.06), because the one-step gain is myopic. Scenario: a surveillance radar every 5 steps plus two precise one-beam radars, 6 targets; 200 paired runs, seed 14. Details: [sensor_management.md](sensor_management.md). Command: `uv run python examples/compare_policies.py 200 14`.

![Beam-pointing policies](../figures/policies.png)

## 12. Drones that move to see better, without colliding

The two beam radars of finding 11, mounted on drones (point-mass dynamics, |v| ≤ 30 m/s, |a| ≤ 5 m/s²), pick their next position by expected information gain on their assigned tracks. Against hovering drones this lowers position uncertainty by 9% (trace(P) −10.1 ± 1.5 m²) and OSPA by 0.30 ± 0.15 m (100 paired runs, seed 15). The gain is modest because the targets outrun the drones. A barrier-shaped repulsion keeps drones apart. The first gain was too weak for drones flying head-on (a unit test caught it); after re-sizing it from the braking distance, the closest approach over 100 stress runs is 232.9 m (minimum 50 m). Details: [drones.md](drones.md). Command: `uv run python examples/compare_drones.py 100 15 16`.

![Closed sense → decide → act loop (seed 1)](../media/closed_loop.gif)

*Two drones aim their beams at the tracks with the most expected information gain and fly to where that gain is larger; a ground radar starts the tracks. `uv run python examples/animate_closed_loop.py 1`; see [closed_loop.md](closed_loop.md).*

## 13. Decentralized tracking: sharing tracks is not enough, sharing evidence closes the gap when links are reliable

With one tracker per platform exchanging tracks with its neighbours, covariance intersection keeps the fused tracks consistent (NEES 6.04; ideal 6). Naive fusion, which assumes the nodes' errors are independent, double counts and becomes wildly overconfident (NEES 553). Against a central tracker with every measurement, decentralization costs +6.2 ± 0.2 m OSPA for two static radars. Dropout hurts gracefully (+0.7 m at 50% lost links). With drones it costs +15.1 ± 0.4 m (200 paired runs, seeds 17 and 18). Splitting OSPA into its parts (seed 30) shows two causes of about equal size. False tracks add +7.0 ± 0.4 m: nodes exchange what they see, not what they failed to see, so a clutter track that a drone's beam has already refuted survives on the radar node. Missed targets add +6.5 ± 0.4 m: nodes share only confirmed tracks, so the drones' beams cannot help confirm a new target, and confirmation takes +4.4 ± 0.2 s longer. Two opt-in messages address one cause each (seed 34, 200 paired runs): the outcome of every look at a track, hit or miss (−9.0 ± 0.4 m), and unconfirmed tracks that the beams can help confirm (−5.6 ± 0.4 m). **With both and perfect links, the drones match the central tracker** (−0.3 ± 0.3 m, not significant; −0.1 ± 0.3 m on fresh seed 36), and the tracks stay consistent (NEES 6.12). Unconfirmed tracks alone waste beams: the beam time spent on clutter tracks rises from 24% to 38%; with look outcomes it falls back to 21%. **With lost messages the match does not hold:** the gap to central is +2.0 ± 0.3 m at 20% loss and +5.8 ± 0.3 m at 50%, still far better than without the messages (+15.8 and +16.8 m). At 10 km range, where the drones hear only the radar node, it is +0.4 ± 0.2 m (not significant after correction). At 8 km or less both drones are cut off from the start and the messages change nothing (+49.1 m either way). All of this is one scenario with three platforms (seed 36, 200 paired runs). Counting the share window in each node's own scan periods instead of steps makes things worse (+7.5 ± 0.4 m, seed 31). Details: [decentralized_fusion.md](decentralized_fusion.md), [shared_evidence.md](shared_evidence.md). Commands: `uv run python examples/compare_decentralized.py 200 17 18`, `uv run python examples/ospa_breakdown.py 200 30 9`, `uv run python examples/compare_window_unit.py 200 31 9`, `uv run python examples/compare_shared_evidence.py 200 34 14`, `uv run python examples/evidence_robustness.py links 200 36 9`, `uv run python examples/evidence_robustness.py rule 200 37 3`.

## 14. At swarm scale, connectivity matters more than link quality

In a sweep over 2–8 drones × 3–12 targets × four link qualities (36 cells, 100 runs each, seed 19), decentralized tracking costs +10.5 to +16.5 m OSPA against one central tracker, even with perfect links. Degraded links add little (+0.5 to +1 m for 20% dropout) as long as the communication graph stays connected. Once a drone is cut off, it has no tracks to aim its beam at, and OSPA jumps by +15.7 to +20.7 m. Instrumented runs confirm that drones cut off for the whole run hold no tracks (seed 32). With infinite range and dropout alone, 50% lost links cost only +0.6 to +1.5 m, and even 80% stays below +5.5 m (seed 33). More drones help most when targets outnumber beams (centrally −8.2 m from 2 to 8 drones with 12 targets). Details: [swarm_scaling.md](swarm_scaling.md). Commands: `uv run python examples/sweep_swarm.py 100 19`, `uv run python examples/scoring_views.py 100 32 9`, `uv run python examples/sweep_dropout.py 100 33 9`.

![Swarm sweep](../figures/swarm_sweep.png)

## 15. A graph neural network learns beam assignment: no general advantage, but one robust niche

A permutation-equivariant network (`uv sync --group ml`) is trained to imitate the Hungarian assignment. Because a single training can mislead, the original network was retrained with five training seeds and all five were tested on the same fresh seed (40 runs per setting, seed 35):

| setting | exact or simple baseline (gap to optimum) | network, mean of 5 trainings [min, max] | trainings significantly better / worse |
|---|---|---|---|
| 2 drones × 12 targets (trained) | greedy 1.06% | 0.24% [0.18, 0.39] | 5 / 0 |
| 8 × 24 (unseen) | greedy 2.57% | 1.55% [1.27, 1.82] | 5 / 0 |
| 16 × 24 (unseen) | greedy 3.21% | 3.45% [1.69, 6.26] | 2 / 1 |
| 1 × 2 (unseen) | greedy 0% (exact) | 15.5% [0.4, 41.9] | 0 / 5 |
| 1 × 6 (unseen) | greedy 0% (exact) | 8.4% [1.9, 15.9] | 0 / 5 |
| neighbours only, 16 × 24, 5 km range | neighbourhood Hungarian 15.38% | 12.00% [11.11, 12.66] | 5 / 0 |
| neighbours only, 16 × 24, 9 km range | neighbourhood Hungarian 5.04% | 10.19% [9.62, 10.66] | 0 / 5 |

- **Where it was trained, it beats greedy at four of six sizes.** At 4 × 3 and 4 × 6 no training is significantly better (all 15 settings are in the note).
- **With full information there is no reason to use it.** Hungarian is exact and takes 5–21 µs against about 1 ms (timings from the original run). In the closed loop the saved network is within noise of it at a training size (+0.15 ± 0.20 m OSPA) and worse at 8 × 24 (+0.61 ± 0.20 m).
- **With one drone it is unreliable.** Every training loses to greedy, and how badly depends largely on the training seed. One input feature is constant with a single drone. A second model with that feature replaced also varies widely between trainings (0.7% to 27% at 1 × 6, seed 62).
- **The niche: drones that see only a few neighbours.** At 16 drones and 5 km range all five trainings beat the exact neighbourhood solution, by 2.7 to 4.3 points; the saved model did so on three separate test seeds (22, 50, 35). With larger neighbourhoods every training loses, and at the other two settings (8 drones at 5 km, 12 at 7 km) none wins.

A lookahead planner meant as a stronger teacher was no better than one-step Hungarian, so there was nothing to distil. Details: [gnn_assignment.md](gnn_assignment.md). Commands: `uv run python examples/gnn_seed_spread.py 40 35 10`, `uv run python examples/train_assignment_gnn.py 10 5 20`, `uv run python examples/compare_learned_policy.py 100 21`, `uv run python examples/local_assignment_study.py 4 20 22`, `uv run python examples/retest_local_assignment.py 40 50 4`, `uv run python examples/train_assignment_gnn_v2.py 10 20 51 4`, `uv run python examples/gnn_training_runs.py 4 20 62 4`.

## 16. From detector boxes to tracks

A perception module (`src/swarmtrack/perception/`) turns two cameras' detector boxes into bearings for the same tracker. A pinhole model maps pixels to bearings; calibration estimates the detector's noise and detection probability from hand-labelled frames, with confidence intervals. On synthetic detections it recovers the bearing noise (1.240 ± 0.020 mrad, true 1.25) and P_d (0.909 ± 0.008, true 0.9), and tracking with the estimates matches tracking with the true values (OSPA difference −0.17 ± 0.38 m; 50 runs, seed 23). Its false-positive rate there, 1.037 ± 0.032 per frame (true 1.0), looked slightly high; on ten fresh seeds it is 0.992 ± 0.010, and the estimate equals the number of false boxes actually drawn to within 0.0001 per frame on average, so the excess was chance, not a bias of the label matching (500 runs, seeds 52–61). No detector or video is bundled, for license reasons. Details: [perception.md](perception.md). Commands: `uv run python examples/perception_demo.py 50 23`, `uv run python examples/perception_fp_seeds.py 50 2 52 53 54 55 56 57 58 59 60 61`.

## 17. Following targets through a city

Five camera drones follow five targets between random buildings (300 × 300 m, buildings on 24% of the ground), 200 paired runs on unseen maps. Giving each drone its own target raises the time a target is in view from 45.7% to 83.7% (+38.1 ± 3.3 points, corrected for 64 comparisons). Choosing positions that buildings will not block adds 6.5 ± 1.6 points, and sharing all detections 3.3 ± 1.7, to 93.6%. Against one-to-one, the fair baseline, the full method gains 9.8 ± 2.0 points (corrected for 80 comparisons). The drones are given the building map, the number of targets, noisy starting positions and ideal communication. In the suburb (15% buildings) the full method reaches 95.6%. No collision and no violation of the safety distances in 6,080 runs.

- **Sharing does not pay off with 90° cameras in the city:** no significant gain in time in view (+1.4 ± 2.3 points) and twice the swaps between targets (0.52 → 1.02 per run).
- **The IMM makes no difference** (+0.1 ± 0.9 points in the city), so the constant-velocity filter stays the default.
- **3 drones, 5 targets:** one target per drone gives more time in view on average than an even split (58.0% against 45.7%), but less for the worst-covered target (11.2% against 18.1%).
- **Speed:** the full method falls from 96.6% to 85.9% in view when targets go from 0.3 to 0.8 times the drones' top speed, and to 81.5% at equal speed.

The sweeps have 40 runs per point and fewer points than planned, to limit the computing time. Details, a failure shown step by step, and what was expected before the runs: [urban_pursuit.md](urban_pursuit.md). Commands: `uv run python examples/urban_study.py main`, then `fewer`, `density`, `speed` and `plot`.

## Current baseline

(`Config()`: EKF, two-point init, 3 targets, P_d = 0.9, 3 clutter points per scan; 200 runs, seed 0): OSPA 28.05 ± 0.59 m, RMSE 27.94 ± 0.41 m\*, ID switches 0.070 ± 0.045, continuity 0.944 ± 0.002, false tracks 0.113 ± 0.003 per step, track NEES 6.13 ± 0.13 (6 = consistent). Command: `uv run python examples/baseline.py 200 0`; data: `docs/results/baseline_*`.

\* RMSE counts only truth–track pairs matched within 100 m, so a tracker that loses targets can show a lower RMSE. Always read it together with OSPA and continuity.
