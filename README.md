# swarm-tracking-sim

> **v0.5: all four levels plus perception.** Level 1 is the tracking core (findings 1–10), Level 2 decides where steerable sensors look (11), Level 3 moves the drones and decentralizes tracking (12–14), Level 4 learns beam assignment (15), and a perception module turns detector boxes into tracks (16). Every number in this README comes from a committed result file in `docs/results/` (a JSON file records the command, git revision and seed), and the command is given next to it. Negative results are reported as they came out.

A simulator of a drone swarm that **senses** targets with noisy sensors, **decides** whom to follow, and **acts** by moving to see better. The core is a multi-target tracker: radar and camera measurements with missed detections and clutter, Kalman-family and IMM filters, gating, GNN and JPDA association, track management, multi-sensor fusion, a fast path for hundreds of targets, and Monte Carlo evaluation with paired comparisons and confidence intervals. On top of it: beam assignment by expected information gain, drones that fly to where they see better, one tracker per drone with covariance-intersection fusion over a lossy network, a graph neural network for assignment, and a camera perception front end.

![Tracking maneuvering targets (seed 0)](docs/media/tracking_maneuvering.gif)

*A CV-model tracker on maneuvering targets: coloured lines are true paths, black dots detections, grey crosses clutter, squares with ellipses confirmed tracks (2σ). In this run the tracker breaks and restarts tracks in the turns, which is the motivation for the IMM filter (finding 4). `uv run python examples/animate_demo.py 0` (prints the run's metrics).*

## Quick start

```bash
uv sync
uv run pytest                                   # fast default suite
uv run pytest -m slow                           # long statistical tests
uv run python examples/demo_tracker.py          # one run, prints metrics, saves docs/ospa_demo.png
uv run python examples/compare_init.py 1000 0   # paired study, writes docs/results/init_*
```

Optional: `uv sync --group cpp` builds the C++ gating kernel (needs a C++17 compiler and CMake); without it everything falls back to NumPy. `--group bench` adds Numba for the kernel benchmark. `--group ml` adds PyTorch (CPU wheels) for the learned assignment of finding 15; its tests are skipped without it.

Run any configuration from a TOML file in `configs/` (keys are `Config` fields; unknown keys are an error):

```bash
uv run swarmtrack run configs/baseline.toml --runs 200 --seed 0 --out results/baseline
```

Parallel runs leave two CPU cores free by default (`--jobs -3`). It prints mean ± 95% CI per metric and writes `<out>.csv` (one row per run) and `<out>.json` (command, git revision, seed, config, summary).

## Architecture

```mermaid
flowchart LR
    W["world<br/>targets: birth, death,<br/>CV / turn / acceleration"] --> S["sensing<br/>radar [r, az, el], camera [az, el]<br/>P_d, Poisson clutter, scan times"]
    S --> TR
    subgraph TR["tracking (one Tracker per scenario)"]
        direction TB
        P["predict<br/>estimation: KF, EKF, UKF, IMM"] --> G["gate<br/>Mahalanobis, χ² threshold"]
        G --> A["associate<br/>association: GNN (Hungarian), JPDA"]
        A --> U["update + track management<br/>birth (two-point, triangulation),<br/>confirmation, deletion"]
    end
    TR --> M["metrics<br/>OSPA, RMSE, ID switches, continuity,<br/>false tracks, confirmation delay, NEES"]
    M --> E["experiments<br/>SeedSequence Monte Carlo,<br/>common random numbers, paired 95% CIs"]
    TR --> D["decision<br/>beam assignment by information gain:<br/>Hungarian, auction, greedy, learned"]
    D -->|"point beams"| S
    TR --> C["control<br/>drone dynamics, info-driven planner,<br/>collision repulsion"]
    C -->|"move platforms"| S
    TR <--> SW["swarm<br/>comm graph with dropout,<br/>covariance-intersection fusion,<br/>shared looks and unconfirmed tracks"]
    PE["perception<br/>detector boxes → bearings,<br/>noise calibration"] --> TR
```

Package layout follows the boxes: `src/swarmtrack/{world,sensing,estimation,association,tracking,metrics,experiments,decision,control,swarm,perception,viz}`. With decentralized tracking, each platform runs its own tracker and exchanges tracks with its neighbours (finding 13). Gating and assignment have an opt-in fast path (`association/fast.py`) and a batched kernel with an optional C++ backend (`association/kernels.py`, `cpp/`); the plain loops stay the reference.

Each component has a short learning note in [docs/notes/](docs/notes/README.md): what it is, why it is needed, the key equations and how it fails.

## Findings so far

**1. Where the ID switches came from.** The first version of the tracker averaged about 1 ID switch per run on just 3 well-separated targets. The chain of causes was:
- New tracks started with zero velocity, which gives a huge predicted uncertainty.
- The assignment cost (squared Mahalanobis distance) *rewards* huge uncertainty, so fresh tracks stole detections from established ones.

Two independent fixes address the same cause: **two-point initialization** (velocity measured from two scans) and a **Gaussian-likelihood assignment cost** (d² + ln|2πS|). Each alone removes most of the switches. Once two-point initialization is in place, the likelihood cost adds nothing measurable. Two-point initialization is now the default. Details: [docs/notes/track_initialization.md](docs/notes/track_initialization.md).

1000 paired runs, seed 0, mean difference ± 95% CI:

| change | ID switches / run | OSPA [m], clutter 3/scan | OSPA [m], clutter 30/scan |
|---|---|---|---|
| two-point vs. single-point init | 1.016 → 0.057 (−0.96 ± 0.10) | −1.46 ± 0.13 | −8.38 ± 0.29 |
| likelihood vs. Mahalanobis cost (single-point init) | −0.93 ± 0.09 | −1.32 ± 0.13 | −0.52 ± 0.15 |
| likelihood vs. Mahalanobis cost (two-point init) | −0.01 ± 0.02 | −0.01 ± 0.03 | −0.01 ± 0.03 |

Commands: `uv run python examples/compare_init.py 1000 0` and `uv run python examples/compare_gnn_cost.py 1000 0`. Data: `docs/results/init_*`, `docs/results/gnn_cost_*`.

**2. Tuning track management is a trade-off, not an optimum.** Sweeping the confirmation threshold and the coasting length (1000 runs per cell; `uv run python examples/sweep_tracking.py 1000 2`):
- Longer coasting raises OSPA (+7.9 m at 12 missed scans vs. 5) and false tracks.
- Very short coasting lowers OSPA but adds ID switches.
- Stricter confirmation lowers continuity (0.968 → 0.885 from 2 to 5 required hits, at 5 missed scans; per-cell summary in `docs/results/sweep_nconfirm_maxmiss.csv`).

Details: [docs/notes/track_management.md](docs/notes/track_management.md). Figures: `docs/figures/sweep_*.png`.

![OSPA over the sweep grid](docs/figures/sweep_ospa_heatmap.png)

**3. EKF vs. UKF: no difference once initialization is right.** On 1000 paired runs per scenario the two filters are statistically equivalent at the default sensor noise. A UKF advantage in ID switches at high angle noise was confirmed on fresh seeds with the old zero-velocity initialization (−0.073 ± 0.031 per run), but **not** with two-point initialization (−0.008 ± 0.017). Details: [docs/notes/ukf.md](docs/notes/ukf.md).

**4. Maneuvering targets: an IMM pays off, and a smarter turn model does not add much.** Targets that turn at 0.05–0.15 rad/s and accelerate at up to 4 m/s² break a constant-velocity filter: OSPA rises from 28 to 42 m and ID switches from 0.06 to 6.9 per run. All filters were tuned on separate seeds (seed 1000), including the CV filter's own q, so the baseline is fair. On fresh seeds (1000 paired runs each):

| maneuvering targets | OSPA [m] | RMSE\* [m] | ID switches |
|---|---|---|---|
| CV, q = truth | 41.5 | 42.4 | 6.84 |
| CV, tuned q (100) | 34.2 | 37.7 | 0.16 |
| IMM A: CV + turns at ±0.1 rad/s | **31.6** | **33.7** | 0.25 |

- IMM A − tuned CV: OSPA −2.63 ± 0.11 m (seed 6).
- The price on straight flight: IMM A − CV is +1.32 ± 0.07 m OSPA (+4.7% of CV's mean) and +2.25 m RMSE (+8.2%). That is mostly a tuning artifact. Re-tuned on a mix of straight and maneuvering targets, the cost drops to +0.53 ± 0.05 m OSPA (+1.9%) and +0.93 ± 0.07 m RMSE (+3.3%), while the gain over tuned CV on maneuvering targets stays at −2.78 ± 0.15 m (seed 13).
- IMM B estimates the turn rate in the state (7-D, nonlinear prediction). It is **not** better than A: B − A is −0.04 ± 0.06 m OSPA on maneuvering targets and +0.12 ± 0.02 m on straight flight (seed 7). With the large process noise the tuner prefers for the turn mode, the exact rate stops mattering. B is ahead only at low process noise, where both are worse overall.

Details, equations and failure modes: [docs/notes/imm.md](docs/notes/imm.md). Commands: `uv run python examples/compare_imm.py 1000 6`, `uv run python examples/compare_imm_b.py 1000 7`, `uv run python examples/compare_imm_mixed.py 1000 13`; tuning (seeds ≥ 1000) with `examples/tune_imm.py`.

**5. More sensors help, unless the motion model is wrong.** A second radar at (8000, 0, 0), scanning in sync, cuts OSPA by 10.4 ± 0.2 m on straight flight. With the CV filter on maneuvering targets it also cuts OSPA (−13.3 m), but it *raises* ID switches (+0.65 ± 0.08) and NEES (+8). Twice the data makes the filter more confident, while its model error stays the same. Two radars alternating at half rate improve RMSE but confirm tracks about a step later, because each radar's initiator waits for two of its own scans. Details: [docs/notes/multi_sensor_fusion.md](docs/notes/multi_sensor_fusion.md). Command: `uv run python examples/compare_sensors.py 1000 9`.

**6. A wrong R hurts much more than a wrong q, and only in one direction.** Telling the tracker the measurement noise is half its true variance costs +5.7 m OSPA and +2.4 ID switches per run. Doubling it slightly *helps* (−0.2 m, fewer ID switches), because wider gates lose fewer true detections. A factor of 2 on q costs at most 0.3 m. Details: [docs/notes/consistency.md](docs/notes/consistency.md). Command: `uv run python examples/robustness.py 1000 8`.

**7. Cameras: precise angles, no range.** A bearing-only camera (1 mrad) cannot start a track alone, but it sharpens radar tracks: radar + one camera cuts OSPA by 11.6 ± 0.2 m. Two cameras triangulating on their own reach 7.9 m RMSE, 3.5× better than the radar. Adding the radar to them mostly buys faster confirmation (−1.1 steps). Ghost intersections between wrong bearing pairs are mostly rejected by a ray-miss gate; false tracks grow about linearly with the number of targets (up to 8 tested). Details: [docs/notes/camera_sensor.md](docs/notes/camera_sensor.md). Command: `uv run python examples/compare_camera.py 1000 10`.

**8. JPDA does not help here.** Exact JPDA (enumeration per gate cluster) makes no difference at 3–60 clutter points per scan. The radar is so precise that a gate almost never contains a false alarm: 0.08% of clusters held more than one measurement. In a deliberately crowded, noisy scenario (8 targets, 4× the angle noise) it is *worse* than GNN, with +0.52 ± 0.10 ID switches per run, consistent with track coalescence. A likelihood-ratio GNN cost, which prices "missed + clutter" against each pairing, slightly reduces ID switches there (−0.07 ± 0.03). Details: [docs/notes/jpda.md](docs/notes/jpda.md). Command: `uv run python examples/compare_jpda.py 200 11 1000 12` (200 runs per clutter level on seed 11, 1000 crowded runs on seed 12).

**9. Hundreds of targets.** An opt-in fast path (`Config.fast`) uses a KD-tree pre-gate, vectorized gating, per-component assignment and vectorized matching. It runs 13.9× faster than the reference loops at 300 targets (137 vs. 1907 ms per scan; one run, seed 0) and makes the same associations at every scan, checked on 200 seeded runs. The loops stay the default so earlier results remain bitwise reproducible. Details: [docs/notes/scaling.md](docs/notes/scaling.md). Command: `uv run python examples/bench_scaling.py`.

**10. C++ helps the kernel, not the tracker.** An optional nanobind extension (`cpp/`, `uv sync --group cpp`) gates all tracks against all measurements in one call. It matches the Python reference to 1e-12 and runs 6–7.7× faster than the batched NumPy version (32.6 vs. 195 ms for 1000 × 1030 pairs). End to end at 300 targets it gains only 3–12% over NumPy across three runs (last run 70.4 vs. 79.6 ms per scan): batching gives the gain, and the remaining time is per-track Python work. Without a compiler the package falls back to NumPy automatically. Details: [docs/notes/cpp_acceleration.md](docs/notes/cpp_acceleration.md). Command: `uv run python examples/bench_kernels.py`.

**11. Point the beams where the information is.** With steerable sensors (one beam each) and more targets than beams, assigning beams to tracks by expected information gain, Pd·(ln det S − ln det R), beats every simple rule. Against round robin it gives −2.34 ± 0.23 m OSPA and 20% less position uncertainty; against random, −3.28 ± 0.26 m; "nearest first" is worst (+10.1 m). The solver hardly matters: an ε-auction matches the Hungarian optimum, and greedy is within noise on OSPA. Round robin does keep slightly fewer ID switches (−0.10 ± 0.06), because the one-step gain is myopic. Scenario: a surveillance radar every 5 steps plus two precise one-beam radars, 6 targets; 200 paired runs, seed 14. Details: [docs/notes/sensor_management.md](docs/notes/sensor_management.md). Command: `uv run python examples/compare_policies.py 200 14`.

![Beam-pointing policies](docs/figures/policies.png)

**12. Drones that move to see better, without colliding.** The two beam radars of finding 11, mounted on drones (point-mass dynamics, |v| ≤ 30 m/s, |a| ≤ 5 m/s²), pick their next position by expected information gain on their assigned tracks. Against hovering drones this lowers position uncertainty by 9% (trace(P) −10.1 ± 1.5 m²) and OSPA by 0.30 ± 0.15 m (100 paired runs, seed 15). The gain is modest because the targets outrun the drones. A barrier-shaped repulsion keeps drones apart. The first gain was too weak for drones flying head-on (a unit test caught it); after re-sizing it from the braking distance, the closest approach over 100 stress runs is 232.9 m (minimum 50 m). Details: [docs/notes/drones.md](docs/notes/drones.md). Command: `uv run python examples/compare_drones.py 100 15 16`.

![Closed sense → decide → act loop (seed 0)](docs/media/closed_loop.gif)

*Two drones (triangles) aim their beams (dashed) at the tracks with the most expected information gain and fly to where that gain is larger; a static surveillance radar starts tracks. `uv run python examples/animate_closed_loop.py 0`; see [docs/notes/closed_loop.md](docs/notes/closed_loop.md).*

**13. Decentralized tracking: sharing tracks is not enough, sharing evidence closes the gap.** With one tracker per platform exchanging tracks with its neighbours, covariance intersection keeps the fused tracks consistent (NEES 6.05; ideal 6). Naive fusion, which assumes the nodes' errors are independent, double counts and becomes wildly overconfident (NEES 553). Against a central tracker with every measurement, decentralization costs +6.2 ± 0.3 m OSPA for two static radars. Dropout hurts gracefully (+0.7 m at 50% lost links). With drones it costs +15.1 ± 0.4 m (200 paired runs, seeds 17 and 18). Splitting OSPA into its parts (seed 30) shows two causes of about equal size. False tracks add +7.0 ± 0.4 m: nodes exchange what they see, not what they failed to see, so a clutter track that a drone's beam has already refuted survives on the radar node. Missed targets add +6.5 ± 0.4 m: nodes share only confirmed tracks, so the drones' beams cannot help confirm a new target, and confirmation takes +4.4 ± 0.2 s longer. Two opt-in messages address one cause each (seed 34, 200 paired runs): the outcome of every look at a track, hit or miss (−9.0 ± 0.4 m), and unconfirmed tracks that the beams can help confirm (−5.6 ± 0.4 m). **With both, the drones match the central tracker** (−0.3 ± 0.3 m, not significant), and the tracks stay consistent (NEES 6.12). Unconfirmed tracks alone waste beams: the beam time spent on clutter tracks rises from 24% to 38%; with look outcomes it falls back to 21%. This was measured in one scenario with perfect links. Counting the share window in each node's own scan periods instead of steps makes things worse (+7.5 ± 0.4 m, seed 31). Details: [docs/notes/decentralized_fusion.md](docs/notes/decentralized_fusion.md), [docs/notes/shared_evidence.md](docs/notes/shared_evidence.md). Commands: `uv run python examples/compare_decentralized.py 200 17 18`, `uv run python examples/ospa_breakdown.py 200 30 9`, `uv run python examples/compare_window_unit.py 200 31 9`, `uv run python examples/compare_shared_evidence.py 200 34 14`.

**14. At swarm scale, connectivity matters more than link quality.** In a sweep over 2–8 drones × 3–12 targets × four link qualities (36 cells, 100 runs each, seed 19), decentralized tracking costs +10.5 to +16.5 m OSPA against one central tracker, even with perfect links. Degraded links add little (+0.5 to +1 m for 20% dropout) as long as the communication graph stays connected. Once a drone is cut off, it has no tracks to aim its beam at, and OSPA jumps by +15.7 to +20.7 m. Instrumented runs confirm that drones cut off for the whole run hold no tracks (seed 32). With infinite range and dropout alone, 50% lost links cost only +0.6 to +1.5 m, and even 80% stays below +5.5 m (seed 33). More drones help most when targets outnumber beams (centrally −8.2 m from 2 to 8 drones with 12 targets). Details: [docs/notes/swarm_scaling.md](docs/notes/swarm_scaling.md). Commands: `uv run python examples/sweep_swarm.py 100 19`, `uv run python examples/scoring_views.py 100 32 9`, `uv run python examples/sweep_dropout.py 100 33 9`.

![Swarm sweep](docs/figures/swarm_sweep.png)

**15. A graph neural network learns beam assignment: no general advantage, but one robust niche.** A permutation-equivariant network (`uv sync --group ml`) is trained to imitate the Hungarian assignment. Because a single training can mislead, the original network was retrained with five training seeds and all five were tested on the same fresh seed (40 runs per setting, seed 35):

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
- **With full information there is no reason to use it.** Hungarian is exact and takes 6–21 µs against about 1 ms (timings from the original run). In the closed loop the saved network is within noise of it at a training size (+0.15 ± 0.20 m OSPA) and worse at 8 × 24 (+0.61 ± 0.21 m).
- **With one drone it is unreliable.** Every training loses to greedy, and how badly depends largely on the training seed. One input feature is constant with a single drone. A second model with that feature replaced also varies widely between trainings (0.7% to 27% at 1 × 6, seed 62).
- **The niche: drones that see only a few neighbours.** At 16 drones and 5 km range all five trainings beat the exact neighbourhood solution, by 2.7 to 4.3 points; the saved model did so on three separate test seeds (22, 50, 35). With larger neighbourhoods every training loses, and at the other two settings (8 drones at 5 km, 12 at 7 km) none wins.

A lookahead planner meant as a stronger teacher was no better than one-step Hungarian, so there was nothing to distil. Details: [docs/notes/gnn_assignment.md](docs/notes/gnn_assignment.md). Commands: `uv run python examples/gnn_seed_spread.py 40 35 10`, `uv run python examples/train_assignment_gnn.py 10 5 20`, `uv run python examples/compare_learned_policy.py 100 21`, `uv run python examples/local_assignment_study.py 4 20 22`, `uv run python examples/retest_local_assignment.py 40 50 4`, `uv run python examples/train_assignment_gnn_v2.py 10 20 51 4`, `uv run python examples/gnn_training_runs.py 4 20 62 4`.

**16. From detector boxes to tracks.** A perception module (`src/swarmtrack/perception/`) turns two cameras' detector boxes into bearings for the same tracker. A pinhole model maps pixels to bearings; calibration estimates the detector's noise and detection probability from hand-labelled frames, with confidence intervals. On synthetic detections it recovers the bearing noise (1.240 ± 0.020 mrad, true 1.25) and P_d (0.909 ± 0.008, true 0.9), and tracking with the estimates matches tracking with the true values (OSPA difference −0.17 ± 0.38 m; 50 runs, seed 23). Its false-positive rate there, 1.037 ± 0.032 per frame (true 1.0), looked slightly high; on ten fresh seeds it is 0.992 ± 0.010, and the estimate equals the number of false boxes actually drawn to within 0.0001 per frame on average, so the excess was chance, not a bias of the label matching (500 runs, seeds 52–61). No detector or video is bundled, for license reasons. Details: [docs/notes/perception.md](docs/notes/perception.md). Commands: `uv run python examples/perception_demo.py 50 23`, `uv run python examples/perception_fp_seeds.py 50 2 52 53 54 55 56 57 58 59 60 61`.

**Current baseline** (`Config()`: EKF, two-point init, 3 targets, P_d = 0.9, 3 clutter points per scan; 200 runs, seed 0): OSPA 28.05 ± 0.59 m, RMSE 27.94 ± 0.41 m\*, ID switches 0.070 ± 0.045, continuity 0.944 ± 0.002, false tracks 0.113 ± 0.003 per step, track NEES 6.13 ± 0.13 (6 = consistent). Command: `uv run python examples/baseline.py 200 0`; data: `docs/results/baseline_*`.

\* RMSE counts only truth–track pairs matched within 100 m, so a tracker that loses targets can show a lower RMSE. Always read it together with OSPA and continuity.

## Design choices

- **Reproducibility.** Each Monte Carlo run gets its own `SeedSequence` child, split into named streams (truth, each sensor, clutter). Adding a sensor never changes the targets or the other sensors' measurements, so comparisons use common random numbers and paired differences.
- **Statistics.** Results are reported as mean ± 1.96·s/√n. Many-cell studies are exploratory and use Bonferroni-corrected intervals for any "A beats B" claim.
- **Regression guard.** A test pins the baseline to 1e-6. When a default changes on purpose (as above), the old configuration keeps its own test.

## Limitations (current)

- Sensor and drone positions are known perfectly, and communication is instantaneous (no latency, only dropout).
- By default, decentralized nodes exchange confirmed tracks only. Sharing look outcomes and unconfirmed tracks is opt-in, was tested in one scenario with perfect links, and is not used in the swarm-scale sweep (finding 14).
- Drones are point masses (no attitude dynamics, drag or wind), and their planning looks one replan ahead.
- Triangulation needs the two cameras to take frames at the same time.
- Clutter is uniform in range/azimuth/elevation, so it is denser near the radar.
- Maneuvers are coordinated turns and along-track accelerations in the horizontal plane; there is no climb or dive.
- The IMM still costs ~2% OSPA on straight flight, even when tuned on a mixed scenario.
- JPDA works with EKF/UKF tracks only, not with the IMM.
- Association is single-scan (GNN or JPDA); there is no multi-hypothesis tracking.
- The fast path and the batched kernel are opt-in: the default loops are slow beyond ~100 targets.
- Benchmarks are single runs on one machine; treat small timing differences as noise.
- The learned assignment is trained by imitation on states the Hungarian policy visits, with one architecture and no hyperparameter search; the saved models in `models/` predate seeded weight initialization, so retraining does not reproduce them, and its behaviour on unseen sizes (e.g. a single drone) varies between training runs. The partial-information study is static (recorded decisions), not in the decentralized loop.
- Perception is validated on synthetic detections only: no detector, weights or video are bundled, for license reasons (see docs/notes/perception.md).

A storyboard for a short demo video, built from the assets above, is in [docs/storyboard.md](docs/storyboard.md).

## Future work

Ideas that are not planned for this version:

- **Evidence sharing in harder conditions:** message dropout, larger swarms, unequal sensors, and its bandwidth cost. Then decide whether it should be the default.
- **Existence probability** per track (e.g. integrated PDA) instead of hit and miss counters, so that evidence from different sensors adds up properly.
- **Coordinated beams between nodes:** each drone picks its beam alone, so two drones may look at the same target.
- **Realistic links and platforms:** latency with out-of-sequence updates, errors in the drones' own positions, attitude dynamics.
- **Learned assignment:** training data with a single drone, closed-loop tests of the partial-information network, and a stronger teacher than one-step Hungarian.
- **Real video** through the perception module, with a permissively licensed detector and hand-labelled frames.
- **Multi-hypothesis tracking** for dense clutter and crossing targets.

## License

MIT, see [LICENSE](LICENSE).
