# swarm-tracking-sim

A Python simulator of drone swarms that track moving targets. Radar drones decide where to point their beams and fly to where they see better; camera drones follow targets through a random city. It is built around a multi-target tracker written from scratch, and every design choice is measured with paired Monte Carlo runs and confidence intervals, negative results included.

![Five camera drones follow five targets between buildings](docs/media/urban_pursuit.gif)

*Urban pursuit: five drones keep five targets in view in a random city. Watch target 4 (pink): from 25 s only a teammate sees it (thin line), at 29 s it disappears behind a building and the drones search where it could be (the cloud), and at 34 s its own drone finds it again. This map was chosen for clarity: targets are in view 91% of the time in this single run (the demo command prints it), and **94% on average over 200 unseen maps**. Not every run goes this well: [here two drones swap targets](docs/notes/urban_pursuit.md#a-failure-two-drones-exchange-targets).*

## Try it yourself

**1. What you need:** [git](https://git-scm.com/downloads) and [uv](https://docs.astral.sh/uv/getting-started/installation/), which installs Python and the packages for you. The demo needs no compiler, no GPU and no PyTorch.

**2. Copy and paste:**

```bash
git clone https://github.com/erdragone430/swarm-tracking-sim.git
cd swarm-tracking-sim
uv sync
uv run swarmtrack demo                    # radar drones track aircraft
uv run swarmtrack demo --scenario urban   # the animation above
```

**3. What you should see:** two progress bars, then an animation opens in your image viewer. The first command shows four radar drones in a ring around a ground radar ([a similar run, explained](docs/notes/closed_loop.md)); the second draws the animation above. It is saved as `demo.gif` in the current folder. The terminal prints its path and a short summary. For the radar drones: how many targets were tracked, how often a track was lost and replaced, how many tracks were false, and the overall error. On our test computer (16 threads, fast connection) the installation took under 10 seconds and the radar demo about 50 seconds; with more drones or steps it takes longer.

**4. Options:**

| option | default | meaning |
|---|---|---|
| `--scenario NAME` | `swarm` | `swarm`: radar drones track aircraft; `urban`: camera drones follow ground targets between buildings (defaults: 5 drones, 5 targets, 900 steps of 0.1 s) |
| `--drones N` | 4 | number of drones, 1 to 20, placed evenly on a ring 4 km from the ground radar |
| `--targets N` | 6 | number of targets, 1 to 20; they appear and leave at different times |
| `--steps N` | 100 | simulated seconds, 37 to 1000 |
| `--seed N` | 1 | random seed; the same seed gives the same run |
| `--mode MODE` | `decentralized` | `decentralized`: one tracker per drone and one for the radar, talking over radio; `centralized`: one tracker that receives everything |
| `--comm-range KM` | unlimited | radio range in km (decentralized only) |
| `--dropout P` | 0 | probability of losing a message, 0 to 1 (decentralized only) |
| `--share-evidence on/off` | `on` | drones also share what each look found and tracks not confirmed yet (decentralized only) |
| `--map NAME` | `city` | urban only: `open` field, `suburb` or `city` |
| `--map-seed N` | 1 | urban only: draws the buildings; `--seed` changes only the targets and the noise |
| `--density F` | from the map | urban only: fraction of the ground covered by buildings, 0 = open field |
| `--map-size M` | 300 | urban only: side of the square map in metres |
| `--building-size MIN MAX` | from the map | urban only: range of the building sides in metres |
| `--building-height MIN MAX` | from the map | urban only: range of the building heights in metres |
| `--target-speed MIN MAX` | 5 8 | urban only: range of the targets' cruising speeds in m/s |
| `--drone-speed V` | 15 | urban only: top speed of the drones in m/s; below 1.5 times the fastest target you get a warning |
| `--out FILE` | `demo.gif` | where to save the animation |
| `--no-open` | off | do not open the animation when it is ready |

**5. Two experiments:**

Few drones against many:

```bash
uv run swarmtrack demo --drones 1 --out few.gif
uv run swarmtrack demo --drones 8 --out many.gif
```

Look at the last line of the two summaries: with eight drones the tracking error and the number of false tracks are clearly lower.

Evidence sharing on (the default) against off:

```bash
uv run swarmtrack demo --share-evidence on --out on.gif
uv run swarmtrack demo --share-evidence off --out off.gif
```

Look for red rings: without sharing, tracks with no target behind them survive longer, because a drone that looked and found nothing does not tell the others.

A single run is an illustration, not a measurement. The results below average hundreds of runs.

## Main results

Result 5 is about the city scenario above, the others about radar drones. For those, the error is OSPA in metres: it combines position error, missed targets and false tracks, and lower is better. All differences are paired, with 95% confidence intervals.

**1. Drones that share their evidence track as well as one central computer, as long as the links are reliable.**

When each platform runs its own tracker and shares only its confirmed tracks, the swarm is about 15 m worse than one central tracker that receives every measurement. Two extra messages fix the two causes: the outcome of every look, including misses, and tracks that are not confirmed yet.

| links between platforms | gap to central, confirmed tracks only | gap to central, with both messages |
|---|---|---|
| perfect | +15.3 ± 0.5 m | **−0.1 ± 0.3 m** (no significant difference) |
| 10 km range (drones cannot hear each other, only the ground radar) | +15.6 ± 0.5 m | **+0.4 ± 0.2 m** (not significant after correction) |
| 20% of messages lost | +15.8 ± 0.5 m | +2.0 ± 0.3 m |
| 50% of messages lost | +16.8 ± 0.5 m | +5.8 ± 0.3 m |
| 8 km range or less (both drones cut off) | +49.1 ± 0.9 m | +49.1 ± 0.9 m |

*Tested conditions:* one scenario (a ground radar and two one-beam drones, 6 targets, equal detection probability 0.9, no delay), 200 paired runs, seed 36; the central tracker loses no measurements. Larger swarms were not tested. Both messages are off by default. ([details](docs/notes/shared_evidence.md))

**2. Staying connected matters more than clean links.** Drones that are out of radio range hold no tracks, and the error jumps by 16 to 21 m. Losing messages at random costs far less: with unlimited range, 50% loss adds only 0.6 to 1.5 m. This is without the two extra messages of result 1. ([details](docs/notes/swarm_scaling.md))

![Tracking error against number of drones for four link qualities](docs/figures/swarm_simple.png)

**3. Targets that turn need more than one motion model.** A filter that assumes straight flight loses its track in the turns. An IMM, which runs a straight and two turning models in parallel, cuts the error from 41.5 to 31.6 m. Against the same straight-flight filter carefully tuned (34.2 m), which is the fair comparison, the gain is 2.6 ± 0.1 m (1000 runs, seed 6). ([details](docs/notes/imm.md))

![Straight-flight filter and IMM on the same turning targets](docs/media/cv_vs_imm.gif)

*Same targets, same measurements, seed 0. Left: the straight-flight filter with the true process noise. Each red cross is a track lost and replaced.*

**4. Point the beams where the information is.** With 6 targets and 2 beams, choosing by expected information gain beats taking turns by 2.3 ± 0.2 m and random choice by 3.3 ± 0.3 m. Always taking the nearest target is worst. How the assignment is solved hardly matters. (200 runs, seed 14; [details](docs/notes/sensor_management.md))

**5. In a city, planning around buildings and sharing detections keep targets in view 94% of the time, against 84% with a plain one-to-one assignment.** Five drones follow five targets on random maps, with buildings on 24% of the ground and all-round (360°) cameras:

| | target in view | worst-covered target in view | drone follows its own target | swaps per run |
|---|---|---|---|---|
| nearest target, no coordination | 45.7 ± 1.5% | 6.3 ± 0.9% | 54.5 ± 2.7% | 1.96 ± 0.18 |
| **one-to-one (the fair baseline)** | 83.7 ± 1.4% | 51.5 ± 4.9% | 70.7 ± 2.8% | 1.09 ± 0.18 |
| one-to-one + line-of-sight planning | 90.3 ± 1.3% | 63.0 ± 5.3% | 80.9 ± 2.5% | 0.65 ± 0.14 |
| full method: + sharing | **93.6 ± 1.0%** | **79.4 ± 3.8%** | **88.4 ± 2.0%** | **0.47 ± 0.13** |
| *full method against one-to-one* | *+9.8 ± 2.0 points* | *+27.9 ± 7.6 points* | *+17.7 ± 4.5 points* | *−0.62 ± 0.36* |

A swap means that the drones confuse two targets. The last row holds paired differences, corrected for multiple comparisons; all four are significant. "Nearest target" only shows what happens without any coordination: several drones chase the same target.

**Sharing helps with omnidirectional cameras, but not with 90° cameras in the city:** there it raises the swaps from 0.52 to 1.02 per run without a significant gain in view (+1.4 ± 2.3 points). The full method still beats one-to-one with 90° cameras (87.7% against 79.7% in view), thanks to the planning.

**What goes wrong:** in 45 of the 200 city runs of the full method (0.47 swaps per run) the drones confuse targets at least once; in the run we traced, one target had two tracks, and a drone that had lost its own target took the spare one ([explained step by step](docs/notes/urban_pursuit.md#a-failure-two-drones-exchange-targets)).

**What the drones are given:** the building map, the number of targets, a noisy starting position of each target, and ideal communication (no delay, no lost messages). Real drones would have to work these out, so expect lower numbers outside the simulator.

No drone came closer than 5 m to another or 1.5 m to a wall, in any run of any method. (200 paired runs on unseen maps, seeds 100 to 299; [details](docs/notes/urban_pursuit.md))

![Time in view against building density, for three team sizes](docs/figures/urban_density.png)

*40 paired runs per point. With enough drones, planning makes up for most of what the buildings hide. With fewer drones than targets nothing does: giving each drone one target raises the average time in view from 45.7% to 58.0%, but the worst-covered target drops from 18.1% to 11.2% (200 other paired runs in the city). Faster targets are harder too: the full method falls from 97% in view when they cruise at 0.3 times the drones' top speed to 81% at the same speed ([figure](docs/notes/urban_pursuit.md#faster-targets)).*

All 17 findings, with numbers, conditions and commands, are in **[docs/notes/findings.md](docs/notes/findings.md)**. Results come from committed files in `docs/results/` that record their command, git revision and seed; the few numbers from single demo runs or console output are marked as such.

## Reproduce the results

Run these from the repository folder after `uv sync`. The studies overwrite their files in `docs/results/` and leave two CPU cores free unless a job count is given.

| what | command |
|---|---|
| result 1: evidence sharing and link quality | `uv run python examples/evidence_robustness.py links 200 36 9` |
| result 2: drones × targets × links | `uv run python examples/sweep_swarm.py 100 19` |
| result 2: message loss alone | `uv run python examples/sweep_dropout.py 100 33 9` |
| result 3: IMM against straight-flight filters | `uv run python examples/compare_imm.py 1000 6` |
| result 4: beam-pointing policies | `uv run python examples/compare_policies.py 200 14` |
| result 5: urban pursuit, main comparison (about 3 hours) | `uv run python examples/urban_study.py main` |
| result 5: fewer drones than targets, density and speed sweeps | `uv run python examples/urban_study.py fewer`, then `density`, `speed` and `plot` |
| the animation at the top | `uv run swarmtrack demo --scenario urban` |
| the radar drones ([closed loop](docs/notes/closed_loop.md)) | `uv run python examples/animate_closed_loop.py 1` |
| the IMM animation | `uv run python examples/animate_demo.py 0` |

The commands for all 17 findings are in [docs/notes/findings.md](docs/notes/findings.md).

Tests:

```bash
uv run pytest            # default suite
uv run pytest -m slow    # long statistical tests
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

## All findings in one line each

| | finding |
|---|---|
| 1 | [ID switches](docs/notes/findings.md) came from new tracks with zero velocity; starting from two scans removes most of them |
| 2 | Confirming and deleting tracks is a trade-off, with no single optimum |
| 3 | EKF and UKF are equivalent here once tracks start correctly |
| 4 | An IMM pays off on maneuvering targets; estimating the turn rate adds nothing |
| 5 | A second radar helps, but with a wrong motion model it also makes the filter overconfident |
| 6 | Underestimating sensor noise hurts much more than overestimating it |
| 7 | Cameras sharpen radar tracks, and two of them can start tracks alone |
| 8 | JPDA does not help here, and hurts in a crowded scene |
| 9 | A fast path tracks 300 targets 13.9 times faster with identical associations |
| 10 | A C++ gating kernel is 6 to 7.7 times faster, but the whole tracker gains only 3 to 12% |
| 11 | Pointing beams by information gain beats every simple rule |
| 12 | Drones that move to see better gain a little; they never collide in 100 stress runs |
| 13 | Sharing look outcomes and unconfirmed tracks closes the gap to a central tracker with reliable links; with lost messages part of the gap returns |
| 14 | At swarm scale, staying connected matters more than link quality |
| 15 | A graph neural network for beam assignment has no general advantage, but one robust niche: drones that see few neighbours |
| 16 | Camera detections can feed the same tracker, with noise estimated from labelled frames (synthetic data only) |
| 17 | In a city, line-of-sight planning and sharing raise the time in view from 84% (one-to-one assignment) to 94%; with 90° cameras sharing does not pay off there |

## Design choices

- **Reproducibility.** Each Monte Carlo run gets its own `SeedSequence` child, split into named streams (truth, each sensor, clutter). Adding a sensor never changes the targets or the other sensors' measurements, so comparisons use common random numbers and paired differences.
- **Statistics.** Results are reported as mean ± 1.96·s/√n. Many-cell studies are exploratory and use Bonferroni-corrected intervals for any "A beats B" claim.
- **Regression guard.** A test pins the baseline to 1e-6. When a default changes on purpose (as above), the old configuration keeps its own test.

## Limitations (current)

- Sensor and drone positions are known perfectly, and communication is instantaneous (no latency, only dropout).
- By default, decentralized nodes exchange confirmed tracks only. Sharing look outcomes and unconfirmed tracks is opt-in, was tested in one scenario (three platforms), matches the central tracker only with reliable links, and is not used in the swarm-scale sweep (finding 14).
- Targets are free points in space: nothing stops one from descending below the ground (the demo seed was chosen so that none does, but it happens in other runs, including those behind the results).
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
- Urban pursuit is idealized: the drones know the building map, their own position, the number of targets and a noisy starting position of each one, communication is ideal, and the 90° camera turns instantly.
- Perception is validated on synthetic detections only: no detector, weights or video are bundled, for license reasons (see docs/notes/perception.md).

A storyboard for a short demo video, built from the assets above, is in [docs/storyboard.md](docs/storyboard.md).

## Future work

Ideas that are not planned for this version:

- **Fewer swaps with 90° cameras:** in the city, sharing raises them from 0.52 to 1.02 per run. The urban tracker assigns detections by the plain squared Mahalanobis distance d², which favours uncertain tracks, and in the swap we traced (with 360° cameras) such a track took detections from a better one. The first candidate fix is the likelihood cost (NLL, d² + ln|2πS|), which cured the same problem in finding 1; it is untested here. Other ideas, also untested: merge duplicate tracks of one target, or recognize targets by their looks.
- **Evidence sharing that survives lost messages:** send look outcomes again until they arrive. Then test larger swarms, unequal sensors and the bandwidth cost, and decide whether it should be the default.
- **Drones that regain contact:** a drone without tracks holds its position, so one that starts out of range stays cut off. It could fly back towards its last neighbour.
- **Existence probability** per track (e.g. integrated PDA) instead of hit and miss counters, so that evidence from different sensors adds up properly.
- **Coordinated beams between nodes:** each drone picks its beam alone, so two drones may look at the same target.
- **Realistic links and platforms:** latency with out-of-sequence updates, errors in the drones' own positions, attitude dynamics.
- **Learned assignment:** training data with a single drone, closed-loop tests of the partial-information network, and a stronger teacher than one-step Hungarian.
- **Real video** through the perception module, with a permissively licensed detector and hand-labelled frames.
- **Multi-hypothesis tracking** for dense clutter and crossing targets.

## License

MIT, see [LICENSE](LICENSE).
