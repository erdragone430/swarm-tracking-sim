# Urban pursuit

**Code:** `src/swarmtrack/urban/` (`citymap.py`: random maps, line of sight, routes; `pursuit.py`: targets, cameras, tracking, decisions, flight; `view.py`: the GIF). Study: `examples/urban_study.py`. Demo: `uv run swarmtrack demo --scenario urban`.

## Expectations, written before the reporting runs

Everything was tuned on maps and runs with seeds of 1000 and above. Those runs already hint at the answers, so these are informed guesses, not blind ones. The reporting runs use maps with seeds 100 to 639, which nobody has looked at.

1. **One-to-one against nearest target:** by far the largest step. Time in view roughly doubles, because without coordination several drones chase the same target. Swaps are fewer.
2. **Line-of-sight planning:** +5 to +10 points of time in view in the city, less in the suburb.
3. **Sharing detections:** small. At most +2 points of time in view in the city, probably not significant after correction. If it helps, it helps by keeping identities: fewer swaps, and more time on the assigned target.
4. **90 degree cameras:** a few points less time in view than all-round cameras. Sharing should matter less, because drones that look at their own target rarely see another one.
5. **IMM:** no significant difference from the constant-velocity filter.
6. **3 drones, 5 targets:** one target per drone gives more average time in view (about 60% against 50%), but its worst-covered target is seen much less.
7. **Density:** every method loses time in view as buildings are added. Line-of-sight planning gains nothing in the open field and most in the dense city.
8. **Speed:** the full method holds up to about 0.6 times the drones' top speed, then falls. "Breaks down" is fixed here as the lowest ratio at which its mean time in view is more than 10 points below its value at ratio 0.3.
9. **Safety:** no collisions and no violations of the safety distances, for any method.

**Cut before the sweeps started, and before any result was seen:** the full plan would have taken about 7 hours on 13 threads, and the limit was about 5. The density sweep has 3 points instead of 5 (0, 12 and 24% of the ground) and the speed sweep 4 instead of 8 (0.3, 0.6, 0.8 and 1.0). The runs per point and the main comparison are unchanged.

## The scenario

Small camera drones follow people-sized or car-sized targets between buildings. Each drone should keep one target in view, find it again after it disappears behind a building, and never touch a wall or another drone.

![Five drones follow five targets in a random city](../media/urban_pursuit.gif)

*Map 1, seed 1, chosen for clarity out of 100 maps because it shows three things without a swap. From 25.5 to 28.9 s target 4 is seen only by a teammate (thin line from the green drone), then by nobody until 33.9 s (the cloud shows where the drones think it is), and then by its own drone again. This run has every target in view 91% of the time; the average over 200 unseen maps is 94%.*

- **World:** a random 300 × 300 m map per run, buildings on 24% of the ground in the "city" and 15% in the "suburb". Five targets drive at 5 to 8 m/s along the streets for 90 s.
- **Drones:** up to 15 m/s, always at 15 m altitude. They fly over buildings lower than 12 m and around the others.
- **Cameras:** 40 m range, blocked by buildings, 0.5° bearing noise, 90% detection probability, 0.1 false detections per frame. Either all-round (360°) or 90° wide; the narrow one points at the target the drone is flying for.

The four methods add one idea at a time:

| method | what is new |
|---|---|
| (a) nearest | every drone flies to the target closest to it |
| (b) one-to-one | the assignment gives every drone a different target |
| (c) + line of sight | a drone picks positions from which buildings will not hide its target in the next seconds |
| (d) + sharing | all detections feed one common tracker, so a teammate can keep a target alive |

## What is measured

All numbers cover the whole 90 s, including the flight from the base.

- **In view:** the share of time a target is in range and in line of sight of any drone, averaged over targets. **Worst target:** the same for the least covered target of the run.
- **Follows its target:** the share of time a drone sees the target it was assigned, with that target's estimate within 5 m of it. A drone that follows the wrong target scores high on "in view" but low here.
- **Swaps:** how often an estimate settles for at least 1 s on another target than before.
- **Time to see again:** after a target is lost. It counts only the losses that ended with the target in view again, so a method that never finds some targets can look good on it. Read it with "in view".

## Main comparison

200 paired runs on 200 unseen maps, 5 drones, 5 targets. Mean ± 95% CI.

| city (24% buildings) | in view | worst target | follows its target | swaps per run | time to see again |
|---|---|---|---|---|---|
| (a) nearest | 45.7 ± 1.5% | 6.3 ± 0.9% | 54.5 ± 2.7% | 1.96 ± 0.18 | 11.4 ± 2.4 s |
| (b) one-to-one | 83.7 ± 1.4% | 51.5 ± 4.9% | 70.7 ± 2.8% | 1.09 ± 0.18 | 2.8 ± 0.4 s |
| (c) + line of sight | 90.3 ± 1.3% | 63.0 ± 5.3% | 80.9 ± 2.5% | 0.65 ± 0.14 | 4.2 ± 1.6 s |
| (d) + sharing | 93.6 ± 1.0% | 79.4 ± 3.8% | 88.4 ± 2.0% | 0.47 ± 0.13 | 2.7 ± 0.6 s |
| **90° cameras** | | | | | |
| (a) nearest | 38.6 ± 1.4% | 1.4 ± 0.3% | 54.1 ± 2.7% | 1.82 ± 0.19 | 6.7 ± 1.8 s |
| (b) one-to-one | 79.7 ± 1.7% | 40.4 ± 5.4% | 71.3 ± 2.7% | 0.82 ± 0.16 | 2.5 ± 0.3 s |
| (c) + line of sight | 86.3 ± 1.7% | 48.9 ± 6.1% | 78.9 ± 2.7% | 0.52 ± 0.12 | 2.9 ± 1.0 s |
| (d) + sharing | 87.7 ± 1.7% | 61.1 ± 5.4% | 80.1 ± 2.8% | 1.02 ± 0.20 | 2.7 ± 0.5 s |

| suburb (15%), the easy case | in view | worst target | follows its target | swaps per run | time to see again |
|---|---|---|---|---|---|
| (a) nearest | 45.9 ± 1.7% | 6.3 ± 1.0% | 69.2 ± 2.8% | 1.32 ± 0.14 | 14.1 ± 3.2 s |
| (b) one-to-one | 88.8 ± 1.2% | 66.1 ± 4.6% | 81.5 ± 2.4% | 0.57 ± 0.14 | 2.4 ± 0.3 s |
| (c) + line of sight | 93.4 ± 1.0% | 75.3 ± 4.6% | 89.1 ± 2.0% | 0.24 ± 0.09 | 2.0 ± 1.0 s |
| (d) + sharing | 95.6 ± 0.7% | 87.0 ± 2.9% | 93.5 ± 1.3% | 0.14 ± 0.08 | 1.2 ± 0.3 s |
| **90° cameras** | | | | | |
| (a) nearest | 39.3 ± 1.5% | 1.2 ± 0.3% | 66.4 ± 2.8% | 1.57 ± 0.16 | 10.0 ± 2.7 s |
| (b) one-to-one | 83.8 ± 1.5% | 49.3 ± 5.2% | 77.7 ± 2.4% | 0.53 ± 0.13 | 2.4 ± 0.3 s |
| (c) + line of sight | 90.0 ± 1.3% | 61.3 ± 5.8% | 85.5 ± 2.2% | 0.32 ± 0.10 | 1.8 ± 0.9 s |
| (d) + sharing | 92.5 ± 1.3% | 76.0 ± 4.6% | 89.0 ± 2.0% | 0.46 ± 0.14 | 1.4 ± 0.3 s |

What each step adds, with intervals corrected for the 64 comparisons of this study (**bold** = significant):

| step | map, camera | in view [points] | follows its target [points] | swaps per run |
|---|---|---|---|---|
| a → b, coordination | city, 360° | **+38.1 ± 3.3** | **+16.2 ± 5.6** | **−0.87 ± 0.42** |
| a → b, coordination | city, 90° | **+41.1 ± 3.9** | **+17.2 ± 5.8** | **−1.00 ± 0.40** |
| a → b, coordination | suburb, 360° | **+43.0 ± 3.2** | **+12.3 ± 5.5** | **−0.76 ± 0.35** |
| a → b, coordination | suburb, 90° | **+44.5 ± 3.5** | **+11.3 ± 5.8** | **−1.04 ± 0.35** |
| b → c, line of sight | city, 360° | **+6.5 ± 1.6** | **+10.2 ± 3.2** | **−0.44 ± 0.29** |
| b → c, line of sight | city, 90° | **+6.6 ± 1.9** | **+7.7 ± 2.6** | **−0.30 ± 0.22** |
| b → c, line of sight | suburb, 360° | **+4.5 ± 1.4** | **+7.7 ± 2.8** | **−0.33 ± 0.20** |
| b → c, line of sight | suburb, 90° | **+6.1 ± 2.0** | **+7.8 ± 3.4** | −0.21 ± 0.23 |
| c → d, sharing | city, 360° | **+3.3 ± 1.7** | **+7.5 ± 3.8** | −0.18 ± 0.28 |
| c → d, sharing | city, 90° | +1.4 ± 2.3 | +1.2 ± 4.2 | **+0.50 ± 0.32** |
| c → d, sharing | suburb, 360° | **+2.2 ± 1.5** | **+4.4 ± 3.5** | −0.10 ± 0.19 |
| c → d, sharing | suburb, 90° | **+2.5 ± 1.9** | **+3.5 ± 3.4** | +0.14 ± 0.25 |
| 360° → 90°, full method | city | **−5.9 ± 2.3** | **−8.3 ± 3.8** | **+0.56 ± 0.31** |
| 360° → 90°, full method | suburb | **−3.1 ± 1.7** | **−4.5 ± 2.9** | **+0.32 ± 0.23** |

- **The full method against one-to-one,** the fair baseline, in the city with 360° cameras: +9.8 ± 2.0 points in view, +27.9 ± 7.6 for the worst target, +17.7 ± 4.5 on the right target and −0.62 ± 0.36 swaps per run. With 90° cameras: +8.0 ± 2.5, +20.7 ± 9.0 and +8.8 ± 4.5 points, and no significant change in swaps (+0.20 ± 0.38). These differences were computed from the CSV file after the study, for the four metrics on both maps and with both cameras, and are corrected for 80 comparisons (the 64 planned ones and these 16).
- **Coordination is the big step.** Giving each drone its own target nearly doubles the time in view.
- **Line-of-sight planning helps everywhere:** 4 to 7 points more time in view and 8 to 10 points more time on the right target.
- **Sharing helps with all-round cameras,** by 3.3 points in the city and 2.2 in the suburb.
- **With 90° cameras in the city, sharing does not pay off.** Time in view does not change significantly, and swaps double from 0.5 to 1.0 per run. A possible reason, not tested: with sharing, a lost target's estimate may take over a track from any drone, not only from its own, so there are more wrong tracks to pick. The run below shows that mechanism.
- **Time to see again** improves clearly only with coordination. The later steps show no significant change.
- **The IMM makes no difference.** Against the constant-velocity filter, time in view changes by +0.1 ± 0.9 points in the city and +0.2 ± 0.6 in the suburb (corrected intervals), and swaps do not change significantly either. The simpler filter stays the default.

**Safety:** in all 6,080 runs of the four studies, no collision and no violation of the safety distances. The closest two drones came was 5.6 m between centres (limit 5 m), and the closest a drone's centre came to a wall was 1.86 m (limit 1.5 m). Both happened in the speed sweep. The smallest distance of every run is in the CSV files.

## Fewer drones than targets

3 drones, 5 targets, city, 200 paired runs. Either the targets are split as evenly as possible, so some drones look after two, or each drone keeps one target and the other two are given up (`keep_one`, off by default).

| | even split | one target per drone | difference (corrected for 4 comparisons) |
|---|---|---|---|
| in view, average | 45.7 ± 1.3% | 58.0 ± 1.2% | **+12.4 ± 2.0** points |
| in view, worst target | 18.1 ± 1.6% | 11.2 ± 1.2% | **−6.9 ± 1.9** points |
| follows its target | 31.8 ± 1.8% | 74.2 ± 2.7% | **+42.4 ± 3.9** points |
| swaps per run | 3.57 ± 0.27 | 3.25 ± 0.26 | −0.33 ± 0.43 |

One target per drone gives more time in view on average, but it pays with the targets nobody follows. If every target must be checked now and then, the even split is the better choice. Neither covers the worst target well.

## More buildings

![Time in view against building density](../figures/urban_density.png)

*Three densities (0, 12 and 24% of the ground), 40 paired runs per point, seeds 500 to 539, bands = 95% CI. Differences below are corrected for 27 comparisons.*

- **With 5 or 7 drones, line-of-sight planning gains nothing in the open field and most in the dense city:** +5.7 ± 3.2 points with 5 drones, +7.5 ± 4.3 with 7. The full method loses only 2 to 3 points between the open field and the dense city.
- **With 3 drones everything is worse,** and one-to-one assignment without planning is no better than "nearest" in the dense city (−2.5 ± 7.0 points). Planning helps even in the open field (+10.5 ± 5.0). Here a drone looks after two targets: the planner searches for places that see both, while the simple rule flies to the target it is less sure about.
- **Sharing** is significant at one of the nine points only (5 drones, dense city: +4.1 ± 3.5). With 40 runs per point, gains of 2 or 3 points are too small to detect.
- **"Nearest" does not suffer from buildings.** It stays at 33 to 53%, limited by drones that chase the same target.

## Faster targets

![Time in view against target speed](../figures/urban_speed.png)

*All targets cruise at the same speed, city, 5 drones, 5 targets, 40 paired runs per point, seeds 600 to 639. Differences are corrected for 12 comparisons.*

- **The full method falls from 96.6% in view at a speed ratio of 0.3 to 90.7% at 0.6, 85.9% at 0.8 and 81.5% at 1.0.** By the rule fixed before the runs (more than 10 points below the value at 0.3), pursuit breaks down at 0.8, the first tested ratio past that limit. It is just past it (10.7 points), and there is no point between 0.6 and 0.8, so the place is only roughly known.
- **It is a slope, not a cliff.** Targets slow down in turns, so drones can catch up even with targets as fast as they are.
- **Identity suffers more than sight.** At equal speed targets are still in view 81.5% of the time, but a drone sees the target it was assigned only 59% of the time, with 4.2 swaps per run against 0.1 at ratio 0.3.
- **Line-of-sight planning matters more the faster the targets are:** from +6.5 ± 2.8 points at 0.3 to +16.4 ± 4.5 at 1.0. Sharing shows no significant gain at any speed.

## Expected and found

| expectation | result |
|---|---|
| 1. one-to-one is the largest step, with fewer swaps | **yes** |
| 2. line of sight: +5 to +10 points in the city, less in the suburb | **yes:** +6.5 and +4.5 |
| 3. sharing: at most +2 points in the city, not significant | **no:** +3.3 ± 1.7, significant. Its effect on swaps, where the gain was expected, is not significant |
| 4. 90° cameras see a few points less, and sharing matters less | **yes** (−5.9 points in the city), but the extra swaps were not foreseen |
| 5. IMM: no significant difference | **yes** |
| 6. one target per drone: about 60% against 50%, worst target much worse | **yes:** 58.0% against 45.7%, worst target 11.2% against 18.1% |
| 7. all methods lose with density; planning gains nothing in the open field | **partly:** "nearest" does not lose, and with 3 drones planning helps in the open field too |
| 8. holds up to a speed ratio of about 0.6 | **yes**, as far as four points can tell |
| 9. no collisions, no safety violations | **yes** |

## A failure: two drones exchange targets

![Two targets are swapped in the city](../media/urban_swap.gif)

*Map 194, seed 194, all-round cameras, full method (d): one of the five worst city runs of the main comparison. Targets are in view 72% of the time.*

1. **The green drone never finds target 3.** It is hidden from the start. After 37 s it could be almost anywhere on the left half of the map (the green cloud).
2. **Target 4 gets two tracks.** At 26.7 s, shortly after a turn of target 4, detections that do not fit its track start a second track on it. Nothing merges the two, so for 11 seconds they compete for the same detections, and each one gets some.
3. **At 37.2 s the less certain track takes the detections from the better one.** Target 4 brakes before the corner, so the detection fits neither track well. The tracker assigns it by the plain squared Mahalanobis distance d², which forgives uncertain tracks for being far off: 5.35 for the uncertain spare track against 6.03 for the better one. The better track gets no detection from then on, drifts away and is dropped.
4. **At 37.5 s the lost estimate 3 takes the spare track,** because it has moved away from estimate 4 and target 3 could have reached this place. From now on the green drone flies for target 4 and believes it is target 3. This is the first swap.
5. **The pink drone has lost target 4.** It searches the wrong part of the map for more than half a minute.
6. **At 75 s the orange drone, which follows target 2, sees target 3 pass by.** The pink estimate takes it. That is the second swap, and the exchange is complete.

The detections carry no identity: a camera reports "something is there", not "this is target 3". So nothing can undo a swap. The full method has at least one swap in 45 of the 200 city runs (0.47 per run on average); this trace covers only one of them.

**Candidate fixes, none of them tested:**

- **The likelihood cost (NLL, d² + ln|S| up to a constant)** also counts how uncertain a track is. At 37.2 s it would have preferred the better track (1.38 against 3.10). The tracker already has this cost as an option (`gnn_cost="nll"`), and it cured the same kind of theft in [finding 1](findings.md#1-where-the-id-switches-came-from), but the urban scenario does not use it. One detection does not show that the swap would have been avoided, or that swaps become rarer.
- **Merging two tracks on the same target,** or not letting a lost estimate take a track that has just split off from a followed one.
- **Recognising targets by their looks.**

The seeds of the five worst runs of every case are in `docs/results/urban_main.json` (`worst_seeds`).

## Rejected maps

Buildings are placed at random, and a layout is thrown away and drawn again if it misses the wanted density by more than 2 points or if buildings cut the streets into separate parts. The same map then serves all methods, so this cannot favour one of them.

| maps | needed | layouts redrawn: density missed | layouts redrawn: streets cut | impossible maps |
|---|---|---|---|---|
| city, main comparison | 200 | 41 | 0 | 0 |
| suburb, main comparison | 200 | 0 | 0 | 0 |
| city, 3 drones and 5 targets | 200 | 57 | 0 | 0 |
| density sweep, 0 and 12% | 40 each | 0 | 0 | 0 |
| density sweep, 24% | 40 | 13 | 0 | 0 |
| city, speed sweep | 40 | 6 | 0 | 0 |

## Simplifications

- The drones know the building map, their own position, the number of targets and a noisy start position of each one.
- With sharing, detections arrive without delay or loss.
- The 90° camera turns instantly. A real gimbal or a turning drone would be slower, so the 90° results are optimistic.
- The ground is flat, the drones start hovering, and climbing is not modelled.
- Buildings are upright rectangles; there are no trees, cars or other cover.

## How the numbers are stored

Every file `docs/results/urban_*.json` holds its command, git revision, seeds and configuration, and the `.csv` next to it has one row per run, including the smallest distances and the number of safety violations.

**Code versions.** The files do not all record the same commit: the main comparison and the study with fewer drones record `b7cd20a`, the two sweeps `f707acd`. The simulator (`src/swarmtrack`) is identical in both (same git tree `5fd26817e15f`). The only code difference is the two lines of `examples/urban_study.py` that list the sweep points, shortened as described above. The main comparison was interrupted once, when the computer ran out of memory, and went on from its saved runs with the same code.
