# The closed sense → decide → act loop

**Code:** `src/swarmtrack/experiments/closed_loop.py` (`run_closed_loop`), which calls `runner.simulate`; animation: `examples/animate_closed_loop.py` → `docs/media/closed_loop.gif`.

![Closed loop, seed 1](../media/closed_loop.gif)

*configs/drones.toml, seed 1, chosen for visual clarity only: it is the first seed whose targets all stay above the ground and never come within 600 m of each other in the top view. No result depends on it. The ground radar scans everything every 5 s and starts the tracks. The two drones aim one radar beam each at the track with the most expected information gain, and fly to where that gain is larger. Detections and false alarms shown are the ground radar's. A red ring is a track with no target within 100 m. Tracks are drawn after the update, so a beam that ends in empty space was aimed at an unconfirmed track, or at one deleted in the same step.*

**Example: what is track T4 at step 98 of seed 0?** (An earlier version of the clip showed seed 0; `uv run python examples/animate_closed_loop.py 0` draws it again, overwriting the clip.) A real track whose target has just gone. T4 followed target 2 from step 20, to within 28 m from its confirmation at step 21 on. Its last hit was at step 95, and target 2 leaves the simulation at step 96. The tracker cannot know that: a missing detection could also be bad luck (P_d = 0.9). So it coasts the track on its predicted path, and the beams keep looking there until five misses in a row delete the track at step 100. For those four steps T4 counts as a false track. In the top view it seems to lie on the path of target 0 (track T1), but the two are 3.4 km apart in altitude: by then target 0 has descended below the ground, which the simulator does not prevent.

## What it is
One simulation step runs the whole cycle:

1. **act:** drones fly from t − dt to t (controllers plus collision avoidance; [drones.md](drones.md));
2. **decide:** tracks are predicted to t, and the policy assigns beams to tracks ([sensor_management.md](sensor_management.md));
3. **plan:** every 5 steps, "info" drones choose new goals from the tracks they were assigned;
4. **sense:** every sensor scheduled at this step scans, and the tracker updates;
5. **score:** truth is matched to tracks and the metrics are accumulated.

The decision uses only tracker output (predicted states and covariances), never truth. The loop is closed because the tracks decide where the sensors look and go, and where they look and go decides which measurements the tracker gets.

## Why one loop, not two
`run_closed_loop` is a thin wrapper around `simulate`, the loop that every experiment already uses. With a separate closed-loop implementation, the open-loop and closed-loop results could drift apart silently. Static platforms, beams and drones are simply configurations of the same loop. `test_closed_loop_static_equals_open_loop` checks that hovering drones reproduce the T12b open-loop runs bitwise.

## Reproducibility
All randomness comes from named streams of the run's SeedSequence (truth, each sensor, each clutter process, the policy, the planner). The same seed gives the same metrics and the same history, arrays included (`test_closed_loop_reproducible`). A new random consumer gets its own stream and never shifts the others.

## Failure modes
- **Order within a step.** Drones move before the beams are aimed, and beams are aimed before the surveillance radar of the same step updates the tracks. The decision can therefore lag by one scan.
- **Feedback can starve tracks.** A track that never gets a beam is updated only by the slow surveillance radar, its uncertainty grows, and it may be lost before its information gain becomes the largest.
