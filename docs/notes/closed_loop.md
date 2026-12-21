# The closed sense → decide → act loop

**Code:** `src/swarmtrack/experiments/closed_loop.py` (`run_closed_loop`), which calls `runner.simulate`; animation: `examples/animate_closed_loop.py` → `docs/media/closed_loop.gif`.

![Closed loop, seed 0](../media/closed_loop.gif)

*configs/drones.toml, seed 0 (not cherry-picked): a static surveillance radar (bottom left) starts tracks; two drones (triangles, with trails) carry one-beam radars, aim them (dashed) at the tracks with the most expected information gain, and fly to where that gain is larger. Detections shown are the surveillance radar's. Tracks are drawn after the update, so a beam may point at a track that was deleted in the same step.*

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
