# Visualization

**Code:** `src/swarmtrack/viz/animate.py` (GIF of one run), `src/swarmtrack/viz/plots.py` (sweep heatmaps and line plots); `simulate(cfg, seed, record=True)` in `src/swarmtrack/experiments/runner.py`; demo `examples/animate_demo.py`.

## What it is
- **Recorded history.** `simulate(..., record=True)` returns, for every step: the truth states, the scan (measurements plus their hidden origin), every track (id, status, x, P) and the truth-to-track match. Recording only reads state, so the metrics are identical with or without it (tested).
- **Animation.** A top view (x–y) per step, with one shape and one color per role, and the same legend in every frame:
  - targets: orange arrowheads along the velocity, at the true position, with a trail (live targets only);
  - drones: blue quadcopters with their trail and a line for each radar beam; ground stations: a black radar dish;
  - detections: grey dots; false alarms (clutter): light grey crosses;
  - confirmed tracks: a ring with the track number and a 2σ ellipse. Black if a target is within the 100 m matching distance; red, with a question mark after the number, if not;
  - unconfirmed tracks: a dotted grey ellipse without a number.
- **Side by side.** `animate({"title a": run_a, "title b": run_b}, ...)` draws several runs of one scenario with the same view. `show_switches=True` marks every place where a target's track was lost and replaced, and counts them.

GIFs are written with the Pillow writer, which matplotlib already depends on, so no ffmpeg is needed.

## Why we need it
Metrics say *that* something went wrong. A picture says *what*. A track coasting off on a straight line during a turn, a clutter point captured by a fresh track, or a duplicate track next to a real one are each obvious in two frames and invisible in an OSPA number.

## Key equation: the 2σ ellipse
For the position covariance $P_{xy}$ with eigenvalues $\lambda_1 \ge \lambda_2$ and eigenvectors $e_1, e_2$, the $n\sigma$ ellipse has semi-axes $n\sqrt{\lambda_i}$ along $e_i$:
$$\{p : (p - \hat p)^\top P_{xy}^{-1} (p - \hat p) = n^2\}$$
In 2-D, the 2σ ellipse contains the true position with probability $1 - e^{-2} \approx 86\%$ (not 95%: that is the 1-D figure).

## Failure modes
- The view is fixed around the truth trajectories. Clutter far away is simply not shown.
- The top view hides altitude. Errors in z are invisible, and two objects that look close can be kilometres apart in height (see the T4 example in [closed_loop.md](closed_loop.md)).
- Track colors do not follow the matched target. Identity is shown by the `T<id>` label, so an ID switch appears as the label changing.

## Example clips
`uv run python examples/animate_demo.py 0` draws these two runs (seed 0, one radar outside the view):

![Three targets in straight flight](../media/tracking_baseline.gif)

*Straight flight: the constant-velocity filter follows the targets, with one track lost and replaced.*

![Turning targets with a constant-velocity filter](../media/tracking_maneuvering.gif)

*Turning targets: the same filter loses its tracks in the turns. The side-by-side comparison with the IMM is in [findings.md](findings.md).*

To draw your own scenario, use `uv run swarmtrack demo` (`src/swarmtrack/demo.py`): it reuses the swarm scenario, `simulate` and `animate`, with the drones on a ring around the ground radar.
