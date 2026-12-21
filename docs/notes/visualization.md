# Visualization

**Code:** `src/swarmtrack/viz/animate.py` (GIF of one run), `src/swarmtrack/viz/plots.py` (sweep heatmaps and line plots); `simulate(cfg, seed, record=True)` in `src/swarmtrack/experiments/runner.py`; demo `examples/animate_demo.py`.

## What it is
- **Recorded history.** `simulate(..., record=True)` returns, for every step: the truth states, the scan (measurements plus their hidden origin), every track (id, status, x, P) and the truth-to-track match. Recording only reads state, so the metrics are identical with or without it (tested).
- **Animation.** A top view (x–y) per step: truth trails (one categorical color per target, live targets only), detections (dark dots), clutter (grey crosses), confirmed tracks (square plus ID label plus solid 2σ ellipse) and tentative tracks (dotted grey ellipse). GIFs are written with the Pillow writer, which matplotlib already depends on, so no ffmpeg is needed.

## Why we need it
Metrics say *that* something went wrong. A picture says *what*. A track coasting off on a straight line during a turn, a clutter point captured by a fresh track, or a duplicate track next to a real one are each obvious in two frames and invisible in an OSPA number.

## Key equation: the 2σ ellipse
For the position covariance $P_{xy}$ with eigenvalues $\lambda_1 \ge \lambda_2$ and eigenvectors $e_1, e_2$, the $n\sigma$ ellipse has semi-axes $n\sqrt{\lambda_i}$ along $e_i$:
$$\{p : (p - \hat p)^\top P_{xy}^{-1} (p - \hat p) = n^2\}$$
In 2-D, the 2σ ellipse contains the true position with probability $1 - e^{-2} \approx 86\%$ (not 95%: that is the 1-D figure).

## Failure modes
- The view is fixed around the truth trajectories. Clutter far away is simply not shown.
- The top view hides altitude. Errors in z are invisible.
- Track colors do not follow the matched target. Identity is shown by the `T<id>` label, so an ID switch appears as the label changing.
