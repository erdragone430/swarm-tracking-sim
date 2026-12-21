# Gating (Mahalanobis)

**Code:** `src/swarmtrack/association/gating.py` (`mahalanobis_sq`, `gate`); used in `Tracker.step`.

## What it is
A cheap test that rules out measurement–track pairs that are statistically implausible, before the (more expensive, more fragile) association step.

## Why we need it
With $T$ tracks and $M$ measurements there are $T \times M$ candidate pairs, and most are absurd: a measurement 3 km away from a track cannot be its detection. Gating removes them. This saves computation and, more importantly, stops clutter far from a track from being associated to it.

## Key equations
For track prediction $(\hat z, S)$ (from `predict_measurement`) and measurement $z$:
$$y = z - \hat z \ (\text{azimuth wrapped}),\qquad d^2 = y^\top S^{-1} y$$
If $z$ really comes from the track and the filter is consistent, then $d^2 \sim \chi^2_{m}$ with $m$ = measurement dimension (3 here). The gate accepts the pair if $d^2 < \gamma$, with $\gamma = \chi^2_{m}$ quantile at 0.99, which is **11.34** for $m=3$. So 1% of true detections fall outside the gate (gate probability $P_G = 0.99$).

The gate is an ellipsoid with volume $V = \tfrac{4\pi}{3}\gamma^{3/2}\sqrt{|S|}$. The expected number of clutter points inside it is (clutter density) × $V$.

## Intuition
$d^2$ measures distance in units of "expected spread". A measurement 50 m from a track with 5 m uncertainty is very far. The same 50 m with 100 m uncertainty is close. Uncertain tracks (just started, or coasting through misses) have big gates and attract more clutter.

## Failure modes
- **Overconfident filter.** If $S$ is too small, true detections fall outside the gate. The track then coasts, its $P$ grows, and it may be deleted. A filter that lags behind a maneuver produces exactly this.
- **Large gates.** New tracks start with a large $P_0$, so their gates are big and clutter is likely to fall inside.
- **Dimension.** $\gamma$ depends on $m$. A 2-D camera measurement needs $\chi^2_2$, not $\chi^2_3$ (task T05a).
- **Cost.** The current loop is $O(TM)$ Python calls per scan (task T08).
