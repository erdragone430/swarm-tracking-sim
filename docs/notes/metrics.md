# Tracking metrics

**Code:** `src/swarmtrack/metrics/ospa.py`, `matching.py`, `tracking_metrics.py`; computed per step in `run_once` (`src/swarmtrack/experiments/runner.py`) on **confirmed** tracks, using 3-D positions only.

## OSPA (Optimal Sub-Pattern Assignment)
One number per step that scores both **localization** error and **cardinality** error (too many or too few tracks). For sets $X$ ($m$ points) and $Y$ ($n$ points) with $m \le n$, cut-off $c$ and order $p$:
$$\text{OSPA}(X,Y) = \Big(\frac{1}{n}\Big[\min_{\pi} \sum_{i=1}^{m} \min(d(x_i, y_{\pi(i)}), c)^p + c^p (n-m)\Big]\Big)^{1/p}$$
The defaults are $c = 100$ m and $p = 1$. Both sets empty gives 0, and exactly one empty gives $c$. Every missing or extra track costs $c$, and every match costs its distance, capped at $c$. The run value is the mean over all steps.
*Intuition:* "the average per-object error if every unmatched object counts as $c$ metres off".
*Failure modes:* The value depends heavily on $c$. It says nothing about track identity, so a track that swaps targets scores the same.

## Truth-to-track matching
`match_truth_to_tracks` runs Hungarian on Euclidean distance and keeps pairs closer than $d_{max} = 100$ m. The result `{truth_id: track_id}` per step feeds the identity metrics below.

## Continuity
For each target, the fraction of the steps it is alive during which some track is matched to it. The run value is the mean over targets.
*Failure modes:* It doesn't care *which* track is matched (identity is ignored), and confirmation delay counts against it.

## ID switches
The number of times a target's matched track ID differs from the ID it was last matched to. Gaps are skipped, so losing a target and re-acquiring it with a new track counts as one switch.
*Failure modes:* It counts switches, not their duration. A single wrong swap lasting 50 steps counts the same as one lasting 1 step.

## Position RMSE
$\sqrt{\text{mean}\ \|p_{\text{truth}} - p_{\text{track}}\|^2}$, pooled over **matched pairs only**, across all steps and targets.
*Failure modes:* **Survivorship bias.** Errors above $d_{max}$ are unmatched and therefore never counted. A tracker that loses hard targets can show a *better* RMSE. Always read it together with continuity and OSPA. It is NaN when nothing was ever matched.

## False tracks
`false_tracks` is the mean, over steps, of the number of confirmed tracks that are not matched to any truth (within $d_{max}$). It counts clutter that got confirmed, duplicate tracks on one target, and tracks that drifted away while coasting.
*Failure modes:* A track that is more than $d_{max}$ off its target counts as false *and* leaves the target unmatched. That is the right outcome for scoring, but it means the metric cannot tell "lost" apart from "spurious".

## Confirmation delay
For each target, the number of steps from its first alive step to the first step it is matched to a confirmed track. The run value is the mean over targets that were ever matched. With `n_confirm = 3` and a detection on every scan, the minimum is 2 (birth scan plus two more hits). Missed detections and gating failures add to it.
*Failure modes:* Targets that are never matched are excluded, and that exclusion makes the delay look better. Their absence shows up in continuity instead, so read the two together.

## Track NEES
`nees` in `run_once` is the 6-D NEES $e^\top P^{-1} e$ (see `consistency.md`) of each matched (truth, confirmed track) pair, averaged over all such pairs in the run. A value of about 6 means the tracker's covariances are honest *inside the full multi-target pipeline*, including the effects of initialization and missed detections.
*Failure modes:* Only matched pairs count, which is the same survivorship bias as RMSE. A single badly overconfident track can dominate the mean.
