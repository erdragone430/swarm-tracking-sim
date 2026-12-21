# Track management (birth, confirmation, deletion)

**Code:** `src/swarmtrack/tracking/track.py` (`Track`) and `src/swarmtrack/tracking/tracker.py` (`Tracker`).

## What it is
The logic that decides **how many targets exist**. Filters only estimate the state of a target that is already known to exist. Track management starts tracks, confirms them, and deletes them.

One `Tracker.step(Z)` does the following, in order:

1. **predict** every track to the current step;
2. **gate** every (track, measurement) pair (`gating.md`);
3. **associate** with GNN (`gnn.md`);
4. **update** the tracks that got a measurement (`register_hit`); the others get `register_miss`;
5. **delete** tracks with too many consecutive misses;
6. **birth**: unassigned measurements start new *tentative* tracks. By default this uses two-point initialization (`track_initialization.md`). With `init="single"`, every unassigned measurement starts a track at `to_cartesian(z)` with **zero velocity** and $P_0 = \operatorname{diag}(50^2 I_3, 100^2 I_3)$.

Track life cycle:

- `tentative` → `confirmed` once `hits ≥ n_confirm` (default 3; the birth counts as hit 1). Hits don't need to be consecutive, but a miss is never undone.
- `tentative` is deleted after `max_miss_tentative` = 2 consecutive misses.
- `confirmed` is deleted after `max_miss_confirmed` = 5 consecutive misses (it *coasts* on predictions until then).

Only confirmed tracks are reported and scored.

## Why we need it
Targets appear and disappear, and every scan contains clutter. Without a confirmation step, every false alarm would be reported as a target. Without coasting, every missed detection ($P_d = 0.9$, so about one in ten scans) would kill the track.

## Intuition
- **Confirmation trades speed for purity.** For clutter to become a confirmed track, it has to fall inside the same moving gate `n_confirm − 1` more times, which is very unlikely. A real target needs `n_confirm` scans before it is reported.
- **Coasting trades continuity for accuracy.** A coasting track drifts and its $P$ grows, so it is less accurate and has a larger gate. Larger `max_miss_confirmed` therefore worsens OSPA (an observed finding), while smaller values cause track breaks that show up as ID switches.
- **Zero-velocity start.** The velocity prior of σ = 100 m/s comfortably covers the true ~72 m/s, but it makes the second-scan gate large (position σ ≈ $\sqrt{50^2 + 100^2}$ ≈ 112 m per axis). Large gates are where clutter gets in. Two-point initialization (now the default) fixes this; see the finding in `track_initialization.md`.

## Failure modes
- **Track breaks.** A confirmed track dies during a run of misses and a new one is born, which counts as an ID switch and a gap in continuity.
- **Clutter seeding.** About λ = 3 tentative tracks are created per scan from clutter. They are harmless but cost computation.
- **Duplicate tracks.** If a target's detection is missed by an existing track (for example because the gate is too small), it starts a second track, and the two can coexist for a while.
- **No track merging or score.** The rule is a plain hit/miss count, not a likelihood-based score such as SPRT.

## Measured trade-offs (n_confirm × max_miss_confirmed)
Sweep on the default configuration (two-point init), 1000 runs per cell on common seeds (seed 2). Differences are paired against the default cell (n_confirm = 3, max_miss = 5) with Bonferroni-corrected 95% CIs over 105 comparisons. The sweep is exploratory. Command: `uv run python examples/sweep_tracking.py 1000 2`. Table: `docs/results/sweep_nconfirm_maxmiss.csv`. Figures: `docs/figures/sweep_*.png`.

- **Longer coasting (larger max_miss) is worse for OSPA and false tracks.** With n_confirm = 3: max_miss 8 → OSPA +3.76 ± 0.15 m, false tracks +0.083 ± 0.003 per step; max_miss 12 → OSPA +7.86 ± 0.35 m, false tracks +0.187 ± 0.006. A coasting track on a target that has died is counted as a false track and adds the cut-off $c$ to OSPA.
- **Very short coasting (max_miss = 3) wins on OSPA but causes ID switches.** OSPA −2.60 ± 0.12 m, but ID switches +0.13 ± 0.05: two misses in a row ($P_d = 0.9$, so this happens) kill the track, and its target is re-acquired under a new ID.
- **Stricter confirmation (larger n_confirm) costs continuity.** Continuity 0.968 / 0.941 / 0.913 / 0.885 for n_confirm = 2 / 3 / 4 / 5 at max_miss = 5. Each step of n_confirm delays reporting by one scan.
- **ID switches fall with stricter confirmation** (0.088 / 0.058 / 0.040 / 0.022 per run at max_miss = 5), but with two-point init they are already rare. Only n_confirm = 2 vs. 3 is significant after correction (+0.030 ± 0.025).

There is no free lunch: OSPA prefers short coasting, identity prefers longer coasting, and continuity prefers fast confirmation.
