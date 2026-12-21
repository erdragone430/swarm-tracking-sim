# Filter consistency (NEES / NIS)

**Code:** `src/swarmtrack/metrics/consistency.py` (`nees`, `nis`); tests in `tests/test_kalman_consistency.py` and `tests/test_ekf_consistency.py`.

## What it is
Checks that a filter's **reported uncertainty matches its actual errors**. A filter can have a small error and still be wrong about how sure it is, and everything downstream (gating, fusion, sensor management) trusts $P$.

## Key equations
**NEES** (normalized estimation error squared). This needs the truth, so it is only available in simulation:
$$\epsilon = (x - \hat x)^\top P^{-1} (x - \hat x) \sim \chi^2_{n_x} \quad\Rightarrow\quad \mathbb E[\epsilon] = n_x = 6$$
**NIS** (normalized innovation squared). This needs only data, so it is also usable on real sensors:
$$\nu = y^\top S^{-1} y \sim \chi^2_{n_z} \quad\Rightarrow\quad \mathbb E[\nu] = n_z = 3$$
To test, average over $N$ Monte Carlo runs × $K$ steps and check that the mean lies close to the dimension. The tests use fixed bands, for example mean NEES in (5.5, 6.5) over 200 runs × 100 steps, with seed 0.

## Intuition
NEES ≈ 6 means "my errors are as big as I say they are".
- NEES ≫ 6: the filter is **overconfident**. Errors are bigger than $P$ claims, so it will gate out true detections. Typical cause: $Q$ too small, or a linearization error.
- NEES ≪ 6: the filter is **underconfident**. It wastes information and its gates are too large, so they let clutter in.

## Failure modes of the test itself
- Samples from consecutive steps are correlated, so a χ² band computed as if all $N \cdot K$ samples were independent would be too narrow. That is why the bands here are set by hand, with a fixed seed.
- NEES needs a perfect truth-to-track correspondence. Inside the multi-target tracker it is only meaningful on matched pairs (task T02a).
- Matching the *mean* is necessary but not sufficient: a filter can be overconfident in some places and underconfident in others and still average to 6.

## Robustness to a wrong model (T04c)
What if the tracker assumes the wrong noise levels? `Config.tracker_q`, `tracker_sigma_r` and `tracker_sigma_ang` change what the tracker *believes*, while the data are still generated with the true values. Each was scaled by 0.5 or 2 **in variance** (for R: σ × 1/√2 or √2), one at a time. For the IMM (variant A, tuned), "q" means both q_cv and q_ct. Non-maneuvering scenario (the only one with a single "true" q). Fresh seed 8, 1000 paired runs against the matched tracker, Bonferroni over 56 comparisons. Command: `uv run python examples/robustness.py 1000 8`; data: `docs/results/robustness_*`. RMSE counts only pairs within 100 m.

| tracker | assumed | OSPA [m] | RMSE [m] | ID switches | NEES |
|---|---|---|---|---|---|
| CV | matched | 28.14 | 27.67 | 0.094 | 6.15 |
| CV | q × 0.5 | 28.41 | 28.04 | 0.099 | 8.35 |
| CV | q × 2 | 28.26 | 27.86 | 0.080 | 4.91 |
| CV | R × 0.5 | **33.80** | 33.50 | **2.49** | 11.43 |
| CV | R × 2 | 27.94 | 27.36 | 0.013 | 4.11 |
| IMM A | matched (tuned) | 29.50 | 29.93 | 0.036 | 3.59 |
| IMM A | q × 0.5 | 29.58 | 30.06 | 0.045 | 4.01 |
| IMM A | q × 2 | 29.50 | 29.94 | 0.023 | 3.29 |
| IMM A | R × 0.5 | **34.97** | 36.27 | **1.66** | 7.10 |
| IMM A | R × 2 | 28.55 | 28.41 | 0.012 | 2.07 |

What it shows:
- **NEES moves the expected way in every cell.** Assumed noise too small → overconfident (NEES up); too large → underconfident (NEES down). This is the textbook check, and it passes.
- **R too small is the dangerous mistake.** OSPA +5.66 ± 0.24 (CV) and +5.46 ± 0.20 (IMM); ID switches +2.40 ± 0.15 and +1.62 ± 0.15. The gates become too tight, true detections fall outside them, and tracks die and are re-born under new IDs.
- **q is forgiving.** A factor of 2 either way costs at most +0.27 m OSPA (CV, q × 0.5). For the IMM, q × 2 makes no difference (−0.00 ± 0.03).
- **R too large *helps* a little:** −0.20 ± 0.06 m OSPA for CV, and −0.95 ± 0.05 m for the IMM, with fewer ID switches (−0.08 for CV). The matched R is optimal for the filter *alone* (minimum-variance update), but the tracker also gates and associates. Wider gates lose fewer true detections, and the extra smoothing is harmless at this clutter density. The IMM, whose large q_ct makes it noisy on straight flight, gains the most from the extra smoothing. Exploratory: this was not tuned or tested on a second seed, and with dense clutter the wider gates should start to hurt.
- **Pd** is not in the GNN tracker's model (only n_confirm and max_miss implicitly assume it), so there is no Pd mismatch to test until JPDA (T07).

Practical rule: when unsure, overestimate R rather than underestimate it. q matters much less.
