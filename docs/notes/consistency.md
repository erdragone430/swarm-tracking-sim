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
