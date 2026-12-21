# Monte Carlo experiments (seeds, CRN, confidence intervals)

**Code:** `src/swarmtrack/experiments/runner.py` (`Config`, `run_once`, `run_many`, `mean_ci`, `summarize`); `src/swarmtrack/core/rng.py` (`spawn_rngs`); paired example `examples/compare_filters.py`.

## What it is
- `Config`: one dataclass holding every scenario and tracker parameter.
- `run_once(cfg, rng)`: one full simulation (truth → scans → tracker → metrics). It returns a dict of per-run metrics.
- `run_many(cfg, n, seed)`: `n` runs on independent generators from `SeedSequence(seed).spawn(n)`.
- `summarize`: mean ± 95% CI per metric.

## Why we need it
A tracker's performance in a single run is mostly luck (where the clutter fell, which detections were missed). Only averages over many runs, *with an error bar*, support a claim such as "A is better than B".

## Key equations
For finite values $v_1..v_n$ (NaNs dropped, and $n$ counts only the finite ones):
$$\bar v \pm 1.96\,\frac{s}{\sqrt n},\qquad s = \text{std}(v, \text{ddof}=1)$$
This is a normal-approximation 95% CI for the **mean**, not a range for single runs.

**Paired comparison (common random numbers).** Run A and B on the *same* seeds and analyse $d_i = a_i - b_i$:
$$\operatorname{Var}(\bar d) = \frac{\operatorname{Var}(a) + \operatorname{Var}(b) - 2\operatorname{Cov}(a,b)}{n}$$
Both methods see the same world, so $\operatorname{Cov}(a,b)$ is large and the CI on the difference is much narrower than the two separate CIs suggest. A difference is claimed only if its CI excludes 0. When many comparisons are made (for example in a sweep), the per-comparison level has to be corrected (Bonferroni: z = $\Phi^{-1}(1 - 0.025/m)$).

## Intuition
`SeedSequence.spawn` gives statistically independent streams that are reproducible, and the first $k$ of them do not depend on $n$. Run $i$ is therefore always the same world, whether you do 50 runs or 200.

## Failure modes
- **CRN only holds if the random draws line up.** Today one stream feeds truth, detections, noise and clutter. Two configurations that use the stream differently (an extra sensor, maneuvers) stop seeing the same world, and pairing no longer helps. The tracker itself consumes no randomness, which is why EKF vs. UKF *is* properly paired. Task T00e fixes the general case.
- **Small n.** The normal approximation and `ddof=1` need $n \gtrsim 30$ for reasonable coverage, and heavy-tailed metrics such as ID switches need more.
- **NaN.** A metric can be undefined in a run (no matches, so RMSE is NaN). Dropping NaNs is correct for the mean, but if NaNs are frequent, *which* runs are dropped can bias the result. Report the count $n$.
- **Tuning on the test seeds.** Tuning parameters on seed 0 and reporting on seed 0 overstates performance. Tune on other seeds.
