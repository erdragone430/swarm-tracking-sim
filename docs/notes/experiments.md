# Monte Carlo experiments (seeds, CRN, confidence intervals)

**Code:** `src/swarmtrack/experiments/runner.py` (`Config`, `run_once`, `run_many`, `mean_ci`, `summarize`); `src/swarmtrack/core/rng.py` (`spawn_rngs`); paired example `examples/compare_filters.py`.

## What it is
- `Config`: one dataclass holding every scenario and tracker parameter.
- `run_once(cfg, seed)`: one full simulation (truth → scans → tracker → metrics). It returns a dict of per-run metrics. `seed` is the run's `SeedSequence` (or an int). It is split into **named streams** with `named_stream` (`src/swarmtrack/core/rng.py`): `truth`, `sensor:radar0` (detections and noise) and `clutter:radar0`.
- `run_many(cfg, n, seed)`: `n` runs, where run $i$ uses child $i$ of `SeedSequence(seed).spawn(n)`.
- `summarize`: mean ± 95% CI per metric. `mean_ci(values)` returns `(mean, ci, n)`, where `n` is the number of finite values.
- `run_many(..., n_jobs=k)` runs in `k` worker processes (joblib). Every run depends only on its own SeedSequence, so the results are bitwise identical to the serial ones.
- `experiments/compare.py`: `paired(cfg_a, cfg_b, n, seed)` runs both configurations on the same seeds and returns the per-metric difference `b − a` as `(mean, ci, n)`. A pair is dropped if either side is NaN.
- `experiments/results.py`: `save_results(stem, runs, cfg, seed)` writes `stem.csv` (one row per run) and `stem.json` (command, git revision, seed, config, summary). This is enough to reproduce or re-analyse any reported number. `load_results` reads them back.

- `experiments/config_io.py` + `swarmtrack run <file.toml>` (`src/swarmtrack/cli.py`): configs as TOML files in `configs/`, loaded with the stdlib `tomllib`. Filters are named `"ekf"` / `"ukf"`, and unknown keys raise an error so a typo cannot silently fall back to a default.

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
- **CRN only holds if the random draws line up.** With a single stream for everything, an extra sensor would shift every later draw, and the two configurations would see different worlds. Named streams fix this. Each stream is seeded from `(run SeedSequence, crc32(name))`, so it depends only on its own name. Adding a sensor or changing the clutter rate leaves the truth and the other sensors' detections bitwise identical (`tests/test_rng.py`). The tracker itself consumes no randomness.
- **Small n.** The normal approximation and `ddof=1` need $n \gtrsim 30$ for reasonable coverage, and heavy-tailed metrics such as ID switches need more.
- **NaN.** A metric can be undefined in a run (no matches, so RMSE is NaN). Dropping NaNs is correct for the mean, but if NaNs are frequent, *which* runs are dropped can bias the result. Report the count $n$.
- **Tuning on the test seeds.** Tuning parameters on seed 0 and reporting on seed 0 overstates performance. Tune on other seeds.
