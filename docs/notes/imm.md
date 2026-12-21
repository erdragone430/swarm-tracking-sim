# Interacting Multiple Model (IMM) filter

**Code:** `src/swarmtrack/estimation/imm.py` (`IMMFilter`, `ImmConfig`, `LinearModel`, `make_imm_factory`); enabled with `Config.imm = ImmConfig(...)` (the mode filters are `Config.filter_cls`, EKF by default). Tuning: `examples/tune_imm.py`; evaluation: `examples/compare_imm.py`.

## What it is
A bank of Kalman-family filters, one per **motion model (mode)**, that run in parallel and share their information through a Markov chain over the modes. Variant A uses three linear 6-D modes: CV, a left turn at +0.1 rad/s and a right turn at −0.1 rad/s (`ct_F`, see `ct_model.md`). From outside it looks like one filter: `x` and `P` are the moment-matched combination of the modes.

## Why we need it
A single CV filter must choose between a small q (good on straight legs, but it lags and becomes overconfident in turns) and a large q (copes with turns, but is noisy everywhere). The IMM uses the right model at the right time and *estimates which one that is* from the data.

## Key equations
Modes $j = 1..M$, with mode probabilities $\mu_j$ and transition matrix $\Pi_{ij} = P(\text{mode } j \text{ at } k+1 \mid \text{mode } i \text{ at } k)$. Here $\Pi_{jj} = p_{stay}$ and the rest is spread evenly.

1. **Mixing.** Predicted mode probability $c_j = \sum_i \Pi_{ij}\mu_i$, and mixing weights $\mu_{i|j} = \Pi_{ij}\mu_i / c_j$. Each mode restarts from
$$x^0_j = \sum_i \mu_{i|j}\, x_i,\qquad P^0_j = \sum_i \mu_{i|j}\big(P_i + (x_i - x^0_j)(x_i - x^0_j)^\top\big)$$
2. **Mode-matched prediction** with the mode's own $F_j, Q_j$.
3. **Update** every mode with the same measurement: innovation $y_j$, covariance $S_j$, likelihood $\Lambda_j = \mathcal N(y_j; 0, S_j)$.
4. **Mode probabilities:** $\mu_j \propto \Lambda_j\, c_j$ (computed in log space for stability).
5. **Output:** $x = \sum_j \mu_j x_j$, $P = \sum_j \mu_j \big(P_j + (x_j - x)(x_j - x)^\top\big)$.

Gating and association use the measurement prediction of the combined $(x, P)$. A missed detection runs steps 1–2 only, so $\mu$ simply drifts by $\Pi$.

## Intuition
Mixing is the clever part. Without it, a turn mode that has been unlikely for a while would have drifted far from the truth and could not take over when a turn starts. Mixing lets every mode restart from the best current guess each step, so when a turn starts, the turn filter is already in the right place and its likelihood immediately wins. The spread term $(x_i - x^0_j)(\cdot)^\top$ is what keeps the combined covariance honest when the modes disagree.

## Measured (variant A)
Tuned on seed 1000 (200 runs, maneuvering scenario, objective OSPA; grid in `docs/results/tuning_imm.csv`). The CV baseline was tuned the same way, so its q got a fair chance too. Evaluated on fresh seed 6, 1000 paired runs, Bonferroni over 21 comparisons per scenario. Data: `docs/results/imm_*`. RMSE counts only pairs matched within 100 m.

| scenario | config | OSPA [m] | RMSE [m] | ID switches | NEES (6 = consistent) |
|---|---|---|---|---|---|
| maneuvering | CV, q = 0.5 | 41.51 | 42.41 | 6.84 | 55.2 |
| maneuvering | CV, tuned q = 100 | 34.20 | 37.66 | 0.16 | 4.0 |
| maneuvering | **IMM A3** (CV + ±0.1) | **31.57** | **33.71** | 0.25 | 4.8 |
| maneuvering | IMM A7 (CV + ±0.05, ±0.1, ±0.15) | 31.29 | 33.31 | 0.30 | 5.2 |
| non-maneuvering | CV, q = 0.5 | 28.05 | 27.59 | 0.075 | 6.2 |
| non-maneuvering | CV, tuned q = 100 | 35.10 | 38.63 | 0.032 | 3.3 |
| non-maneuvering | IMM A3 | 29.36 | 29.84 | 0.040 | 3.6 |

Paired differences:
- On maneuvering targets, IMM A3 − CV(0.5): OSPA −9.94 ± 0.27, ID switches −6.60 ± 0.18.
- IMM A3 − CV(tuned): OSPA −2.63 ± 0.11, RMSE −3.95 ± 0.13. ID switches are +0.09 ± 0.04; the very "loose" CV with q = 100 almost never loses a track.
- On non-maneuvering targets, IMM A3 − CV(0.5): **OSPA +1.32 ± 0.07 (+4.7%), RMSE +2.25 ± 0.10 (+8.2%)**. This is the price of the IMM: its turn modes have q_ct = 20, and some probability always leaks to them. Its NEES of 3.6 says it is underconfident on straight flight.
- A larger bank (7 vs. 3 models) helps a little on maneuvering targets (−0.28 ± 0.06 OSPA) and hurts on straight flight (+1.20 ± 0.04). Each extra mode adds probability mass on wrong models.

## Failure modes
- **Tuning objective decides the trade-off.** These parameters were tuned for maneuvering targets only. A combined objective would trade some turn performance for straight-flight accuracy.
- **Fixed turn rates** (variant A) only roughly match turns at 0.05 or 0.15 rad/s; the large q_ct absorbs the difference. Variant B estimates ω instead.
- **Cost.** M mode filters means about M times the work per track. In this scenario the IMM was still faster overall, because it loses fewer tracks and so keeps fewer tentative ones.
- **Mode probabilities are not the truth.** μ tells you which model explains the data best right now, not what the target is "really" doing.
