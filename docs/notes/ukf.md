# Unscented Kalman filter (UKF)

**Code:** `src/swarmtrack/estimation/ukf.py` (`UnscentedKalmanFilter`, `sigma_points`, `ut_weights`). The predict step is the linear KF predict.

## What it is
Instead of linearizing $h$, the UKF sends a small, deterministic set of **sigma points** through the true nonlinear $h$ and fits a Gaussian to the results (the *unscented transform*).

## Why we need it
It captures the mean and covariance of $h(x)$ to second order without needing Jacobians. It is usually more robust than the EKF when $h$ is strongly curved over the uncertainty region.

## Key equations
For $n$ states and parameters $(\alpha, \beta, \kappa)$, $\lambda = \alpha^2 (n+\kappa) - n$. The code defaults are $\alpha=1, \beta=2, \kappa=0$, which give $\lambda=0$.

Sigma points ($2n+1$ of them), with $L = \text{chol}((n+\lambda)P)$:
$$\mathcal X_0 = x,\quad \mathcal X_i = x + L_{:,i},\quad \mathcal X_{n+i} = x - L_{:,i}$$
Weights:
$$W^m_0 = \tfrac{\lambda}{n+\lambda},\ W^c_0 = W^m_0 + 1 - \alpha^2 + \beta,\ W^m_i = W^c_i = \tfrac{1}{2(n+\lambda)}$$
Update:
$$\mathcal Z_i = h(\mathcal X_i),\quad \hat z = \textstyle\sum W^m_i \mathcal Z_i$$
$$S = \textstyle\sum W^c_i (\mathcal Z_i - \hat z)(\cdot)^\top + R,\quad P_{xz} = \sum W^c_i(\mathcal X_i - x)(\mathcal Z_i - \hat z)^\top$$
$$K = P_{xz} S^{-1},\quad x \leftarrow x + K(z - \hat z),\quad P \leftarrow P - K S K^\top$$

**Angle-safe mean.** Azimuths cannot be averaged directly (the mean of +179° and −179° is not 0°). The code averages the wrapped *differences* from $\mathcal Z_0$, adds them back, and wraps the result.

## Intuition
The sigma points form a "skeleton" of the Gaussian: the mean plus ± one scaled standard deviation along each principal direction. Where the skeleton lands after the nonlinearity tells you the shape of the result, much like a tiny deterministic Monte Carlo.

## Failure modes
- **Cholesky failure.** If $P$ loses positive definiteness, `cholesky` raises an error. The update $P - KSK^\top$ is not in Joseph form, so rounding errors can make $P$ slightly indefinite.
- **Parameter choice.** $\lambda < 0$ (small $\alpha$) can make $W_0$ negative and the covariance indefinite. With $\lambda = 0$, the centre point gets mean weight 0.
- **Cost.** It needs $2n+1$ evaluations of $h$ per update instead of one Jacobian.
- **Not a cure-all.** With Gaussian beliefs and a nearly linear $h$, the UKF and EKF give the same results. That is the finding in this project's default scenario.

## Measured: EKF vs. UKF in this project
1000 paired runs on fresh seeds with the default tracker (two-point init). Command: `uv run python examples/compare_filters.py 1000 3`. Data: `docs/results/filters_*`.

- At the default noise (5 mrad) and on a fly-by geometry, there is no measurable difference on any metric. All Bonferroni-corrected CIs include 0, and the OSPA difference is −0.005 ± 0.007 m.
- At high angle noise (50 mrad), the UKF confirms tracks **later** (+0.56 ± 0.53 steps after correction) and has slightly lower continuity (−0.004 ± 0.004). The other metrics show no difference.
- An earlier exploratory hint, "UKF has fewer ID switches at high angle noise", was tested as a pre-specified hypothesis (`examples/confirm_ukf_id_switches.py`, 1000 paired runs, seed 4, Bonferroni over 2 conditions):
  - with the **current default** (two-point init): **not confirmed**, −0.008 ± 0.017 (EKF baseline 0.065 per run);
  - with the **old single-point init**, where the hint was found: **confirmed**, −0.073 ± 0.031 (EKF baseline 0.264).

  So the UKF's advantage was real, but it lived in the badly initialized regime: with huge initial covariances, the UKF's better handling of the nonlinearity helps. Once initialization is fixed, the advantage disappears.
