"""Regression guard for the reference configuration.

If a task changes these numbers on purpose, update them here and explain
why in REPORT.md. The tolerance (rel 1e-6) allows only floating-point
differences across platforms/BLAS builds; any logic change trips it.
"""

import pytest

from swarmtrack.experiments.runner import Config, run_many, summarize

# Re-baselined in T00e (named RNG streams per run). The old single-stream values were
# OSPA 28.670, RMSE 29.047, ID switches 0.82, continuity 0.942; a 1000-run comparison on
# seed 1 showed no difference (all |diff| inside the 95% CI).
BASELINE = {  # Config(), EKF, 50 runs, seed 0
    "ospa": 30.35214599130971,
    "rmse": 29.787477012622098,
    "id_switches": 1.14,
    "continuity": 0.9441059492988572,
}


def test_baseline_regression():
    s = summarize(run_many(Config(), n_runs=50, seed=0))
    for key, expected in BASELINE.items():
        assert s[key][0] == pytest.approx(expected, rel=1e-6), key
