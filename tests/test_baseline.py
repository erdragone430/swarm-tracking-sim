"""Regression guard for the reference configuration.

If a task changes these numbers on purpose, update them here and explain
why in REPORT.md. The tolerance (rel 1e-6) allows only floating-point
differences across platforms/BLAS builds; any logic change trips it.
"""

import pytest

from swarmtrack.experiments.runner import Config, run_many, summarize

BASELINE = {  # Config(), EKF, 50 runs, seed 0
    "ospa": 28.67037583599059,
    "rmse": 29.04690122019667,
    "id_switches": 0.82,
    "continuity": 0.9421883476380577,
}


def test_baseline_regression():
    s = summarize(run_many(Config(), n_runs=50, seed=0))
    for key, expected in BASELINE.items():
        assert s[key][0] == pytest.approx(expected, rel=1e-6), key
