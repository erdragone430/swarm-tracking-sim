"""Regression guard for the reference configuration.

If a task changes these numbers on purpose, update them here and explain why in
REPORT.md. The tolerance (rel 1e-6) allows only floating-point differences across
platforms/BLAS builds; any logic change trips it.

History of the default baseline (Config(), EKF, 50 runs, seed 0):
- original, single RNG stream: OSPA 28.670, RMSE 29.047, ID switches 0.82, continuity 0.942
- T00e, named RNG streams: OSPA 30.352, RMSE 29.787, ID switches 1.14, continuity 0.944
  (still reproducible with init="single", see BASELINE_SINGLE)
- T02d, two-point init by default: BASELINE below
"""

from dataclasses import replace

import pytest

from swarmtrack.experiments.runner import Config, run_many, summarize

BASELINE = {  # Config(), EKF, 50 runs, seed 0
    "ospa": 28.569371586240287,
    "rmse": 28.571706769975982,
    "id_switches": 0.08,
    "continuity": 0.9453550495068658,
    "false_tracks": 0.11366336633663365,
    "confirmation_delay": 2.32,
    "nees": 6.201587049855205,
}

BASELINE_SINGLE = {  # Config(init="single"), EKF, 50 runs, seed 0 (default from T00e to T02d)
    "ospa": 30.35214599130971,
    "rmse": 29.787477012622098,
    "id_switches": 1.14,
    "continuity": 0.9441059492988572,
}


@pytest.mark.parametrize(
    "cfg, expected",
    [(Config(), BASELINE), (replace(Config(), init="single"), BASELINE_SINGLE)],
    ids=["two_point_default", "single"],
)
def test_baseline_regression(cfg, expected):
    s = summarize(run_many(cfg, n_runs=50, seed=0, n_jobs=-1))
    for key, value in expected.items():
        assert s[key][0] == pytest.approx(value, rel=1e-6), key
