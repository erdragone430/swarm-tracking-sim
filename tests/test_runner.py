import math
import warnings

import numpy as np

from swarmtrack.experiments.runner import Config, mean_ci, run_many, summarize


def test_summarize_nan_safe():
    mean, ci = summarize([{"a": 1.0}, {"a": float("nan")}, {"a": 3.0}])["a"]
    assert mean == 2.0
    # n counts finite values only: CI uses sqrt(2), not sqrt(3)
    assert math.isclose(ci, 1.96 * np.std([1.0, 3.0], ddof=1) / np.sqrt(2))


def test_mean_ci_reports_finite_count():
    assert mean_ci([1.0, np.nan, 3.0, np.inf])[2] == 2


def test_summarize_all_nan_no_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mean, ci = summarize([{"a": float("nan")}, {"a": float("nan")}])["a"]
    assert math.isnan(mean) and math.isnan(ci)


def test_summarize_single_value():
    mean, ci = summarize([{"a": 5.0}])["a"]
    assert mean == 5.0 and math.isnan(ci)


def test_summarize_on_real_runs():
    s = summarize(run_many(Config(n_steps=40), n_runs=3, seed=0))
    assert set(s) == {"ospa", "rmse", "id_switches", "continuity"}
    assert all(np.isfinite(m) for m, _ in s.values())
