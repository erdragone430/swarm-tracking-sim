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
    assert {"ospa", "rmse", "id_switches", "continuity", "false_tracks"} <= set(s)
    assert np.isfinite(s["confirmation_delay"][0]) and np.isfinite(s["nees"][0])
    assert all(np.isfinite(m) for m, _ in s.values())


def test_run_once_reproducible():
    from swarmtrack.experiments.runner import run_once

    cfg = Config(n_steps=40)
    a = run_once(cfg, 123)
    b = run_once(cfg, 123)
    c = run_once(cfg, 124)
    assert a == b
    assert a != c


def test_run_many_seed_spawning_independent():
    cfg = Config(n_steps=40)
    runs = run_many(cfg, n_runs=4, seed=7)
    assert runs == run_many(cfg, n_runs=4, seed=7)
    # spawned children differ from each other; prefix is stable when n grows
    assert len({r["ospa"] for r in runs}) == 4
    assert run_many(cfg, n_runs=6, seed=7)[:4] == runs


def test_run_many_parallel_equals_serial():
    cfg = Config(n_steps=40)
    assert run_many(cfg, n_runs=8, seed=3, n_jobs=4) == run_many(cfg, n_runs=8, seed=3)


def test_tracker_q_defaults_to_truth_q():
    from swarmtrack.experiments.runner import run_once

    cfg = Config(n_steps=40)
    assert run_once(Config(n_steps=40, tracker_q=cfg.q), 2) == run_once(cfg, 2)
    assert run_once(Config(n_steps=40, tracker_q=5.0), 2) != run_once(cfg, 2)


def test_tracker_params_default_to_truth():
    from swarmtrack.experiments.runner import run_once

    cfg = Config(n_steps=40)
    same = Config(
        n_steps=40, tracker_q=cfg.q, tracker_sigma_r=cfg.sigma_r, tracker_sigma_ang=cfg.sigma_ang
    )
    assert run_once(same, 3) == run_once(cfg, 3)


def test_r_mismatch_moves_nees_the_expected_way():
    from swarmtrack.experiments.runner import run_many, summarize

    def nees(**kw):
        return summarize(run_many(Config(n_steps=40, **kw), 20, 5))["nees"][0]

    matched = nees()
    assert nees(tracker_sigma_r=10.0, tracker_sigma_ang=0.0025) > matched  # R too small
    assert nees(tracker_sigma_r=40.0, tracker_sigma_ang=0.01) < matched  # R too large
