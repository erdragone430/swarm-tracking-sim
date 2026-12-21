import math

import numpy as np

from swarmtrack.estimation.ukf import UnscentedKalmanFilter
from swarmtrack.experiments.compare import paired, paired_diff
from swarmtrack.experiments.results import load_results, save_results
from swarmtrack.experiments.runner import Config, run_many


def test_paired_ci_formula():
    a = [{"m": 1.0}, {"m": 2.0}, {"m": 4.0}, {"m": float("nan")}]
    b = [{"m": 2.0}, {"m": 2.5}, {"m": 6.0}, {"m": 1.0}]
    mean, ci, n = paired_diff(a, b)["m"]
    d = np.array([1.0, 0.5, 2.0])  # NaN pair dropped
    assert n == 3
    assert math.isclose(mean, d.mean())
    assert math.isclose(ci, 1.96 * d.std(ddof=1) / np.sqrt(3))


def test_paired_identical_configs_zero_diff():
    cfg = Config(n_steps=40)
    _, _, diff = paired(cfg, cfg, n_runs=4, seed=1)
    for key, (mean, ci, n) in diff.items():
        # NaN-valued metrics (e.g. no matches in a run) are dropped pairwise
        assert n == 0 or (mean == 0.0 and (ci == 0.0 or math.isnan(ci))), key


def test_paired_ekf_vs_ukf_end_to_end():
    cfg = Config(n_steps=40)
    runs_a, runs_b, diff = paired(cfg, Config(n_steps=40, filter_cls=UnscentedKalmanFilter), 4)
    assert runs_a == run_many(cfg, 4, 0)  # same seeds as a plain run_many
    assert set(diff) == set(runs_a[0]) and all(n > 0 for _, _, n in diff.values())


def test_results_roundtrip_csv_json(tmp_path):
    cfg = Config(n_steps=40)
    runs = run_many(cfg, 3, seed=5)
    save_results(tmp_path / "sub" / "demo", runs, cfg, seed=5, extra={"note": "x"})
    loaded, meta = load_results(tmp_path / "sub" / "demo")
    assert len(loaded) == 3
    for r, s in zip(runs, loaded, strict=True):
        assert r.keys() == s.keys()
        assert all((math.isnan(r[k]) and math.isnan(s[k])) or r[k] == s[k] for k in r)
    assert meta["seed"] == 5 and meta["n_runs"] == 3 and meta["note"] == "x"
    assert meta["config"]["filter_cls"] == "ExtendedKalmanFilter"
    assert meta["git"] and "summary" in meta and "command" in meta
