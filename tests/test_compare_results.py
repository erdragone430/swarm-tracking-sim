import math

import numpy as np

from swarmtrack.estimation.ukf import UnscentedKalmanFilter
from swarmtrack.experiments.compare import paired, paired_diff
from swarmtrack.experiments.results import load_results, save_results
from swarmtrack.experiments.runner import Config, run_many, run_once

N_METRICS = len(run_once(Config(n_steps=40), 0))  # every metric counts in Bonferroni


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


def test_bonferroni_z():
    from swarmtrack.experiments.compare import bonferroni_z

    assert abs(bonferroni_z(1) - 1.959964) < 1e-6
    assert abs(bonferroni_z(16) - 2.955) < 1e-3


def test_paired_study_writes_files(tmp_path, capsys):
    from swarmtrack.experiments.compare import paired_study
    from swarmtrack.experiments.results import load_results

    cfg = Config(n_steps=40)
    cases = {"s": (cfg, Config(n_steps=40, init="two_point"))}
    paired_study(cases, 3, 0, str(tmp_path / "x"), labels=("p", "q"), n_jobs=1)
    _, meta = load_results(tmp_path / "x_s_q")
    assert meta["n_comparisons"] == N_METRICS and "paired_diff_q_minus_p" in meta
    assert "Bonferroni" in capsys.readouterr().out


def test_multi_study_pairs_match_paired(tmp_path):
    import json

    from swarmtrack.experiments.compare import multi_study

    cfgs = {"a": Config(n_steps=40), "b": Config(n_steps=40, init="single")}
    out = multi_study(cfgs, [("a", "b")], 3, 2, str(tmp_path / "m"), n_jobs=1)
    _, _, direct = paired(cfgs["a"], cfgs["b"], 3, 2)
    assert out[("a", "b")]["ospa"] == direct["ospa"]
    meta = json.loads((tmp_path / "m_pairs.json").read_text())
    assert meta["n_comparisons"] == N_METRICS and len(meta["pairs"]) == N_METRICS


def test_save_results_keeps_dots_in_the_stem(tmp_path):
    from swarmtrack.experiments.results import load_results, save_results

    runs = run_many(Config(n_steps=40), 2, 0)
    csv_path, _ = save_results(tmp_path / "cell_q0.5", runs, Config(n_steps=40), 0)
    assert csv_path.name == "cell_q0.5.csv"
    assert load_results(tmp_path / "cell_q0.5")[0][0]["ospa"] == runs[0]["ospa"]


def test_recorded_command_has_no_local_path(monkeypatch):
    import sys
    from pathlib import Path

    from swarmtrack.experiments.results import command_line

    root = Path(__file__).resolve().parents[1]
    out = Path.home() / "elsewhere" / "x"
    argv = [f"{root}/.venv/bin/swarmtrack", "run", f"{root}/configs/a.toml", f"--out={out}"]
    monkeypatch.setattr(sys, "argv", argv)
    assert command_line().endswith(" .venv/bin/swarmtrack run configs/a.toml --out=~/elsewhere/x")


def test_committed_results_contain_no_home_path():
    import re
    from pathlib import Path

    results = Path(__file__).resolve().parents[1] / "docs" / "results"
    files = [f for f in results.rglob("*") if f.is_file()]
    assert files
    home = re.compile(rb"/home/|/Users/|/root/|[A-Za-z]:\\+Users")
    assert [f.name for f in files if home.search(f.read_bytes())] == []
