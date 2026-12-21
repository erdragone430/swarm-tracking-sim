import subprocess
import sys

import pytest

from swarmtrack.estimation.ukf import UnscentedKalmanFilter
from swarmtrack.experiments.config_io import config_from_dict, load_config
from swarmtrack.experiments.results import load_results
from swarmtrack.experiments.runner import Config, run_many


def test_baseline_toml_equals_default_config():
    assert load_config("configs/baseline.toml") == Config()


def test_load_config_roundtrip(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text('filter_cls = "ukf"\nclutter_rate = 10\nbirth_pos = [1, 2, 3]\n')
    cfg = load_config(p)
    assert cfg.filter_cls is UnscentedKalmanFilter
    assert cfg.clutter_rate == 10.0 and isinstance(cfg.clutter_rate, float)
    assert cfg.birth_pos == (1, 2, 3)


def test_unknown_key_raises():
    with pytest.raises(ValueError, match="unknown config keys"):
        config_from_dict({"clutter": 3})


def test_unknown_filter_raises():
    with pytest.raises(ValueError, match="unknown filter"):
        config_from_dict({"filter_cls": "pf"})


def test_cli_matches_run_many(tmp_path):
    cfg_file = tmp_path / "short.toml"
    cfg_file.write_text("n_steps = 40\n")
    out = tmp_path / "res"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "swarmtrack.cli",
            "run",
            str(cfg_file),
            "--runs",
            "3",
            "--seed",
            "1",
            "--jobs",
            "1",
            "--out",
            str(out),
        ],
        check=True,
        capture_output=True,
    )
    runs, meta = load_results(out)
    expected = run_many(Config(n_steps=40), 3, 1)
    assert [r["ospa"] for r in runs] == [r["ospa"] for r in expected]
    assert meta["seed"] == 1 and meta["config"]["n_steps"] == 40
