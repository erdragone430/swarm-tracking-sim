"""The ``swarmtrack demo`` command."""

import argparse
import re
from pathlib import Path

import numpy as np
import pytest

from swarmtrack import demo
from swarmtrack.cli import main
from swarmtrack.experiments.runner import run_once, simulate
from swarmtrack.viz import animate as viz


def _parser():
    p = argparse.ArgumentParser()
    demo.add_arguments(p)
    return p


def _config(*argv):
    return demo.build_config(demo.resolve(_parser().parse_args(argv), pytest.fail))


def test_defaults_put_the_drones_on_a_ring_around_the_ground_radar():
    cfg = _config()
    radar, *drones = cfg.platforms
    assert radar.drone is None and radar.position == (0.0, 0.0, 0.0)
    assert (len(drones), cfg.n_targets, cfg.n_steps) == (4, 6, 100)
    ring = [np.hypot(*d.position[:2]) for d in drones]
    np.testing.assert_allclose(ring, demo.RING)
    assert len({tuple(np.round(d.position, 3)) for d in drones}) == 4
    dc = cfg.decentralized
    assert (dc.comm_range, dc.dropout) == (np.inf, 0.0)
    assert dc.share_looks and dc.share_tentative


def test_options_reach_the_config():
    cfg = _config(*"--drones 2 --targets 3 --steps 50 --comm-range 7.5 --dropout 0.2".split())
    assert (len(cfg.platforms), cfg.n_targets, cfg.n_steps) == (3, 3, 50)
    assert (cfg.decentralized.comm_range, cfg.decentralized.dropout) == (7500.0, 0.2)
    dc = _config("--share-evidence", "off").decentralized
    assert not dc.share_looks and not dc.share_tentative
    assert _config("--mode", "centralized").decentralized is None


@pytest.mark.parametrize(
    "argv, message",
    [
        ("--drones 0", "argument --drones: must be a whole number from 1 to 20, got '0'"),
        ("--drones 2.5", "argument --drones: must be a whole number from 1 to 20, got '2.5'"),
        ("--targets many", "argument --targets: must be a whole number"),
        ("--steps 10", "argument --steps: must be a whole number from 37 to 1000, got '10'"),
        ("--seed -1", "argument --seed: must be a whole number, 0 or larger, got '-1'"),
        ("--comm-range 0", "argument --comm-range: must be a distance in km larger than 0"),
        ("--comm-range nan", "argument --comm-range: must be a distance"),
        ("--dropout 1.5", "argument --dropout: must be a probability from 0 to 1, got '1.5'"),
        ("--share-evidence maybe", "argument --share-evidence: invalid choice"),
        ("--mode centralized --dropout 0.2", "--dropout only applies to --mode decentralized"),
        ("--mode centralized --share-evidence off", "--share-evidence only applies to"),
        ("--scenario urban --dropout 0.2", "--dropout only applies to --scenario swarm"),
        ("--map city", "--map only applies to --scenario urban"),
        ("--scenario urban --density 2", "argument --density: must be a fraction from 0 to 0.9"),
        ("--scenario urban --density 0.6 --no-open", "density 0.6 is too high for this map"),
        ("--scenario urban --building-size 20 10", "ranges, smallest first"),
        ("--out demo.mp4", "--out must end in .gif, got 'demo.mp4'"),
        ("--out no/such/folder/a.gif", "the folder 'no/such/folder' must exist"),
    ],
)
def test_bad_input_is_reported_before_simulating(argv, message, capsys, monkeypatch):
    monkeypatch.setattr(demo, "simulate", lambda *a, **k: pytest.fail("simulated anyway"))
    with pytest.raises(SystemExit) as stop:
        main(["demo", *argv.split()])
    assert stop.value.code == 2
    assert message in capsys.readouterr().err


def test_can_open_needs_a_local_display(monkeypatch):
    monkeypatch.setattr(demo.sys, "platform", "linux")
    assert demo.can_open({"DISPLAY": ":0"}) and demo.can_open({"WAYLAND_DISPLAY": "wayland-0"})
    assert not demo.can_open({})
    assert not demo.can_open({"DISPLAY": ":0", "CI": "true"})
    assert not demo.can_open({"DISPLAY": ":10", "SSH_CONNECTION": "a b"})
    monkeypatch.setattr(demo.sys, "platform", "darwin")
    assert demo.can_open({}) and not demo.can_open({"SSH_TTY": "/dev/pts/0"})


def test_a_missing_viewer_is_silent(monkeypatch, capsys):
    def missing(*args, **kwargs):
        raise FileNotFoundError

    monkeypatch.setattr(demo.sys, "platform", "linux")
    monkeypatch.setattr(demo.subprocess, "Popen", missing)
    demo.open_file("x.gif")
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("flags, display, opened", [([], 1, 1), (["--no-open"], 1, 0), ([], 0, 0)])
def test_the_gif_opens_only_when_wanted_and_possible(
    flags, display, opened, tmp_path, monkeypatch, capsys
):
    calls = []
    monkeypatch.setattr(demo, "open_file", calls.append)
    monkeypatch.setattr(demo, "can_open", lambda: bool(display))
    monkeypatch.setattr(viz, "animate", lambda *a, **k: None)
    out = tmp_path / "a.gif"
    main(["demo", "--drones", "1", "--targets", "1", "--steps", "37", "--out", str(out), *flags])
    assert calls == [out] * opened


def test_progress_bar_on_a_terminal(monkeypatch, capsys):
    monkeypatch.setattr(demo.sys.stderr, "isatty", lambda: True, raising=False)
    show = demo._progress("Rendering")
    show(0, 2)
    show(1, 2)
    err = capsys.readouterr().err
    assert " 50%" in err and err.endswith("100%\n")


def test_the_progress_hook_does_not_change_the_run():
    cfg, steps = _config("--drones", "2", "--steps", "40"), []
    metrics, _ = simulate(cfg, 3, progress=lambda k, n: steps.append((k, n)))
    np.testing.assert_equal(metrics, run_once(cfg, 3))
    assert steps == [(k, 40) for k in range(41)]


def test_demo_end_to_end(tmp_path, capsys):
    out = tmp_path / "small.gif"
    argv = "demo --drones 2 --targets 2 --steps 37 --seed 1 --no-open --out".split()
    main([*argv, str(out)])
    assert out.read_bytes()[:6] == b"GIF89a"
    text, err = capsys.readouterr()
    assert str(out) in text
    for label in ("Targets tracked:", "ID switches:", "False tracks:", "Tracking error:"):
        assert label in text
    assert "Simulating" in err and "Rendering" in err


def test_readme_lists_every_option():
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text()
    rows = dict(re.findall(r"^\| `(--[\w-]+)[^|]*\| ([^|]+?) \|", readme, flags=re.M))
    options = {a.option_strings[0]: a.default for a in _parser()._actions if a.dest != "help"}
    for key, value in demo.DEFAULTS["swarm"].items():
        options["--" + key] = value
    assert rows.keys() == options.keys()
    for name in ("--drones", "--targets", "--steps", "--seed", "--mode", "--out"):
        assert rows[name].strip("`") == str(options[name]), name
