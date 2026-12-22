from dataclasses import replace

import numpy as np
import pytest

from swarmtrack.experiments.config_io import load_config
from swarmtrack.experiments.runner import (
    Config,
    DecentralizedConfig,
    PlatformConfig,
    SensorConfig,
    run_once,
    simulate,
)


def _two_radars(n_steps=50, **dc):
    """Two static radar platforms, each a node with its own tracker."""
    platforms = (
        PlatformConfig("a", (0.0, 0.0, 0.0), sensors=(SensorConfig(),)),
        PlatformConfig("b", (8000.0, 0.0, 0.0), sensors=(SensorConfig(),)),
    )
    return Config(n_steps=n_steps, platforms=platforms, decentralized=DecentralizedConfig(**dc))


def test_local_trackers_run_inside_the_loop():
    m, hist = simulate(_two_radars(), 0, record=True)
    assert np.isfinite(m["ospa"]) and m["continuity"] > 0.5  # both nodes track on their own
    full = ~np.eye(2, dtype=bool)
    assert all(np.array_equal(h["comm"], full) for h in hist)  # range inf, dropout 0


def test_out_of_range_nodes_cannot_talk():
    _, hist = simulate(_two_radars(comm_range=5000.0), 0, record=True)
    assert not any(h["comm"].any() for h in hist)


def test_decentralized_is_reproducible_and_streams_are_separate():
    a, b = run_once(_two_radars(dropout=0.3), 1), run_once(_two_radars(dropout=0.3), 1)
    assert a == b
    # dropout only changes the comm stream; without fusion the local tracking is unchanged
    no_fusion = run_once(_two_radars(dropout=0.3, fusion="none"), 1)
    assert run_once(_two_radars(dropout=0.0, fusion="none"), 1) == no_fusion


def test_decentralized_needs_platforms():
    with pytest.raises(ValueError):
        run_once(Config(decentralized=DecentralizedConfig()), 0)


def test_drone_nodes_run_in_closed_loop():
    cfg = replace(load_config("configs/drones.toml"), n_steps=40)
    m = run_once(replace(cfg, decentralized=DecentralizedConfig()), 0)
    assert np.isfinite(m["ospa"]) and m["min_separation"] > 50.0


def test_fusion_gives_blind_drone_nodes_a_picture():
    """Drone nodes carry only one-beam radars: alone they never get a track."""
    cfg = replace(load_config("configs/drones.toml"), n_steps=60)
    _, alone = simulate(replace(cfg, decentralized=DecentralizedConfig(fusion="none")), 0, True)
    _, fused = simulate(replace(cfg, decentralized=DecentralizedConfig()), 0, True)
    assert all(len(h["node_tracks"][1]) == 0 for h in alone)  # uav0 alone: blind
    assert sum(len(h["node_tracks"][1]) for h in fused) > 50  # with CI: tracks handed over


def test_global_ids_agree_across_nodes():
    _, hist = simulate(_two_radars(), 0, record=True)
    after_warmup = [h for h in hist[15:] if h["node_tracks"][0]]
    same = [set(h["node_tracks"][0]) == set(h["node_tracks"][1]) for h in after_warmup]
    assert len(after_warmup) > 20 and np.mean(same) > 0.8  # same targets, same global ids


@pytest.mark.parametrize("seed", [0, 1])
def test_naive_fusion_is_overconfident_in_the_loop(seed):
    ci = run_once(_two_radars(), seed)
    naive = run_once(_two_radars(fusion="naive"), seed)
    assert naive["nees"] > 2 * ci["nees"]


def test_dead_tracks_are_not_resurrected_by_neighbours():
    """Regression: two nodes kept re-importing each other's copy of a dead target's
    track (1.03 false tracks per step in this run before the fix; 0.193 with only the
    share_window guard disabled)."""
    ss = np.random.SeedSequence(1000).spawn(20)[10]
    fused = run_once(_two_radars(n_steps=100), ss)
    alone = run_once(_two_radars(n_steps=100, fusion="none"), ss)
    assert fused["false_tracks"] <= alone["false_tracks"] + 0.03  # 0.144 vs 0.129; no guard: 0.193


@pytest.mark.slow
def test_decentralized_full_comm_close_to_centralized():
    """Two radar nodes, full communication, CI: within 10 m OSPA of the centralized
    tracker (CI is conservative: +6.2 m in the T14c study), consistent, and clearly
    better than not fusing. Seeds 2000+ are not used by any reported study."""
    from swarmtrack.experiments.runner import run_many, summarize

    central = replace(_two_radars(n_steps=100), decentralized=None)
    ci, none = _two_radars(n_steps=100), _two_radars(n_steps=100, fusion="none")
    s = {
        name: summarize(run_many(c, 30, 2000, n_jobs=-3))
        for name, c in (("central", central), ("ci", ci), ("none", none))
    }
    gap = s["ci"]["ospa"][0] - s["central"]["ospa"][0]
    assert 0.0 < gap < 10.0, gap
    assert 4.5 < s["ci"]["nees"][0] < 7.5  # 6-D NEES about 6
    assert s["ci"]["ospa"][0] < s["none"]["ospa"][0]


def test_diagnostics_are_opt_in_and_consistent():
    cfg = _two_radars(comm_range=5000.0)  # 8 km apart: always isolated
    plain = run_once(cfg, 3)
    m = run_once(replace(cfg, diagnostics=True), 3)
    assert {k: m[k] for k in plain} == plain  # extra keys only; existing ones unchanged
    parts = m["ospa_loc"] + m["ospa_cut"] + m["ospa_miss"] + m["ospa_false"]
    assert np.isclose(parts, m["ospa"])
    assert np.isclose(m["ospa"], (m["ospa@a"] + m["ospa@b"]) / 2)
    assert m["ospa_best"] == min(m["ospa@a"], m["ospa@b"])
    assert m["isolated_frac"] == 1.0 and np.isnan(m["ospa_connected"])
    assert m["isolated_with_tracks"] > 0.5  # each radar still tracks on its own
    assert m["never_connected"] == 0.0 and np.isnan(m["tracks_never_connected"])  # no drones
    linked = run_once(replace(_two_radars(), diagnostics=True), 3)
    assert linked["isolated_frac"] == 0.0 and np.isnan(linked["ospa_isolated"])


def test_diagnostics_central_has_parts_only():
    m = run_once(Config(n_steps=40, diagnostics=True), 0)
    assert "ospa_miss" in m and "ospa_best" not in m
    assert np.isclose(m["ospa_loc"] + m["ospa_cut"] + m["ospa_miss"] + m["ospa_false"], m["ospa"])


def test_window_unit_scans_scales_by_the_node_scan_period():
    from swarmtrack.experiments.runner import _Node

    slow = _Node(0, [(SensorConfig(period=5),), (SensorConfig(period=2),)], None, None)
    assert slow.unit(DecentralizedConfig()) == 1
    assert slow.unit(DecentralizedConfig(window_unit="scans")) == 2  # fastest sensor
    with pytest.raises(ValueError):
        slow.unit(DecentralizedConfig(window_unit="seconds"))
    # every sensor scans each step here, so "scans" must equal "steps" exactly
    assert run_once(_two_radars(window_unit="scans"), 4) == run_once(_two_radars(), 4)


def test_window_unit_scans_changes_a_slow_radar_node():
    cfg = load_config("configs/drones.toml")
    steps = replace(cfg, n_steps=60, decentralized=DecentralizedConfig())
    scans = replace(steps, decentralized=DecentralizedConfig(window_unit="scans"))
    a, b = run_once(steps, 5), run_once(scans, 5)
    assert np.isfinite(b["ospa"]) and a != b
