"""Evidence sharing between nodes: look outcomes and unconfirmed tracks (review item 3)."""

from dataclasses import replace

import numpy as np
import pytest

from swarmtrack.estimation.ekf import ExtendedKalmanFilter
from swarmtrack.estimation.models import cv_F, cv_Q
from swarmtrack.experiments.config_io import load_config
from swarmtrack.experiments.runner import DecentralizedConfig, run_once, simulate
from swarmtrack.swarm.evidence import Evidence, Look
from swarmtrack.tracking.tracker import Tracker

X = np.array([4000.0, 3000.0, 1500.0, 50.0, 0.0, 0.0])
P = np.diag([400.0] * 3 + [100.0] * 3)


def _node(index=0, pd=0.9, tentative=True):
    tracker = Tracker(None, cv_F(1.0), cv_Q(1.0, 0.5), ExtendedKalmanFilter, None, np.eye(6))
    return Evidence(index, tracker, pd, looks=True, tentative=tentative)


def _add(ev, status="confirmed", hits=3):
    t = ev.tracker.import_track(X.copy(), P.copy())
    t.imported, t.status, t.hits = False, status, hits
    t.seen_hits, t.since_hit = hits, 0
    return t


def _look(step, hit, node=1, pd=0.9, x=X):
    return Look(node, "beam", step, hit, pd, x, P)


def test_each_look_counts_once():
    ev = _node()
    t = _add(ev)
    ev.apply_looks([_look(1, False)], 1)
    ev.apply_looks([_look(1, False)], 2)  # the same look again
    assert t.misses == pytest.approx(1.0)
    ev.apply_looks([_look(2, True)], 2)
    assert (t.hits, t.misses) == (4, 0)
    ev.apply_looks([_look(2, True)], 3)
    assert t.hits == 4 and t.seen_hits == 4  # a remote hit never looks like an own one


def test_a_look_seen_through_both_messages_counts_once():
    ev = _node()
    t = _add(ev, "tentative", hits=1)
    ev.apply_looks([_look(5, True)], 5)
    ev.apply_tentative(1, {7: (X, P, frozenset({(1, "beam", 5)}))})
    assert t.hits == 2 and t.status == "tentative"
    ev.apply_tentative(1, {7: (X, P, frozenset({(1, "beam", 5), (1, "beam", 6)}))})
    assert t.hits == 3 and t.status == "confirmed"  # n_confirm = 3 distinct looks


def test_remote_misses_delete_a_track_and_are_weighted_by_pd():
    ev = _node()
    _add(ev)
    for k in range(4):
        ev.apply_looks([_look(k, False)], k)
    assert len(ev.tracker.tracks) == 1
    ev.apply_looks([_look(4, False, x=X + 5000.0)], 4)  # a look somewhere else
    assert len(ev.tracker.tracks) == 1
    ev.apply_looks([_look(4, False)], 4)  # fifth miss (max_miss_confirmed)
    assert ev.tracker.tracks == []
    t = _add(ev)
    ev.apply_looks([_look(9, False, pd=0.5)], 9)
    assert t.misses == pytest.approx(np.log(0.5) / np.log(0.1))


def test_refuted_tracks_come_back_only_with_a_new_hit():
    ev = _node()
    ids = frozenset({(1, "radar", 0), (1, "radar", 5)})
    [(_, lid)] = ev.apply_tentative(1, {7: (X, P, ids)})
    t = ev.tracker.tracks[0]
    assert (t.id, t.status, t.hits, t.imported) == (lid, "tentative", 2, True)
    ev.apply_looks([_look(6, False, node=2)], 6)
    ev.apply_looks([_look(6, False, node=3)], 6)  # second miss (max_miss_tentative)
    assert ev.tracker.tracks == []
    assert ev.apply_tentative(1, {7: (X, P, ids)}) == []
    assert len(ev.apply_tentative(1, {7: (X, P, ids | {(1, "radar", 10)})})) == 1


def test_unconfirmed_tracks_never_move_a_confirmed_one():
    ev = _node()
    t = _add(ev)
    ev.apply_tentative(1, {7: (X + 5.0, P, frozenset({(1, "beam", 5)}))})
    np.testing.assert_array_equal(t.kf.x, X)
    assert len(ev.tracker.tracks) == 1


def test_only_own_looks_are_sent():
    ev = _node()
    ids = frozenset({(1, "radar", 0), (1, "radar", 5)})
    ev.apply_tentative(1, {7: (X, P, ids)})
    assert ev.tentative_picture(3) == {}  # imported, no own hit: not forwarded
    t = ev.tracker.tracks[0]
    before = ev.before_scan()
    t.hits += 1  # an own hit
    ev.after_scan(before, "beam", 0.9, 1, 6)
    t.since_hit = 0
    (_, _, sent), *_ = ev.tentative_picture(3).values()
    assert sent == {(0, "beam", 6)}  # the neighbour's own looks are not relayed back
    assert [look.id for look in ev.outbox] == [(0, "beam", 6)]


def test_looks_at_unconfirmed_tracks_need_the_second_flag():
    ev = _node(tentative=False)
    t = _add(ev, "tentative", hits=1)
    before = ev.before_scan()
    t.misses += 1
    ev.after_scan(before, "beam", 0.9, 1, 6)
    assert ev.outbox == []


def _drones(n_steps=100, **flags):
    cfg = load_config("configs/drones.toml")
    return replace(
        cfg, n_steps=n_steps, diagnostics=True, decentralized=DecentralizedConfig(**flags)
    )


def test_flags_in_the_loop():
    runs = {
        (a, b): run_once(_drones(share_looks=a, share_tentative=b), 7)
        for a in (False, True)
        for b in (False, True)
    }
    assert all(np.isfinite(m["ospa"]) for m in runs.values())
    assert len({m["ospa"] for m in runs.values()}) == 4  # each flag acts on its own
    assert all(0 <= m["beams_clutter"] + m["beams_idle"] <= 1 for m in runs.values())
    again = run_once(_drones(share_looks=True, share_tentative=True), 7)
    np.testing.assert_equal(again, runs[(True, True)])  # deterministic (NaN-safe)
    # targets appear earlier when beams may confirm them
    assert runs[(False, True)]["confirmation_delay"] < runs[(False, False)]["confirmation_delay"]


def test_isolated_nodes_are_unaffected_by_the_flags():
    alone = _drones(n_steps=40, comm_range=1.0)
    both = _drones(n_steps=40, comm_range=1.0, share_looks=True, share_tentative=True)
    np.testing.assert_equal(run_once(both, 3), run_once(alone, 3))


def test_sharing_needs_fusion():
    with pytest.raises(ValueError):
        simulate(_drones(fusion="none", share_looks=True), 0)


def test_the_reacceptance_rule_can_be_switched_off():
    ids = frozenset({(1, "radar", 0), (1, "radar", 5)})
    for rule, taken_back in ((True, 0), (False, 1)):
        ev = _node()
        ev.reaccept_needs_hit = rule
        ev.apply_tentative(1, {7: (X, P, ids)})
        for node in (2, 3):  # two misses drop an unconfirmed track
            ev.apply_looks([_look(6, False, node=node)], 6)
        assert ev.tracker.tracks == []
        assert len(ev.apply_tentative(1, {7: (X, P, ids)})) == taken_back
    flags = {"share_looks": True, "share_tentative": True}
    on, off = (run_once(_drones(reaccept_needs_hit=r, **flags), 7) for r in (True, False))
    assert on["ospa"] != off["ospa"]  # the switch reaches the loop
