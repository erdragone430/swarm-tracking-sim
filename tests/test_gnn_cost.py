import numpy as np
import pytest

from swarmtrack.estimation.ekf import ExtendedKalmanFilter
from swarmtrack.estimation.models import cv_F, cv_Q
from swarmtrack.experiments.runner import Config, run_once
from swarmtrack.sensing.radar_sensor import RadarSensor
from swarmtrack.tracking.track import Track
from swarmtrack.tracking.tracker import Tracker

SENSOR = RadarSensor(20.0, 0.005, 0.005)
X = np.array([4000.0, 3000.0, 1500.0, 60.0, 40.0, 0.0])


def _tracker(gnn_cost, tracks):
    tr = Tracker(
        SENSOR,
        cv_F(1.0),
        cv_Q(1.0, 0.5),
        ExtendedKalmanFilter,
        gamma=11.34,
        P0=np.eye(6),
        gnn_cost=gnn_cost,
    )
    tr.tracks = tracks
    tr.next_id = len(tracks)
    return tr


def test_nll_cost_prefers_confident_track():
    # Both tracks predict the same point; the measurement sits exactly there, so d2 = 0
    # for both and only ln|S| separates them: NLL must pick the low-uncertainty track.
    big = Track(0, ExtendedKalmanFilter(X, np.diag([200.0**2] * 3 + [50.0**2] * 3)))
    small = Track(1, ExtendedKalmanFilter(X, np.diag([10.0**2] * 3 + [5.0**2] * 3)))
    tr = _tracker("nll", [big, small])
    z = SENSOR.h(cv_F(1.0) @ X)
    tr.step(np.array([z]))
    assert small.hits == 2 and big.hits == 1


def test_nll_cost_equals_d2_when_S_equal():
    P = np.diag([30.0**2] * 3 + [10.0**2] * 3)
    X2 = X + np.array([150.0, -100.0, 0, 0, 0, 0])
    rng = np.random.default_rng(0)
    Z = np.array([SENSOR.measure(cv_F(1.0) @ x, rng) for x in (X2, X)])
    hits = {}
    for cost in ("d2", "nll"):
        a, b = Track(0, ExtendedKalmanFilter(X, P)), Track(1, ExtendedKalmanFilter(X2, P))
        _tracker(cost, [a, b]).step(Z)
        hits[cost] = (a.hits, b.hits, a.kf.x.copy())
    assert hits["d2"][:2] == hits["nll"][:2] == (2, 2)
    np.testing.assert_array_equal(hits["d2"][2], hits["nll"][2])


def test_unknown_gnn_cost_raises():
    with pytest.raises(ValueError, match="gnn_cost"):
        _tracker("l1", [])


def test_run_once_nll_end_to_end():
    r = run_once(Config(n_steps=40, gnn_cost="nll"), 0)
    assert np.isfinite(r["ospa"]) and r["continuity"] > 0.5
