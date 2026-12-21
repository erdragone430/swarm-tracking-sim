import math

import numpy as np

from swarmtrack.metrics.consistency import nees
from swarmtrack.metrics.tracking_metrics import confirmation_delay, false_tracks


def test_false_tracks_metric():
    # step 0: 2 confirmed, 1 matched -> 1 false; step 1: 3 confirmed, 1 matched -> 2 false
    assert false_tracks([2, 3], [{0: 5}, {0: 5}]) == 1.5
    assert math.isnan(false_tracks([], []))


def test_confirmation_delay():
    alive = [set(), {0}, {0, 1}, {0, 1}, {0, 1}, {1}]
    matches = [{}, {}, {}, {0: 7}, {0: 7}, {}]
    d = confirmation_delay(alive, matches)
    assert d[0] == 2  # alive from step 1, first matched at step 3
    assert math.isnan(d[1])  # alive from step 2, never matched


def test_track_nees_matches_formula():
    rng = np.random.default_rng(0)
    A = rng.standard_normal((6, 6))
    P = A @ A.T + 6 * np.eye(6)
    x, xt = rng.standard_normal(6), rng.standard_normal(6)
    e = xt - x
    assert math.isclose(nees(xt, x, P), e @ np.linalg.inv(P) @ e, rel_tol=1e-10)
