import numpy as np

from swarmtrack.metrics.matching import match_truth_to_tracks


def test_matching_basic():
    truth = {0: np.array([0.0, 0, 0]), 1: np.array([1000.0, 0, 0])}
    tracks = {7: np.array([10.0, 0, 0]), 8: np.array([5000.0, 0, 0])}
    assert match_truth_to_tracks(truth, tracks, d_max=100.0) == {0: 7}


def test_empty_inputs():
    assert match_truth_to_tracks({}, {7: np.zeros(3)}) == {}
    assert match_truth_to_tracks({0: np.zeros(3)}, {}) == {}


def test_fast_matching_equals_loop():
    rng = np.random.default_rng(0)
    for _ in range(20):
        truth = {i: rng.normal(0, 200, 3) for i in range(30)}
        tracks = {100 + j: rng.normal(0, 200, 3) for j in range(25)}
        assert match_truth_to_tracks(truth, tracks, fast=True) == match_truth_to_tracks(
            truth, tracks
        )
