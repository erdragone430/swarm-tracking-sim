import numpy as np

from swarmtrack.association.gnn import associate


def test_global_beats_greedy():
    d2 = np.array([[1.0, 2.0],
                   [2.0, 10.0]])
    mask = np.ones_like(d2, dtype=bool)
    pairs, free_t, free_m = associate(d2, mask)
    assert sorted((int(i), int(j)) for i, j in pairs) == [(0, 1), (1, 0)]
    assert free_t == [] and free_m == []


def test_gated_out_pairs_are_dropped():
    d2 = np.array([[1.0, 50.0],
                   [60.0, 70.0]])
    mask = d2 < 11.34
    pairs, free_t, free_m = associate(d2, mask)
    assert [(int(i), int(j)) for i, j in pairs] == [(0, 0)]
    assert free_t == [1]
    assert free_m == [1]


def test_more_measurements_than_tracks():
    d2 = np.array([[1.0, 2.0, 30.0]])
    mask = d2 < 11.34
    pairs, free_t, free_m = associate(d2, mask)
    assert [(int(i), int(j)) for i, j in pairs] == [(0, 0)]
    assert free_m == [1, 2]
