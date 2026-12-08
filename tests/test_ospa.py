import numpy as np

from swarmtrack.metrics.ospa import ospa


def test_identical_sets_have_zero_distance():
    X = np.array([[0.0, 0, 0], [10, 0, 0]])
    assert ospa(X, X.copy()) == 0.0


def test_one_missing_point():
    X = np.array([[0.0, 0, 0]])
    Y = np.array([[0.0, 0, 0], [1000.0, 0, 0]])
    assert np.isclose(ospa(X, Y, c=100.0, p=1), 50.0)


def test_empty_sets():
    X = np.zeros((0, 3))
    Y = np.array([[1.0, 2, 3]])
    assert ospa(X, X) == 0.0
    assert ospa(X, Y, c=100.0) == 100.0
    assert ospa(Y, X, c=100.0) == 100.0


def test_symmetric():
    X = np.array([[0.0, 0, 0]])
    Y = np.array([[30.0, 0, 0], [500.0, 0, 0]])
    assert np.isclose(ospa(X, Y), ospa(Y, X))


def test_distance_is_capped():
    X = np.array([[0.0, 0, 0]])
    Y = np.array([[5000.0, 0, 0]])
    assert np.isclose(ospa(X, Y, c=100.0, p=1), 100.0)
