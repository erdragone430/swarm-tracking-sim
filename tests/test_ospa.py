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


def test_ospa_parts_sum_to_ospa_and_name_the_error():
    from swarmtrack.metrics.ospa import ospa_parts

    rng = np.random.default_rng(0)
    for m, n in [(3, 3), (4, 2), (2, 5), (0, 3), (3, 0), (0, 0)]:
        X, Y = rng.uniform(0, 300, (m, 3)), rng.uniform(0, 300, (n, 3))
        total, parts = ospa_parts(X, Y, c=100.0)
        assert total == ospa(X, Y, c=100.0)
        assert np.isclose(sum(parts.values()), total)
    X = np.zeros((2, 3))
    Y = np.array([[3.0, 4.0, 0.0], [500.0, 0.0, 0.0], [0.0, 0.0, 10.0]])
    _, parts = ospa_parts(X, Y, c=100.0)  # one 5 m pair, one far pair, one extra track
    # Hungarian pairs (0,0)-(3,4,0): 5 and the other zero point with (0,0,10): 10
    assert np.isclose(parts["loc"], 15.0 / 3) and parts["cut"] == 0.0
    assert np.isclose(parts["false"], 100.0 / 3) and parts["miss"] == 0.0
    _, parts = ospa_parts(np.zeros((1, 3)), np.array([[500.0, 0, 0]]), c=100.0)
    assert parts == {"loc": 0.0, "cut": 100.0, "miss": 0.0, "false": 0.0}
    _, parts = ospa_parts(np.zeros((3, 3)), np.zeros((1, 3)), c=100.0)
    assert np.isclose(parts["miss"], 200.0 / 3)
