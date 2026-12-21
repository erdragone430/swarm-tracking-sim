import numpy as np

from swarmtrack.swarm.comm import comm_graph, neighbours


def test_comm_graph_range():
    P = [(0, 0, 0), (900, 0, 0), (2000, 0, 0), (0, 0, 1000)]
    rng = np.random.default_rng(0)
    A = comm_graph(P, 1000.0, 0.0, rng)
    assert A.dtype == bool and np.array_equal(A, A.T) and not A.diagonal().any()
    assert A[0, 1] and A[0, 3]  # 900 m and 1000 m (inclusive)
    assert not A[0, 2] and not A[1, 2] and not A[2, 3]  # 2000 m, 1100 m, 2236 m
    full = comm_graph(P, np.inf, 0.0, rng)
    assert np.array_equal(full, ~np.eye(4, dtype=bool))  # range inf, no dropout: complete
    assert neighbours(full, 2) == [0, 1, 3]


def test_dropout_rate():
    rng = np.random.default_rng(1)
    n, p, steps = 6, 0.3, 4000
    up = [comm_graph(np.zeros((n, 3)), np.inf, p, rng)[np.triu_indices(n, 1)] for _ in range(steps)]
    up = np.array(up, float)
    dropped = 1 - up.mean()
    ci = 1.96 * np.sqrt(p * (1 - p) / up.size)
    assert abs(dropped - p) <= ci, (dropped, ci)
    for j in range(up.shape[1]):  # every link drops at about the same rate
        assert abs(1 - up[:, j].mean() - p) < 4 * np.sqrt(p * (1 - p) / steps)
