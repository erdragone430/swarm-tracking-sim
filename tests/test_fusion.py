import numpy as np
import pytest

from swarmtrack.swarm.fusion import GlobalIds, ci_fuse, naive_fuse, t2ta


def _spd(rng, n, scale=1.0):
    A = rng.normal(size=(n, n))
    return scale * (A @ A.T + 0.5 * np.eye(n))


@pytest.mark.parametrize("criterion", ["det", "trace"])
def test_ci_omega_optimal(criterion):
    rng = np.random.default_rng(0)
    for _ in range(10):
        A, B = _spd(rng, 4), _spd(rng, 4, 3.0)
        a, b = rng.normal(size=4), rng.normal(size=4)
        _, P, w = ci_fuse(a, A, b, B, criterion)
        f = (lambda M: np.linalg.slogdet(M)[1]) if criterion == "det" else np.trace
        grid = [
            f(np.linalg.inv(v * np.linalg.inv(A) + (1 - v) * np.linalg.inv(B)))
            for v in np.linspace(0, 1, 2001)
        ]
        assert f(P) <= min(grid) + 1e-6
        assert 0.0 <= w <= 1.0


def test_ci_edge_cases():
    A = np.eye(2)
    x, P, w = ci_fuse(np.zeros(2), A, np.ones(2), 100 * A)  # B much worse: take A
    assert w == pytest.approx(1.0, abs=1e-3)
    np.testing.assert_allclose(P, A, atol=1e-3)


def _correlated_pairs(rng, n_trials, rho):
    """Two estimates of x = 0 whose errors share a common part (correlation rho)."""
    n = 3
    A = np.diag([4.0, 1.0, 2.0])
    B = np.diag([1.0, 3.0, 2.0])
    LA, LB = np.linalg.cholesky(A), np.linalg.cholesky(B)
    for _ in range(n_trials):
        common, ea, eb = rng.standard_normal((3, n))
        a = LA @ (np.sqrt(rho) * common + np.sqrt(1 - rho) * ea)
        b = LB @ (np.sqrt(rho) * common + np.sqrt(1 - rho) * eb)
        yield a, A, b, B


def _mean_nees(fuse, pairs):
    vals = []
    for a, A, b, B in pairs:
        x, P = fuse(a, A, b, B)[:2]
        vals.append(x @ np.linalg.solve(P, x))
    return np.mean(vals), 1.96 * np.std(vals, ddof=1) / np.sqrt(len(vals))


@pytest.mark.parametrize("rho", [0.0, 0.5, 0.9])
def test_ci_consistent_with_unknown_correlation(rho):
    m, ci = _mean_nees(ci_fuse, _correlated_pairs(np.random.default_rng(1), 1500, rho))
    assert m - ci <= 3.0  # NEES <= dim on average (CI's P bounds the true error)


def test_naive_fusion_overconfident():
    m, ci = _mean_nees(naive_fuse, _correlated_pairs(np.random.default_rng(2), 1500, 0.9))
    assert m - ci > 3.0 * 1.5  # clearly above dim = 3: double counting
    m0, ci0 = _mean_nees(naive_fuse, _correlated_pairs(np.random.default_rng(3), 1500, 0.0))
    assert abs(m0 - 3.0) <= ci0 + 0.1  # but exact when the errors really are independent


def test_t2ta_matches_same_target():
    rng = np.random.default_rng(4)
    truth = [np.array([1000.0 * i, 500.0, 1000, 60, 40, 0]) for i in range(5)]
    P = np.diag([400.0] * 3 + [25.0] * 3)
    L = np.linalg.cholesky(P)
    local = [(10 + i, x + L @ rng.standard_normal(6), P) for i, x in enumerate(truth)]
    order = [3, 0, 4, 1]  # the neighbour tracks 4 of the 5 targets, under its own ids
    received = {100 + i: (truth[i] + L @ rng.standard_normal(6), P) for i in order}
    received[999] = (np.array([0.0, -9000, 1000, 0, 0, 0]), P)  # a target we do not have
    pairs, unmatched = t2ta(received, local)
    assert sorted(pairs) == sorted((100 + i, 10 + i) for i in order)
    assert unmatched == [999]


def test_global_ids_merge_and_stay_stable():
    g = GlobalIds()
    a, b, c = ("n0", 1), ("n1", 7), ("n2", 3)
    ga, gb, gc = g.of(a), g.of(b), g.of(c)
    assert len({ga, gb, gc}) == 3
    g.link(b, c)
    assert g.of(b) == g.of(c) == min(gb, gc)
    g.link(a, c)
    assert g.of(a) == g.of(b) == g.of(c) == ga
