import numpy as np
import pytest

from swarmtrack.decision.learned import label
from swarmtrack.decision.local import (
    joint_value,
    local_greedy,
    local_hungarian,
    local_instances,
    neighbourhoods,
)


def _G(seed, n=5, m=7):
    return np.random.default_rng(seed).uniform(0, 3, (n, m))


def test_neighbourhoods_include_self_and_respect_range():
    X = np.array([[0, 0, 0], [3, 0, 0], [7, 0, 0]], float)
    assert [list(N) for N in neighbourhoods(X, 4.0)] == [[0, 1], [0, 1, 2], [1, 2]]


def test_joint_value_counts_each_track_once():
    G = np.array([[2.0, 1.0], [3.0, 0.5]])
    assert joint_value(G, [0, 0]) == 3.0
    assert joint_value(G, [1, 0]) == 4.0
    assert joint_value(G, [-1, -1]) == 0.0


def test_full_information_local_hungarian_is_optimal():
    for seed in range(10):
        G = _G(seed)
        everyone = neighbourhoods(np.zeros((5, 3)), 1.0)
        y = label(G)
        assert joint_value(G, local_hungarian(G, everyone)) == pytest.approx(joint_value(G, y))


def test_isolated_slots_act_greedily():
    G = _G(3)
    alone = neighbourhoods(np.arange(15.0).reshape(5, 3) * 100, 1.0)
    np.testing.assert_array_equal(local_hungarian(G, alone), local_greedy(G))


def test_local_instances_carry_global_labels():
    G, D = _G(4, 3, 4), np.ones((3, 4))
    X = np.array([[0, 0, 0], [3, 0, 0], [7, 0, 0]], float)
    inst = local_instances([(G, D, X)], 4.0)
    assert len(inst) == 3
    np.testing.assert_array_equal(inst[1][2], label(G))
    np.testing.assert_array_equal(inst[0][2], label(G)[[0, 1]])
