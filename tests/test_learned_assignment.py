import itertools

import numpy as np
import pytest

from swarmtrack.decision import learned as gnn

torch = pytest.importorskip("torch")


def _instance(n, m, seed=0):
    rng = np.random.default_rng(seed)
    G = rng.uniform(0, 3, (n, m)) * (rng.uniform(size=(n, m)) > 0.2)
    return G, rng.uniform(1000, 9000, (n, m))


def test_dataset_labels_are_optimal():
    """label() equals the brute-force best assignment (zero-gain pairs idle)."""
    for seed in range(20):
        G, _ = _instance(3, 4, seed)
        y = gnn.label(G)
        value = sum(G[i, j] for i, j in enumerate(y) if j >= 0)
        best = max(
            sum(G[i, j] for i, j in enumerate(p)) for p in itertools.permutations(range(4), 3)
        )
        assert value == pytest.approx(best)
        assert len({j for j in y if j >= 0}) == sum(y >= 0)
        assert all(G[i, j] > 0 for i, j in enumerate(y) if j >= 0)


def test_model_permutation_equivariant():
    torch.manual_seed(0)
    model = gnn.build_model()
    G, D = _instance(4, 7, 1)
    S = gnn.scores(model, G, D)
    rows, cols = np.random.default_rng(2).permutation(4), np.random.default_rng(3).permutation(7)
    S_perm = gnn.scores(model, G[rows][:, cols], D[rows][:, cols])
    np.testing.assert_allclose(S_perm[:, :7], S[rows][:, cols], atol=1e-5)
    np.testing.assert_allclose(S_perm[:, 7], S[rows, 7], atol=1e-5)


@pytest.mark.parametrize("method", ["hungarian", "greedy"])
def test_decode_is_valid_assignment(method):
    torch.manual_seed(0)
    model = gnn.build_model()
    for n, m in [(1, 1), (2, 5), (5, 2), (6, 6)]:
        G, D = _instance(n, m, n * 10 + m)
        pairs = gnn.decode(gnn.scores(model, G, D), G, method)
        assert len({i for i, _ in pairs}) == len(pairs) == len({j for _, j in pairs})
        assert all(G[i, j] > 0 for i, j in pairs)


@pytest.mark.slow
def test_training_reduces_loss_and_learns_easy_cases():
    """A few epochs on random instances; the model then solves most of them."""
    data = [_instance(2, 4, s) for s in range(150)]
    model = gnn.build_model()
    losses = gnn.train(model, data, epochs=8, seed=0)
    assert losses[-1] < 0.5 * losses[0]
    model.eval()
    hits = sum(
        sorted((i, j) for i, j in enumerate(gnn.label(G)) if j >= 0)
        == gnn.decode(gnn.scores(model, G, D), G)
        for G, D in data[:50]
    )
    assert hits >= 35


def test_record_instances_from_the_simulator():
    from dataclasses import replace

    from swarmtrack.experiments.runner import Config
    from swarmtrack.experiments.scenarios import swarm

    inst = gnn.record_instances(replace(swarm(Config(), 2, 3, "central"), n_steps=40), 0)
    assert inst and all(G.shape == D.shape and G.shape[0] == 2 for G, D in inst)


def test_learned_policy_in_the_closed_loop(tmp_path):
    from dataclasses import replace

    from swarmtrack.experiments.closed_loop import run_closed_loop
    from swarmtrack.experiments.runner import Config, run_once
    from swarmtrack.experiments.scenarios import swarm

    torch.manual_seed(0)
    model = gnn.build_model()
    gnn.train(model, [_instance(2, 4, s) for s in range(20)], epochs=1)
    path = tmp_path / "model.pt"
    gnn.save(model, path)
    cfg = replace(
        swarm(Config(), 2, 3, "central"), n_steps=40, policy="learned", learned_model=str(path)
    )
    out = run_closed_loop(cfg, 0)
    assert np.isfinite(out["metrics"]["ospa"]) and len(out["history"]) == cfg.n_steps + 1
    assert run_once(cfg, 0) == out["metrics"]  # deterministic
    with pytest.raises(ValueError):
        run_once(replace(cfg, learned_model=None), 0)
