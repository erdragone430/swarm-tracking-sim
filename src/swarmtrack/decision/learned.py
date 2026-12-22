"""Learned beam assignment: a bipartite graph neural network imitating Hungarian (T16).

See docs/notes/gnn_assignment.md. PyTorch is optional (``uv sync --group ml``); it is
imported only by the functions that need it.

Instance: the (slots x tracks) gain matrix G of one scan step, plus the slot-to-track
distance D. Label: the Hungarian assignment on G (pairs with zero gain dropped).
Model: edge embeddings updated by row and column aggregation (mean and max), so it is
equivariant to permuting slots or tracks and runs on any size. Each slot scores every
track plus an "idle" option; decoding enforces one slot per track.

Feature sets: "v1" (the original model) and "v2", which replaces "gain / column max"
(constantly 1 with a single slot) by the gain's margin over the best other slot.
A saved model records its feature set; files without one are "v1".
"""

import numpy as np

from swarmtrack.decision.assignment import greedy, hungarian

N_FEATURES = 6


def label(G):
    """Hungarian assignment on G as a (n_slots,) array: track index or -1 (idle)."""
    y = -np.ones(G.shape[0], int)
    for i, j in hungarian(G):
        if G[i, j] > 0:
            y[i] = j
    return y


def column_margin(G):
    """G[i, j] minus the best gain of any *other* slot on track j (0 if there is none),
    so with a single slot it equals the gain."""
    if G.shape[0] < 2:
        return G.copy()
    s = np.sort(G, axis=0)
    return G - np.where(G >= s[-1], s[-2], s[-1])


def edge_features(G, D, features="v1"):
    """(n, m, N_FEATURES): gain, gain / row max, column feature, visible, distance
    [10 km], gain rank within the row (0 = best, 1 = worst). The column feature is
    gain / column max for "v1" and ``column_margin`` for "v2"."""
    n, m = G.shape
    row = G.max(axis=1, keepdims=True)
    col = G.max(axis=0, keepdims=True)
    if features == "v1":
        column = np.divide(G, col, out=np.zeros_like(G), where=col > 0)
    elif features == "v2":
        column = column_margin(G)
    else:
        raise ValueError(f"unknown feature set {features!r}")
    # tracks with a strictly larger gain in the row (ties share a rank: equivariant)
    rank = (G[:, None, :] > G[:, :, None]).sum(-1) / max(m - 1, 1)
    return np.stack(
        [
            G,
            np.divide(G, row, out=np.zeros_like(G), where=row > 0),
            column,
            (G > 0).astype(float),
            D / 10_000.0,
            rank,
        ],
        axis=-1,
    )


def distances(slots, tracks):
    """(n_slots, n_tracks) distance from each slot's sensor to each track [m]."""
    return np.array([[np.linalg.norm(t.kf.x[:3] - s.position) for t in tracks] for s in slots])


def record_instances(cfg, seed, positions=False):
    """Run one closed-loop simulation and return the (G, D) of every pointing decision,
    or (G, D, X) with the slots' sensor positions X (n_slots, 3) if ``positions``.

    ponytail: wraps Policy.gains for the duration of the call (worker-local under
    joblib); a recorder hook on Policy is the upgrade if this is ever needed online.
    """
    from swarmtrack.decision import policy as policy_mod
    from swarmtrack.experiments.runner import simulate

    out, original = [], policy_mod.Policy.gains

    def gains(self, slots, tracks):
        G = original(self, slots, tracks)
        X = np.array([s.position for s in slots])
        out.append((G, distances(slots, tracks), X) if positions else (G, distances(slots, tracks)))
        return G

    policy_mod.Policy.gains = gains
    try:
        simulate(cfg, seed)
    finally:
        policy_mod.Policy.gains = original
    return out


def make_dataset(cfgs, n_runs, seed, n_jobs=-3, positions=False):
    """Instances from ``n_runs`` runs of each config (run i uses child i of seed)."""
    from joblib import Parallel, delayed

    seeds = np.random.SeedSequence(seed).spawn(n_runs)
    jobs = [delayed(record_instances)(c, ss, positions) for c in cfgs for ss in seeds]
    return [inst for run in Parallel(n_jobs=n_jobs)(jobs) for inst in run]


def build_model(hidden=32, layers=3, features="v1", seed=0):
    """A fresh network. ``seed`` fixes the initial weights (torch's global random state is
    left untouched); with the ``seed`` of ``train`` it makes a training reproducible."""
    import torch
    from torch import nn

    def mlp(i, o):
        return nn.Sequential(nn.Linear(i, hidden), nn.ReLU(), nn.Linear(hidden, o))

    class AssignGNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = mlp(N_FEATURES, hidden)
            self.layers = nn.ModuleList(mlp(5 * hidden, hidden) for _ in range(layers))
            self.edge_out = nn.Linear(hidden, 1)
            self.idle_out = mlp(2 * hidden, 1)

        def forward(self, E):
            """E: (n, m, F) -> edge logits (n, m) and idle logits (n,)."""
            h = self.embed(E)
            for layer in self.layers:
                n, m, _ = h.shape
                agg = [
                    h.mean(1, keepdim=True).expand(n, m, -1),
                    h.amax(1, keepdim=True).expand(n, m, -1),
                    h.mean(0, keepdim=True).expand(n, m, -1),
                    h.amax(0, keepdim=True).expand(n, m, -1),
                ]
                h = h + layer(torch.cat([h, *agg], -1))
            idle = self.idle_out(torch.cat([h.mean(1), h.amax(1)], -1)).squeeze(-1)
            return self.edge_out(h).squeeze(-1), idle

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = AssignGNN()
    model.features = features
    return model


def scores(model, G, D):
    """(n, m + 1) numpy scores: tracks, then idle in the last column."""
    import torch

    with torch.no_grad():
        E = torch.as_tensor(edge_features(G, D, model.features), dtype=torch.float32)
        edge, idle = model(E)
    return torch.cat([edge, idle[:, None]], 1).numpy().astype(float)


def decode(S, G, method="hungarian"):
    """Valid assignment from scores S (n, m + 1): each slot gets a distinct track or
    stays idle; pairs with zero gain are dropped.

    hungarian: maximize the total score, with one private idle column per slot.
    greedy: take the best remaining (slot, option) score first.
    """
    n, m = G.shape
    idle = np.full((n, n), -1e9)
    np.fill_diagonal(idle, S[:, m])
    V = np.hstack([S[:, :m], idle])
    pairs = hungarian(V) if method == "hungarian" else greedy(V)
    return sorted((i, j) for i, j in pairs if j < m and G[i, j] > 0)


def train(model, instances, epochs=30, lr=3e-3, seed=0, log=None):
    """Supervised imitation: per-slot cross entropy over (tracks + idle) against the
    label: the Hungarian assignment of G, or y if an instance is (G, D, y) with y as
    from ``label``. Instances are shuffled with ``seed``; returns the loss per epoch."""
    import torch

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    data = []
    for inst in instances:
        G, D = inst[0], inst[1]
        if G.size:
            y = inst[2] if len(inst) > 2 else label(G)
            data.append(
                (
                    torch.as_tensor(edge_features(G, D, model.features), dtype=torch.float32),
                    torch.as_tensor(np.where(y < 0, G.shape[1], y)),
                )
            )
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    losses = []
    for epoch in range(epochs):
        total = 0.0
        for k in rng.permutation(len(data)):
            E, y = data[k]
            edge, idle = model(E)
            loss = torch.nn.functional.cross_entropy(torch.cat([edge, idle[:, None]], 1), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        sched.step()
        losses.append(total / len(data))
        if log:
            log(f"epoch {epoch + 1}: loss {losses[-1]:.4f}")
    return losses


def save(model, path):
    import torch

    state = model.state_dict()
    if model.features != "v1":  # v1 files stay plain state dicts, as before
        state["features"] = model.features
    torch.save(state, path)


def load(path, **kwargs):
    import torch

    torch.set_num_threads(1)  # inference is tiny; parallel runs use one process per core
    state = torch.load(path, weights_only=True)
    model = build_model(features=state.pop("features", "v1"), **kwargs)
    model.load_state_dict(state)
    model.eval()
    return model
