import numpy as np


def make_rng(seed):
    """Single reproducible generator."""
    return np.random.default_rng(seed)


def spawn_rngs(seed, n):
    """n independent generators spawned from one seed via SeedSequence."""
    children = np.random.SeedSequence(seed).spawn(n)
    return [np.random.default_rng(c) for c in children]
