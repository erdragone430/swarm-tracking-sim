import zlib

import numpy as np


def make_rng(seed):
    """Single reproducible generator."""
    return np.random.default_rng(seed)


def spawn_rngs(seed, n):
    """n independent generators spawned from one seed via SeedSequence."""
    children = np.random.SeedSequence(seed).spawn(n)
    return [np.random.default_rng(c) for c in children]


def named_stream(ss: np.random.SeedSequence, name: str) -> np.random.Generator:
    """Generator for the sub-stream ``name`` of one run's SeedSequence ``ss``.

    The stream depends only on ``(ss, name)``, not on which other streams are used
    or in what order. Adding a sensor therefore leaves the truth and the other
    sensors' random draws bitwise unchanged (common random numbers).
    """
    # ponytail: crc32 name key; a collision between two names would merge their streams,
    # which is negligible at 2**32 keys. A registry of names would be the upgrade path.
    key = zlib.crc32(name.encode())
    return np.random.default_rng(np.random.SeedSequence(ss.entropy, spawn_key=(*ss.spawn_key, key)))
