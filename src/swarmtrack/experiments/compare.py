"""Paired Monte Carlo comparison of two configurations on common random numbers."""

import numpy as np

from swarmtrack.experiments.runner import mean_ci, run_many


def paired_diff(runs_a, runs_b):
    """Per-metric ``(mean, ci, n)`` of the paired differences ``b - a``.

    ``runs_a[i]`` and ``runs_b[i]`` must come from the same seed. A pair where either
    side is NaN is dropped (``n`` counts the pairs that remain).
    """
    if len(runs_a) != len(runs_b):
        raise ValueError("runs_a and runs_b must have the same length (one pair per seed)")
    return {
        key: mean_ci(np.array([b[key] for b in runs_b]) - np.array([a[key] for a in runs_a]))
        for key in runs_a[0]
    }


def paired(cfg_a, cfg_b, n_runs, seed=0, n_jobs=1):
    """Run both configurations on the same seeds and compare them.

    Returns ``(runs_a, runs_b, diff)`` where ``diff`` is ``paired_diff(runs_a, runs_b)``,
    i.e. positive values mean the metric is larger for ``cfg_b``.
    """
    runs_a = run_many(cfg_a, n_runs, seed, n_jobs)
    runs_b = run_many(cfg_b, n_runs, seed, n_jobs)
    return runs_a, runs_b, paired_diff(runs_a, runs_b)
