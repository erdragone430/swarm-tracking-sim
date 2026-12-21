"""Parameter sweeps on common random numbers, with a tidy summary table."""

import csv
import itertools
from dataclasses import replace
from pathlib import Path

from swarmtrack.experiments.compare import bonferroni_z, paired_diff
from swarmtrack.experiments.runner import mean_ci, run_many


def sweep(base_cfg, grid, n_runs, seed=0, n_jobs=-3, build=None):
    """Run every combination of ``grid`` ({field: [values]}) on the same seeds.

    Every cell uses runs ``SeedSequence(seed).spawn(n_runs)``, so any two cells can be
    compared with paired differences. ``build(base_cfg, **params) -> Config`` turns a
    cell into a config (default: ``dataclasses.replace``, so keys are Config fields).
    Returns a list of ``(params, runs)``.
    """
    build = build or replace
    keys = list(grid)
    cells = []
    for values in itertools.product(*grid.values()):
        params = dict(zip(keys, values, strict=True))
        cells.append((params, run_many(build(base_cfg, **params), n_runs, seed, n_jobs)))
    return cells


def sweep_table(cells, reference=None, n_comparisons=None):
    """Tidy rows: one per (cell, metric) with mean, 95% CI and n.

    If ``reference`` (a params dict equal to one cell's) is given, each row also has the
    paired difference cell - reference (``diff``, ``diff_ci``) and a Bonferroni-corrected
    CI (``diff_ci_bonf``) over ``n_comparisons`` (default: other cells x metrics).
    Sweeps are exploratory: claim "A beats B" only when ``diff_ci_bonf`` excludes 0.
    """
    ref_runs = None
    if reference is not None:
        ref_runs = next(runs for params, runs in cells if params == reference)
        n_metrics = len(ref_runs[0])
        n_comparisons = n_comparisons or (len(cells) - 1) * n_metrics
        z = bonferroni_z(n_comparisons)
    rows = []
    for params, runs in cells:
        diff = paired_diff(ref_runs, runs) if ref_runs is not None else {}
        for metric in runs[0]:
            mean, ci, n = mean_ci([r[metric] for r in runs])
            row = {**params, "metric": metric, "mean": mean, "ci": ci, "n": n}
            if diff:
                d, dci, dn = diff[metric]
                row |= {"diff": d, "diff_ci": dci, "diff_ci_bonf": dci * z / 1.96, "n_pairs": dn}
            rows.append(row)
    return rows


def save_table(rows, path):
    """Write tidy rows to CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path
