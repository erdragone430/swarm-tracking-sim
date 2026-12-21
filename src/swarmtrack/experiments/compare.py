"""Paired Monte Carlo comparison of two configurations on common random numbers."""

import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm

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


def bonferroni_z(n_comparisons, level=0.95):
    """Two-sided z for a family-wise ``level`` over ``n_comparisons`` (1.96 for one)."""
    return float(norm.ppf(1 - (1 - level) / 2 / n_comparisons))


def paired_study(cases, n_runs, seed, out_prefix, labels=("a", "b"), n_jobs=-3):
    """Run several paired comparisons, save every run, and print b - a with CIs.

    cases: {name: (cfg_a, cfg_b)}. Results go to ``<out_prefix>_<name>_<label>.{csv,json}``;
    the JSON of side b holds the paired differences. The 95% CI is also reported
    Bonferroni-corrected over (number of cases x number of metrics) comparisons.
    Returns {name: diff}.
    """
    from swarmtrack.experiments.results import save_results  # avoid an import cycle

    out, n_comp = {}, None
    for name, (cfg_a, cfg_b) in cases.items():
        runs_a, runs_b, diff = paired(cfg_a, cfg_b, n_runs, seed, n_jobs)
        n_comp = n_comp or len(cases) * len(diff)
        z = bonferroni_z(n_comp)
        diff_json = {
            k: {"mean": m, "ci95": c, "ci95_bonferroni": c * z / 1.96, "n": n}
            for k, (m, c, n) in diff.items()
        }
        la, lb = labels
        save_results(f"{out_prefix}_{name}_{la}", runs_a, cfg_a, seed)
        save_results(
            f"{out_prefix}_{name}_{lb}",
            runs_b,
            cfg_b,
            seed,
            extra={f"paired_diff_{lb}_minus_{la}": diff_json, "n_comparisons": n_comp},
        )
        print(f"{name}: {lb} - {la}, {n_runs} paired runs, seed {seed}", flush=True)
        for key, d in diff_json.items():
            flag = "*" if abs(d["mean"]) > d["ci95_bonferroni"] else " "
            print(
                f"  {key:20s} {d['mean']:+8.3f} ± {d['ci95']:.3f} "
                f"(Bonferroni ± {d['ci95_bonferroni']:.3f}){flag} n={d['n']}",
                flush=True,
            )
        out[name] = diff
    print(f"* = Bonferroni-corrected 95% CI excludes 0 ({n_comp} comparisons).")
    print("RMSE counts only truth-track pairs matched within 100 m.")
    return out


def multi_study(
    configs, pairs, n_runs, seed, out_prefix, n_jobs=-3, metrics=None, n_comparisons=None
):
    """Run each named config once on the same seeds, then compare the listed pairs.

    configs: {name: cfg}; pairs: [(a, b), ...] reported as b - a. Every config's runs are
    saved to ``<out_prefix>_<name>.{csv,json}``; the paired differences (plain and
    Bonferroni over len(pairs) x number of metrics) go to ``<out_prefix>_pairs.json``.
    ``metrics`` limits what is printed (all are saved). ``n_comparisons`` overrides the
    Bonferroni count, e.g. when several studies form one family. Returns {(a, b): diff}.
    """
    import json

    from swarmtrack.experiments.results import git_revision, save_results

    runs = {}
    for name, cfg in configs.items():
        runs[name] = run_many(cfg, n_runs, seed, n_jobs)
        save_results(f"{out_prefix}_{name}", runs[name], cfg, seed)
    n_metrics = len(next(iter(runs.values()))[0])
    n_cmp = n_comparisons or len(pairs) * n_metrics
    z = bonferroni_z(n_cmp)
    out, table = {}, []
    for a, b in pairs:
        diff = paired_diff(runs[a], runs[b])
        out[(a, b)] = diff
        print(f"{b} - {a}  ({n_runs} paired runs, seed {seed})", flush=True)
        for key, (m, c, n) in diff.items():
            table.append(
                {
                    "a": a,
                    "b": b,
                    "metric": key,
                    "mean": m,
                    "ci95": c,
                    "ci95_bonferroni": c * z / 1.96,
                    "n": n,
                }
            )
            if metrics is None or key in metrics:
                flag = "*" if abs(m) > c * z / 1.96 else " "
                print(
                    f"  {key:20s} {m:+8.3f} ± {c:.3f} (Bonferroni ± {c * z / 1.96:.3f}){flag}",
                    flush=True,
                )
    meta = {
        "command": " ".join([Path(sys.executable).name, *sys.argv]),
        "git": git_revision(),
        "seed": seed,
        "n_runs": n_runs,
        "configs": list(configs),
        "n_comparisons": n_cmp,
        "pairs": table,
    }
    with open(f"{out_prefix}_pairs.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"* = Bonferroni-corrected 95% CI excludes 0 ({n_cmp} comparisons).")
    print("RMSE counts only truth-track pairs matched within 100 m.")
    return out
