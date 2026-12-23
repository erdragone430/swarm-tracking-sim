"""Urban pursuit: what do coordination, line-of-sight planning and sharing add?

Studies (run i uses map seed = run seed = first seed + i; all cases of one map preset use the
same maps and targets, so differences are paired; tuning used seeds >= 1000 only):
  main     city and suburb, cameras of 360 and 90 deg, the four methods, 200 runs, seed 100;
           also the full method with the IMM tracker (360 deg).
  fewer    3 drones, 5 targets, city: targets split evenly against one target per drone.
           200 runs, seed 300.
  density  buildings on 0 to 24% of the ground, for 5/5, 3/5 and 7/5 drones/targets and the
           four methods. 40 runs per cell, seed 500.
  speed    all targets at 0.3 to 1.0 times the drones' top speed, city, four methods.
           40 runs per cell, seed 600.
  plot     the two sweep figures from the saved results.
A map that cannot be drawn is skipped, for every case, and reported, as are redrawn layouts.
Differences b - a; Bonferroni over all pairs x metrics of the study.

Usage: uv run python examples/urban_study.py main|fewer|density|speed|plot [n_runs] [seed] [n_jobs]
Writes docs/results/urban_<study>.{csv,json} (one CSV row per run) and docs/figures/urban_*.png.
"""

import csv
import json
import os
import sys
from dataclasses import asdict, replace

import numpy as np
from joblib import Memory, Parallel, delayed

from swarmtrack.estimation.imm import ImmConfig
from swarmtrack.experiments.compare import bonferroni_z, paired_diff
from swarmtrack.experiments.results import command_line, git_revision
from swarmtrack.experiments.runner import mean_ci
from swarmtrack.urban.citymap import PRESETS, generate
from swarmtrack.urban.pursuit import METHODS, PursuitConfig, simulate

STEPS = list(zip(METHODS, list(METHODS)[1:], strict=False))  # each method against the one before
IMM = ImmConfig(omegas=(0.6, -0.6), q_cv=3, q_ct=40)  # best of the tuning runs
DENSITIES = (0.0, 0.06, 0.12, 0.18, 0.24)
TEAMS = ((5, 5), (3, 5), (7, 5))  # drones, targets
RATIOS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
CITY = PRESETS["city"]
# Finished runs are kept in this folder, if given, so an interrupted study can go on.
# Use a new folder after any change to the code: old runs are not recognized as outdated.
fly = Memory(os.environ.get("URBAN_CACHE"), compress=True, verbose=0).cache(simulate)


def cases(study):
    """({case: config}, [(case a, case b)], metrics compared)."""
    configs, pairs, metrics = {}, [], ("seen",)
    if study == "main":
        metrics = ("seen", "follows", "swaps", "reacquire")
        for town in ("city", "suburb"):
            base = PursuitConfig(PRESETS[town])
            for fov in (360, 90):
                name = f"{town}_{fov}"
                configs |= {f"{name}_{m}": replace(base, method=m, fov=fov) for m in METHODS}
                pairs += [(f"{name}_{a}", f"{name}_{b}") for a, b in STEPS]
            configs[f"{town}_360_sharing_imm"] = replace(base, imm=IMM)
            pairs.append((f"{town}_360_sharing", f"{town}_360_sharing_imm"))
            pairs.append((f"{town}_360_sharing", f"{town}_90_sharing"))
    elif study == "fewer":
        metrics = ("seen", "seen_worst", "follows", "swaps")
        base = PursuitConfig(CITY, n_drones=3, n_targets=5)
        configs = {"even": base, "keep_one": replace(base, keep_one=True)}
        pairs = [("even", "keep_one")]
    elif study == "density":
        for n, m in TEAMS:
            for d in DENSITIES:
                base = PursuitConfig(replace(CITY, density=d), n, m)
                name = f"{n}v{m}_d{d:g}"
                configs |= {f"{name}_{q}": replace(base, method=q) for q in METHODS}
                pairs += [(f"{name}_{a}", f"{name}_{b}") for a, b in STEPS]
    else:
        for r in RATIOS:
            v = r * PursuitConfig.v_max
            base = PursuitConfig(CITY, target_speed=(v, v))
            configs |= {f"r{r:g}_{q}": replace(base, method=q) for q in METHODS}
            pairs += [(f"r{r:g}_{a}", f"r{r:g}_{b}") for a, b in STEPS]
    return configs, pairs, metrics


def draw(cfg, seed):
    try:
        return generate(cfg, seed)
    except ValueError:
        return None


def study(name, n_runs, seed, n_jobs):
    configs, pairs, metrics = cases(name)
    pool = Parallel(n_jobs=n_jobs, batch_size=1)
    # the first n_runs seeds whose map can be drawn with every map setting of the study
    towns = list(dict.fromkeys(c.map for c in configs.values()))
    tried = range(seed, seed + 2 * n_runs)
    drawn = pool(delayed(draw)(t, s) for t in towns for s in tried)
    maps = {t: drawn[i * len(tried) :][: len(tried)] for i, t in enumerate(towns)}
    good = [s for i, s in enumerate(tried) if all(maps[t][i] for t in towns)][:n_runs]
    last = good[-1] - seed + 1
    rejected = [
        {
            "map": asdict(t),
            "seeds_tried": last,
            "maps_impossible": sum(m is None for m in maps[t][:last]),
            "layouts_redrawn_density": sum(m.rejected[0] for m in maps[t][:last] if m),
            "layouts_redrawn_streets_cut": sum(m.rejected[1] for m in maps[t][:last] if m),
        }
        for t in towns
    ]
    jobs = [(c, s) for c in configs for s in good]
    results = pool(
        delayed(fly)(configs[c], seed=s, city=maps[configs[c].map][s - seed], light=True)
        for c, s in jobs
    )
    runs = {c: [] for c in configs}
    for (c, s), (m, _, _) in zip(jobs, results, strict=True):
        runs[c].append({"seed": s, **m})

    out = f"docs/results/urban_{name}"
    with open(f"{out}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, ["case", *runs[jobs[0][0]][0]])
        writer.writeheader()
        writer.writerows({"case": c, **r} for c, rs in runs.items() for r in rs)
    n_cmp = len(pairs) * len(metrics)
    z, means, table = bonferroni_z(n_cmp), {}, []
    for c, rs in runs.items():
        stats = {k: mean_ci([r[k] for r in rs]) for k in rs[0] if k != "seed"}
        means[c] = {k: {"mean": a, "ci95": b, "n": n} for k, (a, b, n) in stats.items() if n}
        means[c] |= {
            "min_drone_gap": min(r["min_drone_gap"] for r in rs),
            "min_wall_gap": min(r["min_wall_gap"] for r in rs),
            "collisions": sum(r["collisions"] for r in rs),
            "violations": sum(r["violations"] for r in rs),
            "worst_seeds": [r["seed"] for r in sorted(rs, key=lambda r: r["seen"])[:5]],
        }
        shown = ("seen", "seen_worst", "follows", "swaps", "tracked", "reacquire")
        values = [f"{k} {stats[k][0]:.3f} ± {stats[k][1]:.3f}" for k in shown]
        safety = [f"{k} {means[c][k]:.2f}" for k in list(means[c])[-5:-1]]
        print(f"{c:24s}", *values, *safety, sep="  ")
    for a, b in pairs:
        for k, (mean, ci, n) in paired_diff(runs[a], runs[b]).items():
            if k in metrics and n:
                row = {"a": a, "b": b, "metric": k, "mean": mean, "ci95": ci, "n": n}
                table.append(row | {"ci95_bonferroni": ci * z / 1.96})
                star = "*" if abs(mean) > ci * z / 1.96 else ""
                print(
                    f"{b} - {a}  {k} {mean:+.3f} ± {ci:.3f} (corrected {ci * z / 1.96:.3f}) {star}"
                )
    print(f"* = Bonferroni-corrected 95% CI excludes 0 ({n_cmp} comparisons).")
    for t in rejected:
        print("maps", t["map"]["density"], {k: v for k, v in t.items() if k != "map"})
    meta = {"command": command_line(), "git": git_revision(), "seed": seed, "n_runs": n_runs}
    meta |= {"seeds": good, "maps": rejected, "n_comparisons": n_cmp}
    meta |= {"configs": {c: asdict(cfg) for c, cfg in configs.items()}}
    with open(f"{out}.json", "w") as f:
        json.dump(meta | {"means": means, "pairs": table}, f, indent=1)


def plot():
    import matplotlib.pyplot as plt

    # colors that stay apart with red-green color blindness; markers repeat the method
    looks = {
        "nearest": ("nearest target, no coordination", "#8a8a8a", "s"),
        "one_to_one": ("one-to-one", "#f08a24", "^"),
        "sight": ("one-to-one + line of sight", "#1f6fd6", "D"),
        "sharing": ("one-to-one + line of sight + sharing", "#0b7a3b", "o"),
    }

    def curves(ax, data, xs, case):
        for m, (label, color, marker) in looks.items():
            v = [data["means"][case(x, m)]["seen"] for x in xs]
            y, ci = np.array([(100 * q["mean"], 100 * q["ci95"]) for q in v]).T
            ax.fill_between(xs, y - ci, y + ci, color=color, alpha=0.18, lw=0)
            ax.plot(xs, y, color=color, marker=marker, ms=6, lw=2, label=label)
        ax.set_ylim(0, 100)
        ax.grid(axis="y", color="#dddddd", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)

    def load(name):
        with open(f"docs/results/urban_{name}.json") as f:
            return json.load(f)

    data = load("density")
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.3), sharey=True)
    for ax, (n, m) in zip(axes, TEAMS, strict=True):
        curves(
            ax,
            data,
            [100 * d for d in DENSITIES],
            lambda x, q, n=n, m=m: f"{n}v{m}_d{x / 100:g}_{q}",
        )
        ax.set_title(f"{n} drones, {m} targets", fontsize=11)
        ax.set_xlabel("ground covered by buildings [%]")
    axes[0].set_ylabel("time a target is in view of any drone [%]")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig("docs/figures/urban_density.png", dpi=130)

    data = load("speed")
    fig, ax = plt.subplots(figsize=(7, 4.6))
    curves(ax, data, RATIOS, lambda x, q: f"r{x:g}_{q}")
    ax.set_xlabel("target cruising speed / drone top speed")
    ax.set_ylabel("time a target is in view of any drone [%]")
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    fig.tight_layout()
    fig.savefig("docs/figures/urban_speed.png", dpi=130)


if __name__ == "__main__":
    which = sys.argv[1]
    if which == "plot":
        plot()
    else:
        defaults = {
            "main": (200, 100),
            "fewer": (200, 300),
            "density": (40, 500),
            "speed": (40, 600),
        }
        args = [int(a) for a in sys.argv[2:]]
        study(which, *(args + [*defaults[which], -3][len(args) :]))
