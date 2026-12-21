"""Grid-tune the CV baseline and IMM variant A on TUNING seeds (>= 1000).

Objective: mean OSPA on the maneuvering scenario. The grid was widened once after a
first pass (q up to 20, p_stay >= 0.9, q_ct <= 5) put the optimum on its edge, then
again for q_ct (up to 50) and CV q (up to 200). The
tuned values are then evaluated on fresh seeds by examples/compare_imm.py; tuning seeds
are never used for reporting.

Usage: uv run python examples/tune_imm.py [n_runs] [seed] [families] [config]
  defaults: 200, 1000, "CV,A3,A7", configs/maneuvering.toml; use "B" for variant B
  (omega in the state). Another config (T07b: configs/mixed.toml) uses a wider A grid
  (p_stay up to 0.98, q_cv down to 0.05, q_ct down to 0.5).
Writes docs/results/tuning_imm.csv, tuning_imm_B.csv for "B", or tuning_imm_<config>.csv
for another config (one row per candidate).
"""

import csv
import itertools
import sys
from dataclasses import replace

from swarmtrack.estimation.imm import ImmConfig
from swarmtrack.experiments.config_io import load_config
from swarmtrack.experiments.results import git_revision
from swarmtrack.experiments.runner import run_many, summarize

n_runs = int(sys.argv[1]) if len(sys.argv) > 1 else 200
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
families = (sys.argv[3] if len(sys.argv) > 3 else "CV,A3,A7").split(",")
assert seed >= 1000, "tuning must use seeds >= 1000"
cfg_path = sys.argv[4] if len(sys.argv) > 4 else "configs/maneuvering.toml"
other = cfg_path != "configs/maneuvering.toml"
base = load_config(cfg_path)
BANKS = {"A3": (0.1, -0.1), "A7": (0.05, -0.05, 0.1, -0.1, 0.15, -0.15)}

candidates = [
    ("CV", {"tracker_q": q}, replace(base, tracker_q=q))
    for q in (0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0)
]
for family, omegas in BANKS.items():
    grid = itertools.product(
        (0.8, 0.9, 0.95, 0.98) if other else (0.8, 0.9, 0.95),
        (0.05, 0.1, 0.5) if other else (0.1, 0.5),
        (0.5, 2.0, 5.0, 10.0, 20.0, 50.0) if other else (2.0, 5.0, 10.0, 20.0, 50.0),
    )
    for p_stay, q_cv, q_ct in grid:
        imm = ImmConfig(omegas=omegas, p_stay=p_stay, q_cv=q_cv, q_ct=q_ct)
        params = {"p_stay": p_stay, "q_cv": q_cv, "q_ct": q_ct}
        candidates.append((family, params, replace(base, imm=imm)))

if "B" in families:
    grid = itertools.product(
        (0.8, 0.9, 0.95), (0.1, 0.5), (0.5, 2.0, 5.0, 20.0), (0.003, 0.01, 0.03)
    )
    for p_stay, q_cv, q_ct, sigma_omega in grid:
        imm = ImmConfig(
            estimate_omega=True, p_stay=p_stay, q_cv=q_cv, q_ct=q_ct, sigma_omega=sigma_omega
        )
        params = {"p_stay": p_stay, "q_cv": q_cv, "q_ct": q_ct, "sigma_omega": sigma_omega}
        candidates.append(("B", params, replace(base, imm=imm)))
candidates = [c for c in candidates if c[0] in families]

rows = []
for family, params, cfg in candidates:
    s = summarize(run_many(cfg, n_runs, seed, n_jobs=-3))
    row = {"family": family, **params, **{k: m for k, (m, _) in s.items()}, "ospa_ci": s["ospa"][1]}
    rows.append(row)
    print(
        f"{family:3s} {params} OSPA {s['ospa'][0]:.2f} ± {s['ospa'][1]:.2f} "
        f"IDsw {s['id_switches'][0]:.2f} NEES {s['nees'][0]:.1f}",
        flush=True,
    )

rows.sort(key=lambda r: (r["family"], r["ospa"]))
fields = sorted({k for r in rows for k in r}, key=lambda k: (k != "family", k))
if other:
    out = f"docs/results/tuning_imm_{cfg_path.rsplit('/', 1)[-1].removesuffix('.toml')}.csv"
elif families == ["B"]:
    out = "docs/results/tuning_imm_B.csv"
else:
    out = "docs/results/tuning_imm.csv"
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)
print(f"git {git_revision()}, {n_runs} runs, seed {seed}")
for family in families:
    best = next(r for r in rows if r["family"] == family)
    print(
        "best",
        family,
        {
            k: best[k]
            for k in best
            if k in ("tracker_q", "p_stay", "q_cv", "q_ct", "sigma_omega", "ospa")
        },
    )
