"""T17 follow-up: is the calibrated false-positive rate biased, or was seed 23 chance?

Repeats the calibration step of examples/perception_demo.py (same cameras, detector,
labels every 3rd frame and random streams; no tracking) on several seeds. For every run
it also counts, from the synthetic ``origin`` column, the false boxes actually present
in the labelled frames. That splits the error of the estimate in two:
  estimate - true rate = (estimate - realized false boxes) + (realized - true rate)
                         [matching error: bias]             [sampling: chance]

Usage: uv run python examples/perception_fp_seeds.py n_runs n_jobs seed [seed ...]
  e.g. 50 4 52 53 54 55 56 57 58 59 60 61. Writes docs/results/perception_fp_seeds.json.
"""

import json
import sys

import numpy as np
from joblib import Parallel, delayed

from swarmtrack.core.rng import named_stream
from swarmtrack.experiments.results import git_revision
from swarmtrack.experiments.runner import Config, mean_ci
from swarmtrack.perception import calibration, detections
from swarmtrack.perception.pinhole import PinholeCamera
from swarmtrack.world.targets import simulate_scenario

n_runs, n_jobs, *SEEDS = [int(a) for a in sys.argv[1:]]
# as in examples/perception_demo.py
SIGMA_PX, PD, FP, F_PX, LABEL_EVERY = 1.5, 0.9, 1.0, 1200.0, 3
LOOK = np.array([5500.0, 4000.0, 1500.0])
cfg = Config()


def camera(position):
    d = LOOK - position
    bore = (np.arctan2(d[1], d[0]), np.arctan2(d[2], np.hypot(d[0], d[1])))
    return PinholeCamera(F_PX, F_PX, 960.0, 540.0, 1920, 1080, position, bore)


CAMS = {"a": camera(np.zeros(3)), "b": camera(np.array([8000.0, -2000.0, 0.0]))}


def truth_at(targets, k):
    return {t.id: t.state_at(k)[:3] for t in targets if t.state_at(k) is not None}


def one_run(ss):
    """Estimated and realized false boxes per labelled frame, both cameras averaged."""
    targets = simulate_scenario(
        cfg.n_targets,
        cfg.n_steps,
        cfg.dt,
        cfg.q,
        named_stream(ss, "truth"),
        birth_pos=cfg.birth_pos,
    )
    rng = named_stream(ss, "detector")
    frames = [
        [
            r
            for name, cam in CAMS.items()
            for r in detections.synthetic_detections(
                cam, name, truth_at(targets, k), rng, SIGMA_PX, PD, FP
            )
        ]
        for k in range(cfg.n_steps)
    ]
    est, real, pd_est, pd_real = [], [], [], []
    for name, cam in CAMS.items():
        ks = range(0, cfg.n_steps, LABEL_EVERY)
        labels = {
            k: np.array(
                [uv for p in truth_at(targets, k).values() if cam.in_image(uv := cam.project(p))]
            ).reshape(-1, 2)
            for k in ks
        }
        boxes = {
            k: np.array([r[1:5] for r in frames[k] if r[0] == name]).reshape(-1, 4) for k in ks
        }
        e = calibration.calibrate(cam, labels, boxes)
        est.append(e["fp_per_frame"][0])
        real.append(np.mean([sum(r[0] == name and r[6] < 0 for r in frames[k]) for k in ks]))
        pd_est.append(e["pd"][0])
        n_true = sum(r[0] == name and r[6] >= 0 for k in ks for r in frames[k])
        pd_real.append(n_true / e["n_labels"])
    return {
        "fp_est": float(np.mean(est)),
        "fp_real": float(np.mean(real)),
        "pd_est": float(np.mean(pd_est)),
        "pd_real": float(np.mean(pd_real)),
    }


def ci(values):
    m, c, n = mean_ci(values)
    return {"mean": m, "ci95": c, "n": n}


def summarize(runs):
    return {
        "fp_estimate": ci([r["fp_est"] for r in runs]),
        "fp_realized": ci([r["fp_real"] for r in runs]),
        "fp_estimate_minus_realized": ci([r["fp_est"] - r["fp_real"] for r in runs]),
        "fp_realized_minus_true": ci([r["fp_real"] - FP for r in runs]),
        "pd_estimate": ci([r["pd_est"] for r in runs]),
        "pd_estimate_minus_realized": ci([r["pd_est"] - r["pd_real"] for r in runs]),
    }


per_seed, pooled = {}, []
with Parallel(n_jobs=n_jobs) as par:
    for seed in SEEDS:
        runs = par(delayed(one_run)(ss) for ss in np.random.SeedSequence(seed).spawn(n_runs))
        per_seed[seed] = summarize(runs)
        pooled += runs
        f = per_seed[seed]["fp_estimate"]
        print(f"seed {seed}: fp {f['mean']:.4f} ± {f['ci95']:.4f}", flush=True)
# seed means as independent samples: their spread vs. the within-seed CIs
seed_means = [s["fp_estimate"]["mean"] for s in per_seed.values()]
out = {
    "command": "uv run python " + " ".join(sys.argv),
    "git": git_revision(),
    "seeds": SEEDS,
    "n_runs_per_seed": n_runs,
    "true": {"pd": PD, "fp_per_frame": FP},
    "label_every": LABEL_EVERY,
    "pooled": summarize(pooled),
    "seed_means_fp": ci(seed_means),
    "n_seed_cis_covering_true": int(
        sum(
            abs(s["fp_estimate"]["mean"] - FP) <= s["fp_estimate"]["ci95"]
            for s in per_seed.values()
        )
    ),
    "per_seed": per_seed,
}
print(json.dumps(out["pooled"], indent=1))
with open("docs/results/perception_fp_seeds.json", "w") as f:
    json.dump(out, f, indent=2, default=float)
