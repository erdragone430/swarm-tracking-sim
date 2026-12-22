"""T17: boxes -> bearings -> tracker, on synthetic detections from two cameras.

No detector or video is bundled (see docs/notes/perception.md). A synthetic detector
draws boxes around the projected targets (pixel noise sigma_px, Pd, uniform false
boxes), which is what a real detector's output file looks like. The pipeline then:
  1. estimates bearing noise, Pd and false positives per frame (with 95% CIs) from every
     LABEL_EVERY-th frame, whose target centers play the role of hand labels;
  2. tracks all frames with the estimated values (two cameras, triangulation births);
  3. compares, paired over runs, with a tracker given the true values.
Run 0 is also saved as a sample detection file and an animated demo clip.

Usage: uv run python examples/perception_demo.py [n_runs] [seed]   defaults: 50, 23
Writes docs/results/perception.json, docs/results/perception_detections_run0.csv and
docs/media/perception_demo.gif.
"""

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from joblib import Parallel, delayed
from matplotlib.animation import FuncAnimation, PillowWriter

from swarmtrack.core.rng import named_stream
from swarmtrack.experiments.results import git_revision
from swarmtrack.experiments.runner import Config, mean_ci
from swarmtrack.metrics.ospa import ospa
from swarmtrack.perception import calibration, detections
from swarmtrack.perception.pinhole import PinholeCamera
from swarmtrack.perception.pipeline import track_detections
from swarmtrack.viz.plots import CATEGORICAL
from swarmtrack.world.targets import simulate_scenario

args = [int(a) for a in sys.argv[1:]]
n_runs, seed = (args + [50, 23][len(args) :])[:2]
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
    dets = {}
    for k, rows in enumerate(frames):
        for name in CAMS:
            B = [r[1:5] for r in rows if r[0] == name]
            dets[(k, name)] = (np.array(B).reshape(-1, 4), None)
    # 1. calibration on the labelled frames, both cameras pooled
    est = {}
    for name, cam in CAMS.items():
        labels = {
            k: np.array(
                [uv for p in truth_at(targets, k).values() if cam.in_image(uv := cam.project(p))]
            ).reshape(-1, 2)
            for k in range(0, cfg.n_steps, LABEL_EVERY)
        }
        est[name] = calibration.calibrate(cam, labels, {k: dets[(k, name)][0] for k in labels})
    sig = float(np.mean([e["sigma"][0] for e in est.values()]))
    pd = float(np.mean([e["pd"][0] for e in est.values()]))
    fp = float(np.mean([e["fp_per_frame"][0] for e in est.values()]))
    # 2./3. track with the estimates and with the truth
    out = {}
    for which, (s, p, f) in {"estimated": (sig, pd, fp), "true": (SIGMA_PX / F_PX, PD, FP)}.items():
        sensors = [
            c.sensor(s, pd=min(p, 0.999), fp_rate=max(f, 1e-3), id=n) for n, c in CAMS.items()
        ]
        tracks = track_detections(list(CAMS.values()), sensors, dets, cfg.n_steps, cfg.dt, cfg.q)
        scores = []
        for k in range(cfg.n_steps):
            X = np.array(list(truth_at(targets, k).values())).reshape(-1, 3)
            Y = np.array([x[:3] for x in tracks[k].values()]).reshape(-1, 3)
            scores.append(ospa(X, Y, c=100.0))
        out[which] = (float(np.mean(scores)), tracks)
    return {
        "est": est,
        "sigma": sig,
        "pd": pd,
        "fp": fp,
        "ospa_est": out["estimated"][0],
        "ospa_true": out["true"][0],
        "frames": frames,
        "targets": targets,
        "tracks": out["estimated"][1],
    }


seeds = np.random.SeedSequence(seed).spawn(n_runs)
runs = Parallel(n_jobs=-3)(delayed(one_run)(ss) for ss in seeds)
r0 = runs[0]


def ci(values):
    m, c, n = mean_ci(values)
    return {"mean": m, "ci95": c, "n": n}


summary = {
    "true": {"sigma_rad": SIGMA_PX / F_PX, "pd": PD, "fp_per_frame": FP},
    "run0_calibration": {n: {k: v for k, v in e.items()} for n, e in r0["est"].items()},
    "sigma_estimate_over_runs": ci([r["sigma"] for r in runs]),
    "pd_estimate_over_runs": ci([r["pd"] for r in runs]),
    "fp_estimate_over_runs": ci([r["fp"] for r in runs]),
    "ospa_estimated_R": ci([r["ospa_est"] for r in runs]),
    "ospa_true_R": ci([r["ospa_true"] for r in runs]),
    "ospa_estimated_minus_true": ci([r["ospa_est"] - r["ospa_true"] for r in runs]),
}
print(json.dumps({k: v for k, v in summary.items() if k != "run0_calibration"}, indent=1))
print("run 0 calibration:", json.dumps(summary["run0_calibration"], default=float))
meta = {
    "command": "uv run python " + " ".join(sys.argv),
    "git": git_revision(),
    "seed": seed,
    "n_runs": n_runs,
    "sigma_px": SIGMA_PX,
    "f_px": F_PX,
    "image": [1920, 1080],
    "label_every": LABEL_EVERY,
    "cameras": {n: c.position.tolist() for n, c in CAMS.items()},
    "scored_frames": [0, cfg.n_steps],
    "ospa_c": 100.0,
    **summary,
}
with open("docs/results/perception.json", "w") as f:
    json.dump(meta, f, indent=2, default=float)
detections.write("docs/results/perception_detections_run0.csv", r0["frames"])

# Demo clip: camera a's image, boxes and projected confirmed tracks (run 0)
cam = CAMS["a"]
fig, ax = plt.subplots(figsize=(7.2, 4.4))
frames_k = list(range(0, cfg.n_steps))


def draw(k):
    ax.clear()
    ax.set_xlim(0, cam.width)
    ax.set_ylim(cam.height, 0)
    ax.set_aspect("equal")
    ax.set_facecolor("#f7f7f7")
    for r in r0["frames"][k]:
        if r[0] != "a":
            continue
        x1, y1, x2, y2 = r[1:5]
        ax.add_patch(
            plt.Rectangle(
                (x1 - 6, y1 - 6),
                x2 - x1 + 12,
                y2 - y1 + 12,
                fill=False,
                lw=1.2,
                ec="#191919" if r[6] >= 0 else "#9c9c9c",
            )
        )
    for tid, x in r0["tracks"][k].items():
        uv = cam.project(x[:3])
        if cam.in_image(uv):
            ax.plot(*uv, "o", ms=9, mfc="none", mew=2, color=CATEGORICAL[tid % 3])
            ax.annotate(
                f"track {tid}",
                uv,
                xytext=(8, -8),
                textcoords="offset points",
                fontsize=8,
                color="#191919",
            )
    ax.set_title(
        f"camera a, frame {k}: detector boxes (black: target, grey: false) and confirmed tracks",
        fontsize=9,
    )
    ax.set_xlabel("u [px]")
    ax.set_ylabel("v [px]")


anim = FuncAnimation(fig, draw, frames=frames_k)
anim.save("docs/media/perception_demo.gif", writer=PillowWriter(fps=8), dpi=80)
print(
    "wrote docs/results/perception.json, perception_detections_run0.csv, "
    "docs/media/perception_demo.gif"
)
