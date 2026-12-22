"""Recorded detections: a synthetic detector and the CSV file format.

File format (one row per box): frame, camera, x1, y1, x2, y2, score. Optional column
``origin`` (target id, -1 for a false positive) exists only for synthetic data; real
detector output has no such column.
"""

import csv

import numpy as np

FIELDS = ["frame", "camera", "x1", "y1", "x2", "y2", "score"]


def synthetic_detections(
    cam, cam_id, positions, rng, sigma_px=1.5, pd=0.9, fp_rate=1.0, size_m=2.0, max_range=15000.0
):
    """Boxes of one frame as a detector would report them.

    positions: {target id: world position}. A target in the image and within
    ``max_range`` is detected with probability pd; its box center is the projection
    plus Gaussian pixel noise (sigma_px), its size that of a ``size_m`` object (at
    least 2 px). Poisson(fp_rate) false boxes appear uniformly over the image.
    """
    rows = []
    for tid, p in positions.items():
        uv = cam.project(p)
        if not cam.in_image(uv) or np.linalg.norm(p[:3] - cam.position) > max_range:
            continue
        if rng.random() >= pd:
            continue
        c = uv + sigma_px * rng.standard_normal(2)
        half = max(cam.fx * size_m / np.linalg.norm(p[:3] - cam.position), 2.0) / 2
        rows.append([cam_id, *(c - half), *(c + half), 0.5 + 0.5 * rng.random(), tid])
    for _ in range(rng.poisson(fp_rate)):
        c = rng.uniform([0, 0], [cam.width, cam.height])
        rows.append([cam_id, *(c - 2), *(c + 2), 0.5 * rng.random(), -1])
    return rows


def write(path, frames):
    """frames: list (one per frame) of rows as from ``synthetic_detections``."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([*FIELDS, "origin"])
        for k, rows in enumerate(frames):
            for r in rows:
                w.writerow([k, r[0], *(f"{x:.3f}" for x in r[1:6]), int(r[6])])


def read(path):
    """{(frame, camera): (boxes (n, 4), origin (n,) or None)} from a detection file."""
    out = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            key = (int(r["frame"]), r["camera"])
            box = [float(r[c]) for c in ("x1", "y1", "x2", "y2")]
            origin = int(r["origin"]) if r.get("origin") not in (None, "") else None
            out.setdefault(key, []).append((box, origin))
    return {
        k: (np.array([b for b, _ in v]), None if v[0][1] is None else np.array([o for _, o in v]))
        for k, v in out.items()
    }
