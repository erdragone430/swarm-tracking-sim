"""Estimate a detector's bearing noise, detection probability and false-positive rate
from hand-labelled frames, each with a 95% confidence interval."""

import numpy as np
from scipy.stats import chi2

from swarmtrack.core.angles import wrap_angle


def wilson(k, n, z=1.96):
    """Wilson score interval for a proportion k / n."""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    c = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return (c - h, c + h)


def sigma_ci(residuals):
    """Noise standard deviation (zero-mean residuals, n degrees of freedom) and its
    chi-square 95% interval."""
    r = np.asarray(residuals, float)
    n = len(r)
    s2 = np.mean(r**2)
    return np.sqrt(s2), (np.sqrt(n * s2 / chi2.ppf(0.975, n)), np.sqrt(n * s2 / chi2.ppf(0.025, n)))


def calibrate(cam, labels, detections, gate_px=15.0):
    """labels: {frame: (n, 2) labelled target centers [px]}; detections: {frame: (m, 4)
    boxes}. Each label takes the nearest unused box center within ``gate_px``.

    Returns a dict: sigma_az, sigma_el, sigma (pooled) [rad] with CIs, pd with its
    Wilson CI, false positives per frame with a normal CI, and the counts.
    """
    res_az, res_el, hits, n_labels, n_false = [], [], 0, 0, 0
    for k, L in labels.items():
        B = detections.get(k, np.empty((0, 4)))
        centers = np.column_stack([(B[:, 0] + B[:, 2]) / 2, (B[:, 1] + B[:, 3]) / 2])
        used = set()
        for uv in L:
            n_labels += 1
            if len(centers) == 0:
                continue
            d = np.linalg.norm(centers - uv, axis=1)
            d[list(used)] = np.inf
            j = int(np.argmin(d))
            if d[j] <= gate_px:
                used.add(j)
                hits += 1
                true, meas = cam.bearing(*uv), cam.bearing(*centers[j])
                res_az.append(wrap_angle(meas[0] - true[0]))
                res_el.append(meas[1] - true[1])
        n_false += len(centers) - len(used)
    n_frames = len(labels)
    fp = n_false / n_frames
    return {
        "sigma_az": sigma_ci(res_az),
        "sigma_el": sigma_ci(res_el),
        "sigma": sigma_ci(res_az + res_el),
        "pd": (hits / n_labels, wilson(hits, n_labels)),
        "fp_per_frame": (
            fp,
            (fp - 1.96 * np.sqrt(fp / n_frames), fp + 1.96 * np.sqrt(fp / n_frames)),
        ),
        "n_labels": n_labels,
        "n_matched": hits,
        "n_frames": n_frames,
    }
