from typing import NamedTuple

import numpy as np


class Scan(NamedTuple):
    """One sensor's measurements at time t; origin: target id per row, -1 for clutter."""

    sensor_id: str
    t: float
    Z: np.ndarray
    origin: np.ndarray


def generate_scan(sensor, targets, k, rng, clutter_rng=None):
    """Measurements of one scan at step k: detections plus clutter, both from ``sensor``.

    A target in the sensor's field of view is detected with probability ``sensor.pd``;
    false alarms come from ``sensor.clutter``. Returns (Z, origin): Z of shape
    (m, dim_z), origin of shape (m,) with the target id, or -1 for clutter.
    rng drives detections and measurement noise; clutter_rng (default: rng) drives
    the false alarms, so the two can be independent streams.
    """
    clutter_rng = rng if clutter_rng is None else clutter_rng
    Z, origin = [], []

    for t in targets:
        x = t.state_at(k)
        if x is not None and sensor.in_fov(x) and sensor.pd > rng.random():
            Z.append(sensor.measure(x, rng))
            origin.append(t.id)

    C = sensor.clutter(clutter_rng)
    Z += list(C)
    origin += [-1] * len(C)
    return np.array(Z).reshape(-1, sensor.dim_z), np.array(origin, dtype=int)
