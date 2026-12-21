import numpy as np


def generate_scan(sensor, targets, k, pd, clutter_rate, bounds, rng, clutter_rng=None):
    """Measurements of one scan at step k (detections with probability pd, plus clutter).

    bounds = (r_min, r_max, el_min, el_max): region where false alarms are drawn.
    Returns (Z, origin): Z of shape (m, 3), origin of shape (m,) with the target id,
    or -1 for clutter.
    rng drives detections and measurement noise; clutter_rng (default: rng) drives
    the false alarms, so the two can be independent streams.
    """
    clutter_rng = rng if clutter_rng is None else clutter_rng
    Z, origin = [], []

    for t in targets:
        x = t.state_at(k)
        if x is not None and pd > rng.random():
            Z.append(sensor.measure(x, rng))
            origin.append(t.id)

    n_false = clutter_rng.poisson(clutter_rate)
    r_min, r_max, el_min, el_max = bounds
    for _ in range(n_false):
        z = np.array(
            [
                clutter_rng.uniform(r_min, r_max),
                clutter_rng.uniform(-np.pi, np.pi),
                clutter_rng.uniform(el_min, el_max),
            ]
        )
        Z.append(z)
        origin.append(-1)

    return np.array(Z).reshape(-1, 3), np.array(origin, dtype=int)
