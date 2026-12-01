import numpy as np


def generate_scan(sensor, targets, k, pd, clutter_rate, bounds, rng):
    """Measure of a scan at step k
    bounds = (r_min, r_max, el_min, el_max): view for false allarm.
    Return (Z, origin): Z dim (m, 3), origin dim (m,).
    """
    Z, origin = [], []

    for t in targets:
        x = t.state_at(k)
        if x is not None and pd > rng.random():
            Z.append(sensor.measure(x, rng))
            origin.append(t.id)

    n_false = rng.poisson(clutter_rate)
    r_min, r_max, el_min, el_max = bounds
    for _ in range(n_false):
        z = np.array([rng.uniform(r_min, r_max),
                      rng.uniform(-np.pi, np.pi),
                      rng.uniform(el_min, el_max)
                      ])
        Z.append(z)
        origin.append(-1)

    return np.array(Z).reshape(-1, 3), np.array(origin, dtype=int)
