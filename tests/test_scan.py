import numpy as np

from swarmtrack.sensing.radar_sensor import RadarSensor
from swarmtrack.sensing.scan import generate_scan
from swarmtrack.world.targets import TargetTruth, simulate_cv_target


def test_scan_statistics():
    rng = np.random.default_rng(0)
    x0 = np.array([4000, 3000, 1500, 60, 40, 0.0])
    states = simulate_cv_target(x0, 1.0, 100, 0.5, rng)
    targets = [TargetTruth(0, 0, states)]
    pd, rate, n = 0.9, 3.0, 5000
    sensor = RadarSensor(20.0, 0.005, 0.005, pd=pd, clutter_rate=rate)

    detected, false = 0, 0
    for _ in range(n):
        Z, origin = generate_scan(sensor, targets, 10, rng)
        detected += np.sum(origin == 0)
        false += np.sum(origin == -1)

    assert abs(detected / n - pd) < 0.02
    assert abs(false / n - rate) < 0.15
