import numpy as np

from swarmtrack.core.rng import named_stream
from swarmtrack.sensing.radar_sensor import RadarSensor
from swarmtrack.sensing.scan import generate_scan
from swarmtrack.world.targets import simulate_scenario


def test_streams_independent_of_other_streams():
    ss = np.random.SeedSequence(0).spawn(3)[2]
    alone = named_stream(ss, "truth").random(5)
    named_stream(ss, "sensor:radar1").random(100)  # using another stream first...
    assert np.array_equal(named_stream(ss, "truth").random(5), alone)  # ...changes nothing


def test_streams_differ_by_name_and_run():
    a, b = np.random.SeedSequence(0).spawn(2)
    assert not np.array_equal(named_stream(a, "truth").random(5), named_stream(a, "x").random(5))
    assert not np.array_equal(
        named_stream(a, "truth").random(5), named_stream(b, "truth").random(5)
    )


def test_clutter_rate_does_not_change_detections():
    """CRN: with separate streams, more clutter leaves truth and detections bitwise equal."""
    ss = np.random.SeedSequence(42)
    sensor = RadarSensor(20.0, 0.005, 0.005)
    bounds = (500.0, 8000.0, 0.0, 1.0)
    targets = simulate_scenario(3, 60, 1.0, 0.5, named_stream(ss, "truth"))

    def detections(rate):
        rng, crng = named_stream(ss, "sensor:radar0"), named_stream(ss, "clutter:radar0")
        out = []
        for k in range(61):
            Z, origin = generate_scan(sensor, targets, k, 0.9, rate, bounds, rng, crng)
            out.append(Z[origin >= 0])
        return out

    for z0, z1 in zip(detections(0.0), detections(30.0), strict=True):
        assert np.array_equal(z0, z1)
