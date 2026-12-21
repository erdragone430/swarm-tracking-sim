import numpy as np

from swarmtrack.association.gating import gate
from swarmtrack.core.angles import wrap_components
from swarmtrack.sensing.radar_sensor import RadarSensor
from swarmtrack.sensing.sensor import Sensor


def test_radar_implements_sensor_protocol():
    s: Sensor = RadarSensor(20.0, 0.005, 0.005, pd=0.8, clutter_rate=2.0)
    for name in Sensor.__annotations__:
        assert hasattr(s, name)
    assert s.dim_z == 3 and s.angle_idx == (1,) and s.in_fov(np.zeros(6))
    assert s.clutter(np.random.default_rng(0)).shape[1] == s.dim_z


def test_wrap_components_only_touches_listed_axes():
    y = np.array([[7.0, 7.0, 7.0], [-4.0, -4.0, -4.0]])
    wrap_components(y, (1,))
    np.testing.assert_allclose(y[:, 1], [7.0 - 2 * np.pi, -4.0 + 2 * np.pi])
    np.testing.assert_array_equal(y[:, [0, 2]], [[7.0, 7.0], [-4.0, -4.0]])
    z = np.array([7.0])
    assert wrap_components(z, ())[0] == 7.0


def test_gate_wraps_azimuth_across_pi():
    S = np.diag([400.0, 0.005**2, 0.005**2])
    z_pred = np.array([1000.0, np.pi - 0.001, 0.1])
    Z = np.array([[1000.0, -np.pi + 0.001, 0.1]])  # 2 mrad away, across the seam
    d2, ok = gate(Z, z_pred, S, 11.34, (1,))
    assert ok[0] and d2[0] < 1.0
