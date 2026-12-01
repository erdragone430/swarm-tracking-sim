import numpy as np

from swarmtrack.sensing.radar_sensor import RadarSensor


def numerical_jacobian(sensor, x, eps=1e-6):
    J = np.zeros((3, 6))
    for j in range(6):
        dx = np.zeros(6)
        dx[j] = eps
        J[:, j] = (sensor.h(x + dx) - sensor.h(x - dx)) / (2 * eps)
    return J


def test_jacobian_matches_numerical():
    sensor = RadarSensor(10.0, 0.01, 0.01, position=[50.0, -20.0, 5.0])
    x = np.array([400.0, 300.0, 120.0, 30.0, -10.0, 2.0])
    assert np.allclose(sensor.jacobian(x), numerical_jacobian(sensor, x), atol=1e-6)
