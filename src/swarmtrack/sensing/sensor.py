"""The interface every sensor model implements (see docs/notes/sensor_interface.md)."""

from typing import Protocol

import numpy as np


class Sensor(Protocol):
    """A sensor as the tracker and the scan generator see it.

    Measurement z = h(x) + v, v ~ N(0, R), with dim_z components; the components listed
    in angle_idx are angles and are wrapped in every residual. Sensors that can start a
    track on their own (e.g. radar) also provide ``to_cartesian(z)``; bearing-only
    sensors do not.
    """

    id: str
    position: np.ndarray
    dim_z: int
    angle_idx: tuple[int, ...]
    R: np.ndarray
    pd: float

    def h(self, x: np.ndarray) -> np.ndarray: ...

    def jacobian(self, x: np.ndarray) -> np.ndarray: ...

    def measure(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray: ...

    def in_fov(self, x: np.ndarray) -> bool: ...

    def clutter(self, rng: np.random.Generator) -> np.ndarray: ...

    def clutter_density(self) -> float: ...
