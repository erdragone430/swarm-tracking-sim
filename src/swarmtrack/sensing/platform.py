"""Sensor platforms and steerable sensors (T12a; see docs/notes/sensor_management.md)."""

import numpy as np

from swarmtrack.core.angles import wrap_angle


def _unit(d):
    return d / np.linalg.norm(d, axis=-1, keepdims=True)


class Platform:
    """A vehicle carrying sensors. Sensors take their position from the platform, and a
    camera's boresight azimuth is relative to the platform heading [rad]; FOV and range
    limits are therefore defined in the platform frame. ``set_pose`` moves everything.
    """

    def __init__(self, id, position, heading=0.0, sensors=()):
        self.id, self.sensors = id, list(sensors)
        # Boresights as given are relative to the heading (None for sensors without one)
        self._mounts = [getattr(_base(s), "boresight", None) for s in self.sensors]
        self.heading = heading
        self.set_pose(position, heading)

    def set_pose(self, position, heading=None):
        self.position = np.asarray(position, float)
        if heading is not None:
            self.heading = heading
        for s, mount in zip(self.sensors, self._mounts, strict=True):
            b = _base(s)
            b.position = self.position.copy()
            if mount is not None:
                b.boresight = (wrap_angle(mount[0] + self.heading), mount[1])


def _base(sensor):
    return getattr(sensor, "base", sensor)


class SteerableSensor:
    """A sensor that observes only inside ``capacity`` beams per scan, e.g. one radar beam.

    ``point_at(positions)`` aims the beams at up to ``capacity`` points (usually predicted
    track positions, never truth). A target is in the field of view if the base sensor
    sees it and it lies within ``beam_half_width`` [rad] of a beam axis. Clutter is the
    base sensor's clutter thinned to the beams, so its density per unit measurement
    volume, and hence ``clutter_density``, is unchanged. Everything else is delegated.
    """

    def __init__(self, base, capacity=1, beam_half_width=0.05):
        self.base, self.capacity, self.beam_half_width = base, capacity, beam_half_width
        self.axes = np.empty((0, 3))
        self.aims = np.empty((0, 3))

    def __getattr__(self, name):  # only called for attributes not set on the wrapper
        return getattr(self.base, name)

    def point_at(self, positions):
        P = np.asarray(positions, float).reshape(-1, 3)
        if len(P) > self.capacity:
            raise ValueError(f"{len(P)} beams requested, capacity is {self.capacity}")
        self.aims = P.copy()  # where the beams point (recorded for animations)
        self.axes = _unit(P - self.base.position) if len(P) else np.empty((0, 3))

    def _in_beam(self, directions):
        """directions: (n, 3) unit vectors from the sensor -> (n,) bool."""
        if len(self.axes) == 0:
            return np.zeros(len(directions), bool)
        cos = np.clip(directions @ self.axes.T, -1.0, 1.0)
        return (cos >= np.cos(self.beam_half_width)).any(axis=1)

    def in_fov(self, x):
        d = _unit(np.asarray(x[:3], float) - self.base.position)
        return bool(self.base.in_fov(x) and self._in_beam(d[None])[0])

    def clutter(self, rng):
        C = self.base.clutter(rng)
        if len(C) == 0:
            return C
        az, el = C[:, self.az_el_idx[0]], C[:, self.az_el_idx[1]]
        d = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], axis=1)
        return C[self._in_beam(d)]
