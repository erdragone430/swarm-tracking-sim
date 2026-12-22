"""Recorded boxes from two cameras -> bearings -> the same Tracker as the simulator."""

import numpy as np

from swarmtrack.estimation.ekf import ExtendedKalmanFilter
from swarmtrack.estimation.models import cv_F, cv_Q
from swarmtrack.tracking.initiation import TriangulationInitiator
from swarmtrack.tracking.tracker import Tracker

P0 = np.diag([50.0**2] * 3 + [100.0**2] * 3)  # as in the simulator


def make_tracker(sensor_a, sensor_b, dt, q):
    """Two-camera tracker: EKF, triangulation-started tracks, chi2(0.99) gates."""
    tri = TriangulationInitiator(sensor_a, sensor_b, dt, q)
    return Tracker(
        sensor_a,
        cv_F(dt),
        cv_Q(dt, q),
        ExtendedKalmanFilter,
        gamma=None,
        P0=P0,
        initiator={sensor_a.id: tri, sensor_b.id: tri},
        motion=lambda h: (cv_F(h), cv_Q(h, q)),
    )


def track_detections(cams, sensors, detections, n_frames, dt, q=1.0):
    """cams: two PinholeCameras; sensors: their CameraSensors (ids = the camera names in
    the file); detections: as from ``detections.read``.

    Returns a list (one per frame) of {track id: state (6,)} of confirmed tracks.
    """
    tracker = make_tracker(*sensors, dt, q)
    out = []
    for k in range(n_frames):
        for cam, sensor in zip(cams, sensors, strict=True):  # camera a first, as required
            boxes = detections.get((k, sensor.id), (np.empty((0, 4)), None))[0]
            Z = np.array([cam.box_to_bearing(b) for b in boxes]).reshape(-1, 2)
            tracker.step(Z, sensor, t=k * dt)
        out.append({t.id: t.kf.x.copy() for t in tracker.confirmed()})
    return out
