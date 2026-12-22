"""Pinhole camera: world points <-> pixels <-> bearings (az, el)."""

import numpy as np

from swarmtrack.sensing.camera import CameraSensor, direction


class PinholeCamera:
    """An ideal pinhole camera (no distortion) at ``position`` looking along
    ``boresight`` = (az, el) [rad] with the image's horizon level (no roll).

    Intrinsics: focal lengths fx, fy and principal point (cx, cy) in pixels; the image
    is width x height pixels. Camera axes (OpenCV convention): x right, y down, z
    forward along the boresight.
    """

    def __init__(self, fx, fy, cx, cy, width, height, position=(0, 0, 0), boresight=(0, 0)):
        self.fx, self.fy, self.cx, self.cy = fx, fy, cx, cy
        self.width, self.height = width, height
        self.position = np.asarray(position, float)
        self.boresight = tuple(float(a) for a in boresight)
        f = direction(*self.boresight)
        r = np.cross(f, [0.0, 0.0, 1.0])
        r /= np.linalg.norm(r)  # undefined when looking straight up or down
        self.Rcw = np.stack([r, np.cross(f, r), f])  # rows: camera x, y, z in world axes

    def project(self, p):
        """World point -> (u, v) pixel, or None if it is behind the camera."""
        xc, yc, zc = self.Rcw @ (np.asarray(p, float)[:3] - self.position)
        if zc <= 0:
            return None
        return np.array([self.fx * xc / zc + self.cx, self.fy * yc / zc + self.cy])

    def in_image(self, uv):
        return uv is not None and 0 <= uv[0] < self.width and 0 <= uv[1] < self.height

    def bearing(self, u, v):
        """Pixel -> world bearing (az, el) [rad] of the ray through it."""
        ray = self.Rcw.T @ np.array([(u - self.cx) / self.fx, (v - self.cy) / self.fy, 1.0])
        return np.array([np.arctan2(ray[1], ray[0]), np.arctan2(ray[2], np.hypot(*ray[:2]))])

    def box_to_bearing(self, box):
        """Box (x1, y1, x2, y2) -> bearing of its center."""
        x1, y1, x2, y2 = box
        return self.bearing((x1 + x2) / 2, (y1 + y2) / 2)

    def sensor(self, sigma, pd=1.0, fp_rate=0.0, max_range=15000.0, id="camera0"):
        """The tracker's bearing model of this camera. Its field of view is the angular
        rectangle of the image's edge midpoints (slightly smaller than the image at the
        corners); sigma is the bearing noise [rad], e.g. estimated by calibration."""
        half = (np.arctan(self.width / 2 / self.fx), np.arctan(self.height / 2 / self.fy))
        return CameraSensor(sigma, self.position, self.boresight, half, max_range, pd, fp_rate, id)
