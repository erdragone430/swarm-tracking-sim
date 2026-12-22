import numpy as np

from swarmtrack.perception import calibration, detections
from swarmtrack.perception.pinhole import PinholeCamera
from swarmtrack.perception.pipeline import track_detections


def _cam(position=(0.0, 0.0, 0.0), look=(5500.0, 4000.0, 1500.0), f=2000.0):
    d = np.subtract(look, position)
    bore = (np.arctan2(d[1], d[0]), np.arctan2(d[2], np.hypot(d[0], d[1])))
    return PinholeCamera(f, f, 960.0, 540.0, 1920, 1080, position, bore)


def test_box_to_bearing_center_is_boresight():
    cam = _cam()
    np.testing.assert_allclose(cam.box_to_bearing((950, 530, 970, 550)), cam.boresight, atol=1e-12)


def test_pinhole_roundtrip():
    """point -> pixel -> bearing equals the camera model's bearing of the point."""
    cam = _cam()
    sensor = cam.sensor(1e-3)
    rng = np.random.default_rng(0)
    for p in rng.uniform([3000, 2000, 500], [8000, 6000, 2500], (50, 3)):
        uv = cam.project(p)
        np.testing.assert_allclose(cam.bearing(*uv), sensor.h(p), atol=1e-12)
        np.testing.assert_allclose(cam.project(cam.position + 7.0 * (p - cam.position)), uv)


def test_image_axes():
    cam = _cam()
    centre = cam.position + 1000 * np.array(cam.Rcw[2])
    right, down = cam.project(centre + 10 * cam.Rcw[0]), cam.project(centre + 10 * cam.Rcw[1])
    assert right[0] > cam.cx and abs(right[1] - cam.cy) < 1e-9
    assert down[1] > cam.cy and abs(down[0] - cam.cx) < 1e-9
    up = cam.project(centre + np.array([0, 0, 10.0]))
    assert up[1] < cam.cy  # world up is image up
    assert cam.project(cam.position - 100 * cam.Rcw[2]) is None  # behind


def test_detection_file_roundtrip(tmp_path):
    cam, rng = _cam(), np.random.default_rng(1)
    frames = [
        detections.synthetic_detections(cam, "a", {0: np.array([5500.0, 4000, 1500])}, rng)
        for _ in range(5)
    ]
    path = tmp_path / "det.csv"
    detections.write(path, frames)
    back = detections.read(path)
    for k, rows in enumerate(frames):
        if rows:
            boxes, origin = back[(k, "a")]
            np.testing.assert_allclose(boxes, [r[1:5] for r in rows], atol=1e-3)
            assert list(origin) == [r[6] for r in rows]


def test_calibration_recovers_noise_and_pd():
    """Synthetic boxes with known pixel noise: the estimated bearing sigma (about
    sigma_px / f) and pd have CIs that cover the truth."""
    cam, rng = _cam(), np.random.default_rng(2)
    targets = rng.uniform([4000, 3000, 1000], [7000, 5000, 2000], (5, 3))
    labels, dets = {}, {}
    for k in range(200):
        rows = detections.synthetic_detections(
            cam, "a", dict(enumerate(targets)), rng, sigma_px=2.0, pd=0.8, fp_rate=0.5
        )
        dets[k] = np.array([r[1:5] for r in rows]).reshape(-1, 4)
        labels[k] = np.array([cam.project(p) for p in targets])
    est = calibration.calibrate(cam, labels, dets)
    lo, hi = est["sigma"][1]
    assert lo < 2.0 / cam.fx < hi
    assert est["pd"][1][0] < 0.8 < est["pd"][1][1]
    assert est["fp_per_frame"][1][0] < 0.5 < est["fp_per_frame"][1][1]


def test_wilson_interval():
    lo, hi = calibration.wilson(90, 100)
    assert lo < 0.9 < hi and 0.82 < lo and hi < 0.95


def test_recorded_detections_run_through_the_tracker(tmp_path):
    """Two cameras, one target flying straight: a detection file written and read back
    is tracked; the confirmed track ends within 30 m of the truth."""
    cams = [_cam((0.0, 0.0, 0.0)), _cam((8000.0, -2000.0, 0.0))]
    rng, dt, n = np.random.default_rng(3), 1.0, 40
    x0, v = np.array([4000.0, 3000.0, 1500.0]), np.array([60.0, 20.0, 0.0])
    frames = []
    for k in range(n):
        p = x0 + v * k * dt
        for name, cam in zip("ab", cams, strict=True):
            frames.append(
                [
                    [name] + r[1:]
                    for r in detections.synthetic_detections(
                        cam, name, {0: p}, rng, sigma_px=1.0, pd=0.95, fp_rate=0.3
                    )
                ]
            )
    path = tmp_path / "rec.csv"
    rows_by_frame = [[r for fr in frames[2 * k : 2 * k + 2] for r in fr] for k in range(n)]
    detections.write(path, rows_by_frame)
    sensors = [
        c.sensor(1.0 / c.fx, pd=0.95, fp_rate=0.3, id=name)
        for name, c in zip("ab", cams, strict=True)
    ]
    out = track_detections(cams, sensors, detections.read(path), n, dt)
    final = x0 + v * (n - 1) * dt
    assert out[-1], "no confirmed track"
    assert min(np.linalg.norm(x[:3] - final) for x in out[-1].values()) < 30.0
