import numpy as np
import pytest
from scipy.stats import chi2

from swarmtrack.estimation.ekf import ExtendedKalmanFilter
from swarmtrack.estimation.models import cv_F, cv_Q
from swarmtrack.sensing.camera import CameraSensor, direction, triangulate, triangulation_cov
from swarmtrack.tracking.initiation import TriangulationInitiator
from swarmtrack.tracking.tracker import Tracker

# Two cameras on the ground looking at the area around (4000, 3000, 1500)
CAM_A = CameraSensor(0.002, position=(0.0, 0.0, 0.0), boresight=(0.64, 0.28), id="camA")
CAM_B = CameraSensor(0.002, position=(8000.0, 0.0, 0.0), boresight=(2.5, 0.28), id="camB")
X = np.array([4000.0, 3000.0, 1500.0, 60.0, 40.0, 0.0])


@pytest.mark.parametrize("x", [X, X + [-3500, 2000, -1400, 0, 0, 0]])
def test_camera_h_jacobian_fd(x):
    h = 1e-3
    J = np.column_stack([(CAM_A.h(x + h * e) - CAM_A.h(x - h * e)) / (2 * h) for e in np.eye(6)])
    np.testing.assert_allclose(CAM_A.jacobian(x), J, rtol=1e-6, atol=1e-12)


def test_camera_fov():
    assert CAM_A.in_fov(X) and CAM_B.in_fov(X)
    assert not CAM_A.in_fov(np.array([-4000.0, -3000.0, 1500.0, 0, 0, 0]))  # behind
    assert not CAM_A.in_fov(np.array([4000.0, 3000.0, 13000.0, 0, 0, 0]))  # too high
    assert not CAM_A.in_fov(np.array([20000.0, 15000.0, 1500.0, 0, 0, 0]))  # too far
    rng = np.random.default_rng(0)
    cam = CameraSensor(0.002, boresight=(3.0, 0.2), fp_rate=50.0)
    Z = cam.clutter(rng)
    assert len(Z) > 20 and np.all(np.abs(Z[:, 1] - 0.2) <= np.pi / 4)
    assert np.all(np.abs((Z[:, 0] - 3.0 + np.pi) % (2 * np.pi) - np.pi) <= np.pi / 3)


def test_camera_cannot_initiate():
    assert not hasattr(CAM_A, "to_cartesian")
    tr = Tracker(
        CAM_A, cv_F(1.0), cv_Q(1.0, 0.5), ExtendedKalmanFilter, chi2.ppf(0.99, 2), np.eye(6)
    )
    tr.step(np.array([CAM_A.h(X)]))
    assert tr.tracks == []


def test_triangulation_two_cameras():
    p, miss, s, t = triangulate(CAM_A, CAM_A.h(X), CAM_B, CAM_B.h(X))
    np.testing.assert_allclose(p, X[:3], atol=1e-6)
    assert miss < 1e-6 and s > 0 and t > 0
    # Monte Carlo check of the linearized covariance
    rng = np.random.default_rng(1)
    pts = [
        triangulate(CAM_A, CAM_A.measure(X, rng), CAM_B, CAM_B.measure(X, rng))[0]
        for _ in range(4000)
    ]
    C = triangulation_cov(CAM_A, CAM_A.h(X), CAM_B, CAM_B.h(X))
    # entries ~100 m^2; MC std of a covariance entry ~ sqrt(117 * 79 / 4000) = 1.5
    np.testing.assert_allclose(np.cov(np.array(pts).T), C, rtol=0.1, atol=6.0)


def test_parallel_rays_do_not_triangulate():
    p, miss, s, _ = triangulate(
        CAM_A, (0.3, 0.1), CameraSensor(0.002, position=(0, 10, 0)), (0.3, 0.1)
    )
    assert np.isnan(s) and miss == np.inf


def _normalized_miss(za, zb):
    _, miss, s, t = triangulate(CAM_A, za, CAM_B, zb)
    return miss**2 / (s**2 * CAM_A.R[0, 0] + t**2 * CAM_B.R[0, 0])


def test_cross_camera_association_two_targets():
    # 60 m apart: the wrong pairs (ghosts) also pass the gate...
    x1, x2 = X, X + [60.0, -40.0, 0, 0, 0, 0]
    ini = TriangulationInitiator(CAM_A, CAM_B, 1.0, 0.5)
    Za = np.array([CAM_A.h(x1), CAM_A.h(x2)])
    Zb = np.array([CAM_B.h(x2), CAM_B.h(x1)])  # other order
    assert _normalized_miss(Za[0], Zb[0]) < ini.gamma
    assert _normalized_miss(Za[1], Zb[1]) < ini.gamma
    # ...but the assignment picks the exact intersections
    assert sorted(ini.pair(Za, Zb)) == [(0, 1), (1, 0)]


def test_ghost_pair_rejected_by_gate():
    # 360 m apart: the ghost rays miss each other by ~95 m, far outside the gate
    x2 = X + [300.0, -200.0, 0, 0, 0, 0]
    ini = TriangulationInitiator(CAM_A, CAM_B, 1.0, 0.5)
    Za, Zb = np.array([CAM_A.h(X)]), np.array([CAM_B.h(x2)])  # only the wrong partner
    assert _normalized_miss(Za[0], Zb[0]) > ini.gamma
    assert ini.pair(Za, Zb) == []


def test_triangulation_initiator_starts_a_track_after_two_frames():
    ini = TriangulationInitiator(CAM_A, CAM_B, 1.0, 0.5)
    out = []
    for k in range(2):
        x = cv_F(float(k)) @ X
        assert ini.step(np.array([CAM_A.h(x)]), CAM_A) == []
        out = ini.step(np.array([CAM_B.h(x)]), CAM_B)
    ((x0, P0),) = out
    np.testing.assert_allclose(x0, cv_F(1.0) @ X, atol=1e-3)
    assert np.all(np.linalg.eigvalsh(P0) > 0)


def test_direction_is_unit():
    assert np.isclose(np.linalg.norm(direction(0.3, -0.2)), 1.0)


# ---- integration -------------------------------------------------------------------
LOOK = (5500.0, 4000.0, 1500.0)  # middle of the target area


def camera_config(position, sigma=0.001):
    """A camera at ``position`` aimed at the middle of the target area."""
    from swarmtrack.experiments.runner import SensorConfig

    d = np.subtract(LOOK, position)
    bore = (float(np.arctan2(d[1], d[0])), float(np.arctan2(d[2], np.hypot(d[0], d[1]))))
    return SensorConfig(kind="camera", position=position, boresight=bore, sigma_ang=sigma)


def test_radar_plus_camera_end_to_end():
    from swarmtrack.experiments.runner import Config, SensorConfig, run_once

    cfg = Config(n_steps=40, sensors=(SensorConfig(), camera_config((8000.0, -2000.0, 0.0))))
    r = run_once(cfg, 1)
    assert np.isfinite(r["ospa"]) and r["continuity"] > 0.5


def test_two_cameras_start_and_hold_tracks():
    from swarmtrack.experiments.runner import Config, run_many, summarize

    cams = (camera_config((0.0, 0.0, 0.0)), camera_config((8000.0, -2000.0, 0.0)))
    s = summarize(run_many(Config(n_steps=60, sensors=cams), 10, 0))
    assert s["continuity"][0] > 0.7 and s["ospa"][0] < 60.0


@pytest.mark.slow
def test_fused_radar_camera_nees_is_consistent():
    from swarmtrack.experiments.runner import Config, SensorConfig, run_many, summarize

    cfg = Config(sensors=(SensorConfig(), camera_config((8000.0, -2000.0, 0.0))))
    m, _ = summarize(run_many(cfg, 200, 0, n_jobs=-1))["nees"]
    assert 5.0 < m < 7.5
