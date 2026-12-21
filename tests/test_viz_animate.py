import numpy as np

from swarmtrack.experiments.runner import Config, run_once, simulate
from swarmtrack.sensing.radar_sensor import RadarSensor
from swarmtrack.viz.animate import animate, ellipse_params


def test_ellipse_from_cov():
    P = np.array([[400.0, 0.0], [0.0, 100.0]])
    w, h, ang = ellipse_params(P, n_sigma=2.0)
    assert np.isclose(w, 2 * 2 * 20.0) and np.isclose(h, 2 * 2 * 10.0)
    assert np.isclose(abs(ang) % 180, 0.0)
    R = np.array([[np.cos(0.5), -np.sin(0.5)], [np.sin(0.5), np.cos(0.5)]])
    w2, h2, ang2 = ellipse_params(R @ P @ R.T)
    assert np.isclose(w2, w) and np.isclose(h2, h)
    assert np.isclose(np.radians(ang2) % np.pi, 0.5)


def test_record_does_not_change_metrics():
    cfg = Config(n_steps=40)
    metrics, history = simulate(cfg, 3, record=True)
    assert metrics == run_once(cfg, 3)
    assert len(history) == 41 and {"truth", "Z", "origin", "tracks", "match"} <= set(history[0])


def test_animation_renders(tmp_path):
    cfg = Config(n_steps=40)
    _, history = simulate(cfg, 3, record=True)
    sensor = RadarSensor(cfg.sigma_r, cfg.sigma_ang, cfg.sigma_ang)
    out = animate(history[20:25], sensor, tmp_path / "a.gif", title="test")
    assert out.stat().st_size > 1000
