import numpy as np
from scipy.stats import chi2

from swarmtrack.estimation.ekf import ExtendedKalmanFilter
from swarmtrack.estimation.kalman import KalmanFilter
from swarmtrack.estimation.models import cv_F, cv_Q
from swarmtrack.experiments.runner import Config, SensorConfig, run_once, simulate
from swarmtrack.tracking.tracker import Tracker

H_POS = np.hstack([np.eye(3), np.zeros((3, 3))])
X0 = np.array([4000.0, 3000.0, 1500.0, 60.0, 40.0, 0.0])
P0 = np.diag([50.0**2] * 3 + [100.0**2] * 3)


class PositionSensor:
    """Linear sensor z = position + v (test double implementing the Sensor protocol)."""

    dim_z, angle_idx, pd = 3, (), 1.0

    def __init__(self, sigma, id="pos"):
        self.R, self.id, self.position = sigma**2 * np.eye(3), id, np.zeros(3)

    def h(self, x):
        return x[:3].copy()

    def jacobian(self, x):
        return H_POS

    def in_fov(self, x):
        return True

    def to_cartesian(self, z):
        return z


def test_sequential_update_equals_stacked_update():
    rng = np.random.default_rng(0)
    R1, R2 = np.diag([4.0, 9.0, 1.0]), np.diag([25.0, 1.0, 16.0])
    z1, z2 = X0[:3] + rng.normal(0, 2, 3), X0[:3] + rng.normal(0, 3, 3)
    seq = KalmanFilter(X0, P0)
    seq.update(z1, H_POS, R1)
    seq.update(z2, H_POS, R2)
    joint = KalmanFilter(X0, P0)
    R = np.block([[R1, np.zeros((3, 3))], [np.zeros((3, 3)), R2]])
    joint.update(np.concatenate([z1, z2]), np.vstack([H_POS, H_POS]), R)
    np.testing.assert_allclose(seq.x, joint.x, atol=1e-9)
    np.testing.assert_allclose(seq.P, joint.P, atol=1e-9)


def test_variable_dt_predict_composes():
    # F composes exactly. Q does not: cv_Q is the piecewise-constant (per-step)
    # acceleration model, so Q(dt1) then Q(dt2) is not Q(dt1 + dt2); see the note.
    np.testing.assert_allclose(cv_F(0.4) @ cv_F(0.6), cv_F(1.0), atol=1e-12)
    tr = Tracker(
        PositionSensor(5.0),
        cv_F(1.0),
        cv_Q(1.0, 0.5),
        ExtendedKalmanFilter,
        chi2.ppf(0.99, 3),
        P0,
        motion=lambda dt: (cv_F(dt), cv_Q(dt, 0.5)),
    )
    tr.step(np.array([X0[:3]]), t=0.0)
    x = tr.tracks[0].kf.x.copy()
    tr.advance(0.0)  # same time: no prediction
    np.testing.assert_array_equal(tr.tracks[0].kf.x, x)


def _track_after(schedule, Zs):
    """Run a tracker over one target's measurements with the given sensor per step."""
    tr = Tracker(
        None,
        cv_F(1.0),
        cv_Q(1.0, 0.5),
        ExtendedKalmanFilter,
        chi2.ppf(0.99, 3),
        P0,
        motion=lambda dt: (cv_F(dt), cv_Q(dt, 0.5)),
    )
    for k, z in enumerate(Zs):
        tr.step(z[None, :], sensor=schedule(k), t=float(k))
    (track,) = tr.tracks
    return track.kf.x, track.kf.P


def test_two_half_rate_sensors_equal_one_full_rate():
    rng = np.random.default_rng(1)
    xs = [X0]
    for _ in range(20):
        xs.append(cv_F(1.0) @ xs[-1])
    Zs = [x[:3] + rng.normal(0, 5, 3) for x in xs]
    one = PositionSensor(5.0, "a")
    a, b = PositionSensor(5.0, "a"), PositionSensor(5.0, "b")
    x1, P1 = _track_after(lambda k: one, Zs)
    x2, P2 = _track_after(lambda k: a if k % 2 == 0 else b, Zs)
    np.testing.assert_allclose(x1, x2, atol=1e-9)
    np.testing.assert_allclose(P1, P2, atol=1e-9)


TWO_RADARS = (SensorConfig(), SensorConfig(position=(8000.0, 0.0, 0.0)))


def test_scan_tagging_follows_period_and_offset():
    alt = (SensorConfig(period=2), SensorConfig(position=(8000.0, 0.0, 0.0), period=2, offset=1))
    _, hist = simulate(Config(n_steps=40, sensors=alt), 0, record=True)
    for h in hist:
        ((sid, t, _, _),) = h["scans"]  # exactly one scan per step
        assert sid == ("radar0" if h["k"] % 2 == 0 else "radar1") and t == h["k"] * 1.0
    _, hist = simulate(Config(n_steps=40, sensors=TWO_RADARS), 0, record=True)
    assert all([s.sensor_id for s in h["scans"]] == ["radar0", "radar1"] for h in hist)


def test_one_default_sensor_equals_no_sensor_list():
    assert run_once(Config(n_steps=40, sensors=(SensorConfig(),)), 3) == run_once(
        Config(n_steps=40), 3
    )


def test_two_radars_end_to_end_and_crn():
    r = run_once(Config(n_steps=40, sensors=TWO_RADARS), 2)
    assert np.isfinite(r["ospa"])
    _, one = simulate(Config(n_steps=40), 2, record=True)
    _, two = simulate(Config(n_steps=40, sensors=TWO_RADARS), 2, record=True)
    for h1, h2 in zip(one, two, strict=True):
        assert h1["truth"].keys() == h2["truth"].keys()
        assert all(np.array_equal(h1["truth"][i], h2["truth"][i]) for i in h1["truth"])
        assert np.array_equal(h1["scans"][0].Z, h2["scans"][0].Z)  # radar0 unchanged


def test_sensors_from_toml_dict():
    from swarmtrack.experiments.config_io import config_from_dict

    cfg = config_from_dict({"sensors": [{}, {"position": [8000.0, 0.0, 0.0], "period": 2}]})
    assert cfg.sensors == (SensorConfig(), SensorConfig(position=(8000.0, 0.0, 0.0), period=2))
