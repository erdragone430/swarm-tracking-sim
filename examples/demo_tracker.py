import numpy as np
from scipy.stats import chi2

from swarmtrack.estimation.ekf import ExtendedKalmanFilter
from swarmtrack.estimation.models import cv_F, cv_Q
from swarmtrack.sensing.radar_sensor import RadarSensor
from swarmtrack.sensing.scan import generate_scan
from swarmtrack.tracking.tracker import Tracker
from swarmtrack.world.targets import simulate_scenario

N_STEPS, DT, Q = 100, 1.0, 0.5
rng = np.random.default_rng(0)

# Ground truth: 3 targets that are born and die at random times
sensor = RadarSensor(sigma_r=20.0, sigma_az=0.005, sigma_el=0.005)
targets = simulate_scenario(3, N_STEPS, DT, Q, rng)

# Tracker: EKF per track, gating at 99%, GNN association
P0 = np.diag([50.0**2] * 3 + [100.0**2] * 3)
tracker = Tracker(
    sensor, cv_F(DT), cv_Q(DT, Q), ExtendedKalmanFilter,
    gamma=chi2.ppf(0.99, 3), P0=P0,
)

for k in range(N_STEPS + 1):
    # One radar scan: detections (with misses) plus clutter
    Z, _ = generate_scan(
        sensor, targets, k, pd=0.9, clutter_rate=3.0,
        bounds=(500.0, 8000.0, 0.0, 1.0), rng=rng,
    )
    tracker.step(Z)

    alive = sum(t.state_at(k) is not None for t in targets)
    if k % 10 == 0:
        print(
            f"k={k:3d}  targets alive={alive}  "
            f"confirmed tracks={len(tracker.confirmed())}  "
            f"total tracks={len(tracker.tracks)}"
        )
