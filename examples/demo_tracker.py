import numpy as np
from scipy.stats import chi2
from matplotlib.pyplot as plt

from swarmtrack.estimation.ekf import ExtendedKalmanFilter
from swarmtrack.estimation.models import cv_F, cv_Q
from swarmtrack.sensing.radar_sensor import RadarSensor
from swarmtrack.sensing.scan import generate_scan
from swarmtrack.tracking.tracker import Tracker
from swarmtrack.world.targets import simulate_scenario
from swarmtrack.metrics.ospa import ospa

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

ospa_values = []

for k in range(N_STEPS + 1):
    # One radar scan: detections (with misses) plus clutter
    Z, _ = generate_scan(
        sensor, targets, k, pd=0.9, clutter_rate=3.0,
        bounds=(500.0, 8000.0, 0.0, 1.0), rng=rng,
    )
    tracker.step(Z)

    X = np.array([t.state_at(k)[:3] for t in targets if t.state_at(k) is not None]).reshape(-1, 3)
    Y = np.array([tr.kf.x[:3] for tr in tracker.confirmed()]).reshape(-1, 3)
    ospa_values.append(ospa(X,Y, c=100.0, p=1))

    alive = sum(t.state_at(k) is not None for t in targets)
    if k % 10 == 0:
        print(
            f"k={k:3d}  targets alive={alive}  "
            f"confirmed tracks={len(tracker.confirmed())}  "
            f"total tracks={len(tracker.tracks)}"
        )

print(f"mean OSPA = {np.mean(ospa_values):.1f} m")
print(f"max  OSPA = {np.max(ospa_values):.1f} m")
alive_counts = [sum(t.state_at(k) is not None for t in targets) for k in range(N_STEPS + 1)]

fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(ospa_values, label="OSPA (m)")
ax.set_xlabel("step k")
ax.set_ylabel("OSPA [m]")
ax2 = ax.twinx()
ax2.step(range(N_STEPS + 1), alive_counts, color="gray", alpha=0.5, label="targets alive")
ax2.set_ylabel("targets alive")
ax.set_title("OSPA over time")
fig.tight_layout()
fig.savefig("docs/ospa_demo.png", dpi=150)
print("saved docs/ospa_demo.png")
