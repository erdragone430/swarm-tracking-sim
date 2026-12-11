import numpy as np
from scipy.stats import chi2
import matplotlib.pyplot as plt

from swarmtrack.estimation.ekf import ExtendedKalmanFilter
from swarmtrack.estimation.models import cv_F, cv_Q
from swarmtrack.sensing.radar_sensor import RadarSensor
from swarmtrack.sensing.scan import generate_scan
from swarmtrack.tracking.tracker import Tracker
from swarmtrack.world.targets import simulate_scenario
from swarmtrack.metrics.ospa import ospa
from swarmtrack.metrics.matching import match_truth_to_tracks
from swarmtrack.metrics.tracking_metrics import continuity, id_switches, rmse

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
alive_hist, match_hist, errors = [], [], []
for k in range(N_STEPS + 1):
    # One radar scan: detections (with misses) plus clutter
    Z, _ = generate_scan(
        sensor, targets, k, pd=0.9, clutter_rate=3.0,
        bounds=(500.0, 8000.0, 0.0, 1.0), rng=rng,
    )
    tracker.step(Z)

    truth_pos = {t.id: t.state_at(k)[:3] for t in targets if t.state_at(k) is not None}
    track_pos = {tr.id: tr.kf.x[:3] for tr in tracker.confirmed()}
    m = match_truth_to_tracks(truth_pos, track_pos, d_max=100.0)

    alive_hist.append(set(truth_pos))
    match_hist.append(m)
    errors += [np.linalg.norm(truth_pos[a] - track_pos[b]) for a, b in m.items()]

    X = np.array(list(truth_pos.values())).reshape(-1, 3)
    Y = np.array(list(track_pos.values())).reshape(-1, 3)
    ospa_values.append(ospa(X, Y, c=100.0, p=1))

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
cont = continuity(alive_hist, match_hist)
print(f"mean OSPA        = {np.mean(ospa_values):.1f} m")
print(f"position RMSE    = {rmse(errors):.1f} m   (matched pairs only)")
print(f"ID switches      = {id_switches(match_hist)}")
for tid, c in sorted(cont.items()):
    print(f"continuity target {tid} = {c:.2f}")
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
