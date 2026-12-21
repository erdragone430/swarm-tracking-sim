from dataclasses import replace

import numpy as np

from swarmtrack.estimation.ekf import ExtendedKalmanFilter
from swarmtrack.estimation.ukf import UnscentedKalmanFilter
from swarmtrack.experiments.runner import Config, mean_ci, run_many


def paired(cfg, n_runs=100, seed=0):
    res_a = run_many(replace(cfg, filter_cls=ExtendedKalmanFilter), n_runs, seed)
    res_b = run_many(replace(cfg, filter_cls=UnscentedKalmanFilter), n_runs, seed)
    for key in ["ospa", "rmse", "id_switches", "continuity"]:
        d = np.array([b[key] - a[key] for a, b in zip(res_a, res_b, strict=True)])
        mean, ci, _ = mean_ci(d)
        print(f"  {key}: UKF-EKF = {mean:+.2f} ± {ci:.2f}")


scenarios = {
    "base": Config(),
    "high noise": replace(Config(), sigma_ang=0.05),
    "flyby": replace(Config(), birth_pos=(3000, 2000, 500), birth_vel=(-60, -40, 0)),
}
for name, cfg in scenarios.items():
    print(name)
    paired(cfg)
