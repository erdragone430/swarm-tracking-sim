import numpy as np
from dataclasses import replace
from swarmtrack.estimation.ekf import ExtendedKalmanFilter
from swarmtrack.estimation.ukf import UnscentedKalmanFilter
from swarmtrack.experiments.runner import Config, run_many, summarize


def paired(cfg, n_runs=100, seed=0):
    res_a = run_many(replace(cfg, filter_cls=ExtendedKalmanFilter), n_runs, seed)
    res_b = run_many(replace(cfg, filter_cls=UnscentedKalmanFilter), n_runs, seed)
    for key in ["ospa", "rmse", "id_switches", "continuity"]:
        d = np.array([b[key] - a[key] for a, b in zip(res_a, res_b)])
        n = np.sum(~np.isnan(d))
        mean = np.nanmean(d)
        ci = 1.96 * np.nanstd(d, ddof=1) / np.sqrt(n)  # ci = 1.96 * std(d, ddof=1) / sqrt(n)
        print(f"  {key}: UKF-EKF = {mean:+.2f} ± {ci:.2f}")

cfg_ekf = Config()
cfg_ukf = replace(Config(), filter_cls=UnscentedKalmanFilter)

res_ekf = run_many(cfg_ekf, n_runs=50, seed=0)
res_ukf = run_many(cfg_ukf, n_runs=50, seed=0)



scenarios = {
    "base":        Config(),
    "high noise": replace(Config(), sigma_ang=0.05),
    "flyby":      replace(Config(), birth_pos=(3000, 2000, 500), birth_vel=(-60, -40, 0)),
}
for name, cfg in scenarios.items():
    print(name)
    paired(cfg)
