"""Parametric scenarios for swarm-scale studies (T15)."""

from dataclasses import replace

import numpy as np

from swarmtrack.experiments.runner import (
    Config,
    DecentralizedConfig,
    DroneConfig,
    PlatformConfig,
    SensorConfig,
)

# Link quality levels: (comm_range [m], dropout)
COMM = {"perfect": (float("inf"), 0.0), "medium": (10_000.0, 0.2), "poor": (6_000.0, 0.5)}


def swarm(base=None, n_drones=4, n_targets=6, comm="perfect", ring=6000.0, center=None):
    """A surveillance radar at the origin (every 5 steps) plus ``n_drones`` drones on a
    ring of radius ``ring`` around ``center`` (x, y; default: the target area), each with one
    precise one-beam radar and the information-driven controller.

    comm: "central" (one tracker with every sensor) or a key of COMM (one tracker per
    platform, CI fusion).
    """
    base = Config() if base is None else base
    cx, cy = base.birth_pos[:2] if center is None else center
    beam = SensorConfig(kind="radar", sigma_r=5.0, sigma_ang=0.001, capacity=1)
    drones = tuple(
        PlatformConfig(
            f"uav{i}",
            (cx + ring * np.cos(a), cy + ring * np.sin(a), 500.0),
            sensors=(beam,),
            drone=DroneConfig(controller="info"),
        )
        for i, a in enumerate(2 * np.pi * np.arange(n_drones) / n_drones)
    )
    surveillance = PlatformConfig("surveillance", sensors=(SensorConfig(period=5),))
    cfg = replace(base, n_targets=n_targets, platforms=(surveillance, *drones), sensors=None)
    if comm == "central":
        return replace(cfg, decentralized=None)
    comm_range, dropout = COMM[comm]
    return replace(cfg, decentralized=DecentralizedConfig(comm_range=comm_range, dropout=dropout))
