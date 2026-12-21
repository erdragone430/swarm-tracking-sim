"""Load a ``Config`` from a TOML file (stdlib ``tomllib``)."""

import dataclasses
import tomllib
from pathlib import Path

from swarmtrack.estimation.ekf import ExtendedKalmanFilter
from swarmtrack.estimation.imm import ImmConfig
from swarmtrack.estimation.ukf import UnscentedKalmanFilter
from swarmtrack.experiments.runner import Config, DroneConfig, PlatformConfig, SensorConfig
from swarmtrack.world.targets import ManeuverConfig

# Names usable for ``filter_cls`` in config files. Class names are accepted too.
FILTERS = {"ekf": ExtendedKalmanFilter, "ukf": UnscentedKalmanFilter}


def _tup(v):
    return tuple(v) if isinstance(v, list) else v


def _sensor(d):
    return SensorConfig(**{k: _tup(v) for k, v in d.items()})


def config_from_dict(values):
    """Build a Config from plain values; unknown keys raise ValueError."""
    fields = {f.name: f for f in dataclasses.fields(Config)}
    unknown = sorted(set(values) - set(fields))
    if unknown:
        raise ValueError(f"unknown config keys {unknown}; valid keys: {sorted(fields)}")
    kwargs = {}
    for key, value in values.items():
        if key == "filter_cls":
            by_name = FILTERS | {cls.__name__: cls for cls in FILTERS.values()}
            if value not in by_name:
                raise ValueError(f"unknown filter {value!r}; expected one of {sorted(by_name)}")
            value = by_name[value]
        elif key == "sensors" and isinstance(value, list):
            value = tuple(_sensor(d) for d in value)
        elif key == "platforms" and isinstance(value, list):
            value = tuple(
                PlatformConfig(
                    **{
                        k: tuple(_sensor(s) for s in v)
                        if k == "sensors"
                        else DroneConfig(**{a: _tup(b) for a, b in v.items()})
                        if k == "drone"
                        else _tup(v)
                        for k, v in d.items()
                    }
                )
                for d in value
            )
        elif key == "imm" and isinstance(value, dict):
            value = ImmConfig(
                **{k: tuple(v) if isinstance(v, list) else v for k, v in value.items()}
            )
        elif key == "maneuver" and isinstance(value, dict):
            value = ManeuverConfig(
                **{k: tuple(v) if isinstance(v, list) else v for k, v in value.items()}
            )
        elif isinstance(value, list):
            value = tuple(value)
        elif fields[key].type is float and isinstance(value, int):
            value = float(value)
        kwargs[key] = value
    return Config(**kwargs)


def load_config(path):
    """Config from a TOML file whose top-level keys are Config fields."""
    with open(Path(path), "rb") as f:
        return config_from_dict(tomllib.load(f))
