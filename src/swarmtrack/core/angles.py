import numpy as np


def wrap_angle(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def wrap_components(y, angle_idx):
    """Wrap the angular components ``angle_idx`` of y (last axis) to [-pi, pi), in place."""
    if angle_idx:
        idx = list(angle_idx)
        y[..., idx] = wrap_angle(y[..., idx])
    return y
