"""Batched gating: all tracks against all measurements in one call (T09).

Backends, all returning (d2 (T, M), log_det (T,)) with log_det = ln|2 pi S|:
  "python"  per-track loop over ``gating.gate`` (the reference)
  "numpy"   batched Cholesky + triangular solves
  "cpp"     the optional nanobind extension ``swarmtrack_cpp`` (cpp/)
"auto" picks "cpp" when the extension is importable and "numpy" otherwise, so the
package works without a compiler. See docs/notes/cpp_acceleration.md.
"""

import numpy as np

from swarmtrack.association.gating import gate
from swarmtrack.core.angles import wrap_components

try:
    from swarmtrack_cpp import gate_all as _gate_all_cpp

    HAVE_CPP = True
except ImportError:  # extension not built: NumPy fallback
    _gate_all_cpp = None
    HAVE_CPP = False

LOG_2PI = np.log(2 * np.pi)


def gate_all_python(Z, z_pred, S, angle_idx):
    """Reference: the per-track, per-measurement loop."""
    T, M = len(z_pred), len(Z)
    d2 = np.zeros((T, M))
    log_det = np.zeros(T)
    for i in range(T):
        if M:
            d2[i] = gate(Z, z_pred[i], S[i], np.inf, angle_idx)[0]
        log_det[i] = np.linalg.slogdet(2 * np.pi * S[i])[1]
    return d2, log_det


def gate_all_numpy(Z, z_pred, S, angle_idx):
    """All pairs at once: residuals (T, M, n), one Cholesky per track, batched solves."""
    n = Z.shape[1] if Z.ndim == 2 else z_pred.shape[1]
    L = np.linalg.cholesky(S)
    log_det = 2 * np.log(np.diagonal(L, axis1=1, axis2=2)).sum(axis=1) + n * LOG_2PI
    if len(Z) == 0:
        return np.zeros((len(z_pred), 0)), log_det
    Y = wrap_components(Z[None, :, :] - z_pred[:, None, :], angle_idx)
    W = np.linalg.solve(L, Y.transpose(0, 2, 1))  # (T, n, M)
    return np.einsum("tnm,tnm->tm", W, W), log_det


def gate_all_cpp(Z, z_pred, S, angle_idx):
    if not HAVE_CPP:
        raise ImportError("swarmtrack_cpp is not installed (uv sync --group cpp)")
    n = z_pred.shape[1]
    angle = np.zeros(n, dtype=bool)
    angle[list(angle_idx)] = True
    return _gate_all_cpp(
        np.ascontiguousarray(Z, dtype=float).reshape(-1, n),
        np.ascontiguousarray(z_pred, dtype=float),
        np.ascontiguousarray(S, dtype=float),
        angle,
    )


BACKENDS = {"python": gate_all_python, "numpy": gate_all_numpy, "cpp": gate_all_cpp}


def resolve(backend):
    """Backend name -> function; "auto" = cpp if available, else numpy."""
    if backend == "auto":
        backend = "cpp" if HAVE_CPP else "numpy"
    if backend not in BACKENDS:
        raise ValueError(f"unknown gate kernel {backend!r}; expected auto/python/numpy/cpp")
    return BACKENDS[backend]
