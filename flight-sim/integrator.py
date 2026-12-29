"""
integrator.py — Numerical integration routines and state vector packing.

Provides a generic vector 4th-order Runge-Kutta integrator (rk4),
and packing/unpacking helpers to interface with the 6DOF state dictionary.
"""

from typing import Callable, Dict, Any
import numpy as np

__all__ = [
    "rk4",
    "pack_state",
    "unpack_state",
    "rk4_state",
]


def rk4(
    f: Callable[[np.ndarray], np.ndarray],
    y: np.ndarray,
    dt: float
) -> np.ndarray:
    """
    Generic 4th-order Runge-Kutta integrator for vector state.

    y_{n+1} = y_n + (dt / 6) * (k1 + 2*k2 + 2*k3 + k4)
    where:
      k1 = f(y_n)
      k2 = f(y_n + 0.5 * dt * k1)
      k3 = f(y_n + 0.5 * dt * k2)
      k4 = f(y_n + dt * k3)

    Parameters:
        f: Callable mapping 1D state array to state derivative array of same shape.
        y: Current 1D state array.
        dt: Integration time step (seconds).

    Returns:
        Next state vector (same shape as y).

    Raises:
        FloatingPointError: If any intermediate or final stage produces non-finite values.
        ValueError: If y is not a 1D numpy array.
    """
    y0 = np.asarray(y, dtype=np.float64)
    if y0.ndim != 1:
        raise ValueError(f"State y must be a 1D array, got shape {y0.shape}")
    if not np.all(np.isfinite(y0)):
        raise FloatingPointError("Initial state y contains NaN or Inf.")

    k1 = np.asarray(f(y0), dtype=np.float64)
    if k1.shape != y0.shape or not np.all(np.isfinite(k1)):
        raise FloatingPointError("k1 derivative evaluation returned non-finite values or incorrect shape.")

    y_k2 = y0 + 0.5 * dt * k1
    k2 = np.asarray(f(y_k2), dtype=np.float64)
    if k2.shape != y0.shape or not np.all(np.isfinite(k2)):
        raise FloatingPointError("k2 derivative evaluation returned non-finite values or incorrect shape.")

    y_k3 = y0 + 0.5 * dt * k2
    k3 = np.asarray(f(y_k3), dtype=np.float64)
    if k3.shape != y0.shape or not np.all(np.isfinite(k3)):
        raise FloatingPointError("k3 derivative evaluation returned non-finite values or incorrect shape.")

    y_k4 = y0 + dt * k3
    k4 = np.asarray(f(y_k4), dtype=np.float64)
    if k4.shape != y0.shape or not np.all(np.isfinite(k4)):
        raise FloatingPointError("k4 derivative evaluation returned non-finite values or incorrect shape.")

    y_next = y0 + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    if not np.all(np.isfinite(y_next)):
        raise FloatingPointError("RK4 final state contains non-finite values.")

    return y_next


def pack_state(state: Dict[str, Any]) -> np.ndarray:
    """
    Pack 6DOF state dictionary into canonical 13-element flat vector.
    Layout: [pos(3), vel(3), quat(4), omega(3)]
    """
    required = ("pos", "vel", "quat", "omega")
    for key in required:
        if key not in state:
            raise ValueError(f"State dictionary missing required key: '{key}'")

    pos = np.asarray(state["pos"], dtype=np.float64)
    vel = np.asarray(state["vel"], dtype=np.float64)
    quat = np.asarray(state["quat"], dtype=np.float64)
    omega = np.asarray(state["omega"], dtype=np.float64)

    if pos.shape != (3,):
        raise ValueError(f"pos must have shape (3,), got {pos.shape}")
    if vel.shape != (3,):
        raise ValueError(f"vel must have shape (3,), got {vel.shape}")
    if quat.shape != (4,):
        raise ValueError(f"quat must have shape (4,), got {quat.shape}")
    if omega.shape != (3,):
        raise ValueError(f"omega must have shape (3,), got {omega.shape}")

    if not (np.all(np.isfinite(pos)) and np.all(np.isfinite(vel)) and
            np.all(np.isfinite(quat)) and np.all(np.isfinite(omega))):
        raise FloatingPointError("State contains non-finite values.")

    return np.concatenate([pos, vel, quat, omega])


def unpack_state(vec: np.ndarray) -> Dict[str, np.ndarray]:
    """
    Unpack 13-element flat vector back into a 6DOF state dictionary.
    Returns copies of arrays.
    """
    vec = np.asarray(vec, dtype=np.float64)
    if vec.shape != (13,):
        raise ValueError(f"Packed vector must have shape (13,), got {vec.shape}")
    if not np.all(np.isfinite(vec)):
        raise FloatingPointError("Packed vector contains non-finite values.")

    return {
        "pos": vec[0:3].copy(),
        "vel": vec[3:6].copy(),
        "quat": vec[6:10].copy(),
        "omega": vec[10:13].copy(),
    }


def rk4_state(
    derivative_fn: Callable[[np.ndarray], np.ndarray],
    state: Dict[str, Any],
    dt: float
) -> Dict[str, np.ndarray]:
    """
    Wrapper integrating a state dictionary over dt using vector rk4.
    """
    y0 = pack_state(state)
    y_next = rk4(derivative_fn, y0, dt)
    return unpack_state(y_next)
