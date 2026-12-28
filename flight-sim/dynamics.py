"""Six-degree-of-freedom rigid-body aircraft dynamics.

The simulator uses NED inertial coordinates and body axes x-forward,
y-right, z-down.  The quaternion is body-to-NED in ``(w, x, y, z)`` order.
The equations integrated here are:

* ``pos_dot = R_body_to_NED @ vel_body``
* ``vel_dot = -omega cross vel + (F_aero + F_thrust + F_gravity) / mass``
* ``J @ omega_dot = M - omega cross (J @ omega)``
* ``q_dot = 0.5 * q Hamilton-product [0, p, q, r]``

This is an educational rigid-body model, not a flight-certified model.
"""

from typing import Any, Dict, Tuple

import numpy as np

from aerodynamics import Aircraft, aero_forces_moments
from atmosphere import GRAVITY_M_S2, isa
from integrator import rk4_state, unpack_state

__all__ = ["step_6dof", "quat_to_euler", "quat_to_rotmat"]

QUATERNION_EPSILON = 1e-12


def _normalise_quaternion(quat: np.ndarray) -> np.ndarray:
    """Return a finite unit quaternion or raise for an unusable one."""
    q = np.asarray(quat, dtype=np.float64)
    if q.shape != (4,) or not np.all(np.isfinite(q)):
        raise ValueError("quat must be a finite 4-element vector")
    norm = float(np.linalg.norm(q))
    if norm < QUATERNION_EPSILON:
        raise ValueError("quat norm is too small to define an attitude")
    return q / norm


def _validate_state(state: Dict[str, Any]) -> Dict[str, np.ndarray]:
    """Validate and defensively copy the required state arrays."""
    required = ("pos", "vel", "quat", "omega")
    missing = [key for key in required if key not in state]
    if missing:
        raise ValueError(f"state missing required keys: {', '.join(missing)}")

    result: Dict[str, np.ndarray] = {}
    shapes = {"pos": (3,), "vel": (3,), "quat": (4,), "omega": (3,)}
    for key, shape in shapes.items():
        try:
            value = np.asarray(state[key], dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"state['{key}'] must be numeric") from exc
        if value.shape != shape:
            raise ValueError(f"state['{key}'] must have shape {shape}, got {value.shape}")
        if not np.all(np.isfinite(value)):
            raise ValueError(f"state['{key}'] must contain only finite values")
        result[key] = value.copy()
    result["quat"] = _normalise_quaternion(result["quat"])
    return result


def _validate_controls(controls: Dict[str, Any]) -> Dict[str, float]:
    """Clamp the four normalized controls and reject non-finite values."""
    required = ("aileron", "elevator", "rudder", "throttle")
    missing = [key for key in required if key not in controls]
    if missing:
        raise ValueError(f"controls missing required keys: {', '.join(missing)}")
    result: Dict[str, float] = {}
    for key in required:
        value = float(controls[key])
        if not np.isfinite(value):
            raise ValueError(f"controls['{key}'] must be finite")
        result[key] = float(np.clip(value, -1.0, 1.0))
    result["throttle"] = float(np.clip(result["throttle"], 0.0, 1.0))
    return result


def _hamilton_product(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Return the Hamilton product of two ``(w, x, y, z)`` quaternions."""
    w1, x1, y1, z1 = left
    w2, x2, y2, z2 = right
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def quat_to_rotmat(quat: np.ndarray) -> np.ndarray:
    """Return the body-to-NED rotation matrix for quaternion ``(w, x, y, z)``."""
    w, x, y, z = _normalise_quaternion(quat)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def quat_to_euler(quat: np.ndarray) -> Tuple[float, float, float]:
    """Convert body-to-NED quaternion to roll, pitch, yaw in radians.

    Pitch uses a clipped ``asin`` argument.  Yaw is wrapped to ``[-pi, pi]``.
    """
    w, x, y, z = _normalise_quaternion(quat)
    roll = float(np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))
    pitch_argument = np.clip(2 * (w * y - z * x), -1.0, 1.0)
    pitch = float(np.arcsin(pitch_argument))
    yaw = float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    yaw = float((yaw + np.pi) % (2 * np.pi) - np.pi)
    return roll, pitch, yaw


def _derivative(vector: np.ndarray, controls: Dict[str, float], aircraft: Aircraft) -> np.ndarray:
    """Evaluate the 13-element state derivative at one RK4 substep."""
    state = unpack_state(vector)
    state["quat"] = _normalise_quaternion(state["quat"])
    altitude_m = -float(state["pos"][2])
    atmosphere = isa(altitude_m)
    forces_aero, moments_aero = aero_forces_moments(
        state, controls, aircraft, atmosphere
    )

    rotation = quat_to_rotmat(state["quat"])
    gravity_ned = np.array([0.0, 0.0, GRAVITY_M_S2], dtype=np.float64)
    gravity_body = rotation.T @ gravity_ned
    thrust_body = np.array(
        [controls["throttle"] * aircraft.max_thrust_N, 0.0, 0.0], dtype=np.float64
    )
    total_force = forces_aero + thrust_body + aircraft.mass * gravity_body
    omega = state["omega"]
    velocity = state["vel"]
    velocity_dot = -np.cross(omega, velocity) + total_force / aircraft.mass
    position_dot = rotation @ velocity
    angular_momentum = aircraft.inertia_matrix @ omega
    omega_dot = np.linalg.solve(
        aircraft.inertia_matrix, moments_aero - np.cross(omega, angular_momentum)
    )
    quat_dot = 0.5 * _hamilton_product(
        state["quat"], np.array([0.0, omega[0], omega[1], omega[2]])
    )

    derivative = np.concatenate([position_dot, velocity_dot, quat_dot, omega_dot])
    if not np.all(np.isfinite(derivative)):
        raise FloatingPointError("dynamics derivative contains non-finite values")
    return derivative


def step_6dof(
    state: Dict[str, Any], controls: Dict[str, Any], aircraft: Aircraft, dt: float
) -> Dict[str, np.ndarray]:
    """Advance one state by ``dt`` seconds using fourth-order Runge-Kutta.

    The input state and controls are never mutated.  Intermediate quaternion
    values are normalized inside each derivative evaluation and the returned
    quaternion is normalized and sign-continuous with the input quaternion.
    """
    if not np.isfinite(float(dt)) or float(dt) <= 0.0:
        raise ValueError(f"dt must be a finite positive number, got {dt!r}")
    current = _validate_state(state)
    normalized_controls = _validate_controls(controls)
    next_state = rk4_state(
        lambda vector: _derivative(vector, normalized_controls, aircraft), current, float(dt)
    )
    next_state["quat"] = _normalise_quaternion(next_state["quat"])
    if float(np.dot(next_state["quat"], current["quat"])) < 0.0:
        next_state["quat"] *= -1.0
    for key, value in next_state.items():
        if not np.all(np.isfinite(value)):
            raise FloatingPointError(f"step_6dof returned non-finite {key}")
        next_state[key] = value.copy()
    return next_state
