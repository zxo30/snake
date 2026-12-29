"""
aerodynamics.py — Aerodynamic model and aircraft configuration for the 6DOF flight simulator.

Defines the Aircraft dataclass, air data computations (airspeed, alpha, beta),
and body-axis aerodynamic forces and moments based on linear coefficient models.
"""

from dataclasses import dataclass
from typing import Tuple, Dict, Any
import numpy as np
from atmosphere import Atmosphere

__all__ = [
    "Aircraft",
    "AirData",
    "compute_air_data",
    "aero_forces_moments",
    "default_aircraft",
]


@dataclass(frozen=True)
class AirData:
    """Container for air-relative velocity magnitude and aerodynamic angles."""
    speed: float
    alpha: float
    beta: float


@dataclass(frozen=True)
class Aircraft:
    """
    Immutable aircraft configuration and aerodynamic coefficient dataclass.
    """
    mass: float
    Ixx: float
    Iyy: float
    Izz: float
    Ixz: float
    wing_area: float
    span: float
    chord: float
    reference_point: np.ndarray  # shape (3,)
    max_thrust_N: float
    aileron_max_rad: float
    elevator_max_rad: float
    rudder_max_rad: float

    # Aerodynamic coefficients (linear model)
    CL0: float
    CL_alpha: float
    CL_elevator: float
    CD0: float
    k: float
    CY_beta: float
    CY_rudder: float
    Cl_beta: float
    Cl_aileron: float
    Cl_p: float
    Cl_r: float
    Cm0: float
    Cm_alpha: float
    Cm_q: float
    Cm_elevator: float
    Cn_beta: float
    Cn_rudder: float
    Cn_r: float

    def __post_init__(self) -> None:
        if self.mass <= 0.0:
            raise ValueError(f"Aircraft mass must be positive, got {self.mass}")
        if self.wing_area <= 0.0 or self.span <= 0.0 or self.chord <= 0.0:
            raise ValueError("Wing geometry dimensions must be positive.")
        if self.Ixx <= 0.0 or self.Iyy <= 0.0 or self.Izz <= 0.0:
            raise ValueError("Principal moments of inertia must be positive.")
        if self.max_thrust_N < 0.0:
            raise ValueError("Max thrust cannot be negative.")

        # Validate reference point shape
        ref = np.asarray(self.reference_point, dtype=np.float64)
        if ref.shape != (3,) or not np.all(np.isfinite(ref)):
            raise ValueError("reference_point must be a finite 3-element vector.")
        object.__setattr__(self, "reference_point", ref)

        # Validate inertia tensor is positive definite
        J = self.inertia_matrix
        try:
            np.linalg.cholesky(J)
        except Exception as e:
            raise ValueError(f"Inertia tensor must be positive definite: {e}")

    @property
    def inertia_matrix(self) -> np.ndarray:
        """Construct the 3x3 inertia tensor J with product of inertia Ixz."""
        return np.array([
            [self.Ixx, 0.0, -self.Ixz],
            [0.0, self.Iyy, 0.0],
            [-self.Ixz, 0.0, self.Izz]
        ], dtype=np.float64)


def default_aircraft() -> Aircraft:
    """
    Returns a default generic light aircraft parameter set (illustrative values).
    """
    return Aircraft(
        mass=1100.0,
        Ixx=1280.0,
        Iyy=1825.0,
        Izz=2667.0,
        Ixz=120.0,  # small positive product of inertia for coupling
        wing_area=16.2,
        span=10.9,
        chord=1.49,
        reference_point=np.zeros(3, dtype=np.float64),
        max_thrust_N=2200.0,
        aileron_max_rad=25.0 * np.pi / 180.0,
        elevator_max_rad=20.0 * np.pi / 180.0,
        rudder_max_rad=30.0 * np.pi / 180.0,
        # Aerodynamic coefficients
        CL0=0.3,
        CL_alpha=5.0,
        CL_elevator=0.4,
        CD0=0.03,
        k=0.05,
        CY_beta=-0.2,
        CY_rudder=0.15,
        Cl_beta=-0.1,
        Cl_aileron=0.2,
        Cl_p=-0.5,
        Cl_r=0.1,
        Cm0=0.05,
        Cm_alpha=-0.6,
        Cm_q=-15.0,
        Cm_elevator=-1.2,
        Cn_beta=0.12,
        Cn_rudder=-0.1,
        Cn_r=-0.2
    )


def compute_air_data(vel: np.ndarray, low_speed_threshold: float = 1e-3) -> AirData:
    """
    Compute true airspeed (V), angle of attack (alpha), and sideslip (beta)
    from body velocity vector [u, v, w].

    Equations:
    V = sqrt(u^2 + v^2 + w^2)
    alpha = atan2(w, u)
    beta = asin(clip(v / V, -1, 1))
    """
    vel = np.asarray(vel, dtype=np.float64)
    if vel.shape != (3,) or not np.all(np.isfinite(vel)):
        raise ValueError("Velocity vector must be a finite 3-element array.")

    u, v, w = vel[0], vel[1], vel[2]
    speed = float(np.linalg.norm(vel))

    if speed < low_speed_threshold:
        return AirData(speed=0.0, alpha=0.0, beta=0.0)

    alpha = float(np.arctan2(w, u))
    beta = float(np.arcsin(np.clip(v / speed, -1.0, 1.0)))
    return AirData(speed=speed, alpha=alpha, beta=beta)


def aero_forces_moments(
    state: Dict[str, Any],
    controls: Dict[str, float],
    aircraft: Aircraft,
    atm: Atmosphere
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Calculate body-axis aerodynamic force vector (3,) and moment vector (3,).

    Model equations:
    q_inf = 0.5 * rho * V^2
    CL = CL0 + CL_alpha * alpha + CL_elevator * elevator
    CD = CD0 + k * CL^2
    CY = CY_beta * beta + CY_rudder * rudder
    Cl = Cl_beta * beta + Cl_aileron * aileron + Cl_p * p * b/(2V) + Cl_r * r * b/(2V)
    Cm = Cm0 + Cm_alpha * alpha + Cm_q * q * c/(2V) + Cm_elevator * elevator
    Cn = Cn_beta * beta + Cn_rudder * rudder + Cn_r * r * b/(2V)

    Forces (body axes: X forward, Y right, Z down):
    X = -q_inf * S * CD
    Y = q_inf * S * CY
    Z = -q_inf * S * CL

    Moments:
    L = q_inf * S * b * Cl
    M = q_inf * S * c * Cm
    N = q_inf * S * b * Cn
    """
    vel = np.asarray(state.get("vel"), dtype=np.float64)
    omega = np.asarray(state.get("omega"), dtype=np.float64)

    ad = compute_air_data(vel)
    if ad.speed == 0.0:
        return np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64)

    # Clamp alpha and beta to numerical boundaries
    alpha = np.clip(ad.alpha, -np.deg2rad(45.0), np.deg2rad(45.0))
    beta = np.clip(ad.beta, -np.deg2rad(30.0), np.deg2rad(30.0))

    # Controls conversion to radians (clamped [-1, 1])
    aileron = np.clip(controls.get("aileron", 0.0), -1.0, 1.0) * aircraft.aileron_max_rad
    elevator = np.clip(controls.get("elevator", 0.0), -1.0, 1.0) * aircraft.elevator_max_rad
    rudder = np.clip(controls.get("rudder", 0.0), -1.0, 1.0) * aircraft.rudder_max_rad

    p, q, r = omega[0], omega[1], omega[2]
    b, c, S = aircraft.span, aircraft.chord, aircraft.wing_area
    rho = atm.density

    q_inf = 0.5 * rho * ad.speed ** 2

    # Nondimensional rate parameters
    p_hat = p * b / (2.0 * ad.speed)
    q_hat = q * c / (2.0 * ad.speed)
    r_hat = r * b / (2.0 * ad.speed)

    # Coefficients
    CL = aircraft.CL0 + aircraft.CL_alpha * alpha + aircraft.CL_elevator * elevator
    CD = aircraft.CD0 + aircraft.k * (CL ** 2)
    CY = aircraft.CY_beta * beta + aircraft.CY_rudder * rudder

    Cl = aircraft.Cl_beta * beta + aircraft.Cl_aileron * aileron + aircraft.Cl_p * p_hat + aircraft.Cl_r * r_hat
    Cm = aircraft.Cm0 + aircraft.Cm_alpha * alpha + aircraft.Cm_q * q_hat + aircraft.Cm_elevator * elevator
    Cn = aircraft.Cn_beta * beta + aircraft.Cn_rudder * rudder + aircraft.Cn_r * r_hat

    # Forces and moments
    X = -q_inf * S * CD
    Y = q_inf * S * CY
    Z = -q_inf * S * CL

    L = q_inf * S * b * Cl
    M = q_inf * S * c * Cm
    N = q_inf * S * b * Cn

    forces = np.array([X, Y, Z], dtype=np.float64)
    moments = np.array([L, M, N], dtype=np.float64)
    return forces, moments
