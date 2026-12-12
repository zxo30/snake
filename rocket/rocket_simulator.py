"""1D & 3D Rocket Flight Simulator with Animation and Monte Carlo Study.

This script is designed for a B.Sc. student project and includes:
* 1D vertical and 3D flight physics with mass depletion, thrust, altitude-varying gravity,
  and atmospheric drag.
* Euler and fourth-order Runge-Kutta (RK4) numerical integration with error analysis.
* 500-run Monte Carlo simulation (thrust variation, crosswinds, drag uncertainty).
* Chemical propellant comparison (Solid APCP, Kerosene/LOX, Hydrogen/LOX).
* 3D animated visualization using FuncAnimation and mplot3d:
    - Speed-colored trajectory trail that grows over time.
    - Rocket marker and velocity orientation vector.
    - Ground plane grid with equal aspect scaling.
    - Live flight telemetry (time, altitude, speed, flight phase).
    - Smooth rotating camera view.
    - 20-flight Monte Carlo simultaneous trajectory overlay animation.
    - Export to GIF (PillowWriter) and MP4 (FFMpegWriter).

Arch Linux Packages:
    sudo pacman -S python-numpy python-matplotlib python-pillow ffmpeg

Run from the project root:
    .venv/bin/python rocket/rocket_simulator.py

If you use the system interpreter instead, install dependencies for that exact
interpreter first (on Arch Linux: sudo pacman -S python-numpy python-matplotlib python-pillow ffmpeg).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Tuple

import matplotlib.pyplot as plt
from matplotlib.animation import PillowWriter, FFMpegWriter, FuncAnimation
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import numpy as np


# ---------------------------------------------------------------------------
# Global Flags and Configuration
# ---------------------------------------------------------------------------

USE_3D: bool = True  # Set to True to run 3D trajectory simulations and animations
OUTPUT_DIR = Path(__file__).resolve().parent / "output"

CONFIG = {
    # Vehicle and motor inputs (SI units)
    "dry_mass": 10.0,              # kg, empty rocket structure
    "propellant_mass": 6.0,        # kg, initial propellant
    "burn_time": 8.0,              # s, motor burn duration
    "isp": 250.0,                  # s, specific impulse
    "cd": 0.50,                    # dimensionless drag coefficient
    "area": 0.010,                 # m^2, cross-sectional area (r ~ 5.6 cm)

    # Planetary and atmospheric constants
    "sea_level_density": 1.225,    # kg/m^3 (ISA sea-level density rho0)
    "atmospheric_scale_height": 8500.0, # m (scale height H for Earth)
    "earth_radius": 6.371e6,       # m (mean Earth radius R)
    "standard_gravity": 9.80665,   # m/s^2 (standard sea-level gravity g0)

    # Numerical integration parameters
    "time_step": 0.05,             # s (dt for integration and smooth animation)
    "max_simulation_time": 300.0,  # s

    # 3D Trajectory & Wind parameters
    "launch_elevation_deg": 87.0,  # deg from ground (87 deg = 3 deg tilt off vertical)
    "launch_azimuth_deg": 45.0,    # deg compass bearing (45 deg = North-East)
    "wind_speed_x": 3.0,           # m/s, mean Northward wind drift
    "wind_speed_y": 4.0,           # m/s, mean Eastward wind drift

    # Monte Carlo simulation settings
    "monte_carlo_runs": 500,       # number of iterations
    "random_seed": 42,
    "thrust_variation": 0.05,      # uniform +/- 5% motor variance
    "wind_std_dev": 5.0,           # m/s standard deviation for crosswind
    "cd_standard_deviation": 0.10, # 10% relative standard deviation on Cd
}

# Color palette (accessible, high-contrast)
BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
PURPLE = "#CC79A7"
DARK_GRAY = "#333333"


@dataclass
class FlightResult1D:
    """Stores 1D flight profile metrics."""
    time: np.ndarray
    altitude: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray
    landing_time: float

    @property
    def apogee(self) -> float:
        return float(np.max(self.altitude))

    @property
    def max_velocity(self) -> float:
        return float(np.max(self.velocity))

    @property
    def max_acceleration(self) -> float:
        return float(np.max(self.acceleration))

    @property
    def time_to_apogee(self) -> float:
        return float(self.time[np.argmax(self.altitude)])


@dataclass
class FlightResult3D:
    """Stores 3D position, velocity, and telemetry."""
    time: np.ndarray
    position: np.ndarray       # Shape (N, 3): [x, y, z]
    velocity: np.ndarray       # Shape (N, 3): [vx, vy, vz]
    speed: np.ndarray          # Shape (N,): scalar speeds
    acceleration: np.ndarray   # Shape (N, 3): accelerations
    landing_time: float
    is_burn_active: np.ndarray # Boolean mask for engine burn

    @property
    def altitude(self) -> np.ndarray:
        return self.position[:, 2]

    @property
    def apogee(self) -> float:
        return float(np.max(self.altitude))

    @property
    def max_speed(self) -> float:
        return float(np.max(self.speed))

    @property
    def max_acceleration(self) -> float:
        return float(np.max(np.linalg.norm(self.acceleration, axis=1)))

    @property
    def time_to_apogee(self) -> float:
        return float(self.time[np.argmax(self.altitude)])

    @property
    def landing_position(self) -> np.ndarray:
        return self.position[-1, :2]


# ---------------------------------------------------------------------------
# Physics Model: Governing Equations
# ---------------------------------------------------------------------------

def mass_at_time(time: float, config: dict) -> float:
    """Calculates instantaneous mass m(t).

    Equation:
        m(t) = m_dry + max(m_prop - mdot * t, 0)
        where mdot = m_prop / t_burn
    """
    dry_mass = config["dry_mass"]
    prop_mass = config["propellant_mass"]
    burn_time = config["burn_time"]
    mdot = prop_mass / burn_time
    rem_prop = max(prop_mass - mdot * time, 0.0)
    return dry_mass + rem_prop


def thrust_at_time(time: float, config: dict, thrust_scale: float = 1.0) -> float:
    """Calculates motor thrust magnitude T.

    Equation:
        T = Isp * g0 * mdot (for t < burn_time, else 0)
    """
    if time >= config["burn_time"]:
        return 0.0
    mdot = config["propellant_mass"] / config["burn_time"]
    ideal_thrust = config["isp"] * config["standard_gravity"] * mdot
    return thrust_scale * ideal_thrust


def gravity_at_altitude(altitude: float, config: dict) -> float:
    """Calculates local gravitational acceleration g(h) via Newton's law.

    Equation:
        g(h) = g0 * (R / (R + h))^2
    """
    h = max(altitude, 0.0)
    r = config["earth_radius"]
    return config["standard_gravity"] * (r / (r + h)) ** 2


def air_density_at_altitude(altitude: float, config: dict) -> float:
    """Calculates atmospheric density rho(h) via isothermal barometric law.

    Equation:
        rho(h) = rho0 * exp(-h / H)
    """
    h = max(altitude, 0.0)
    return config["sea_level_density"] * np.exp(-h / config["atmospheric_scale_height"])


# ---------------------------------------------------------------------------
# 1D Integrators and Simulation
# ---------------------------------------------------------------------------

def drag_force_1d(altitude: float, velocity: float, config: dict, cd_scale: float) -> float:
    """Signed 1D aerodynamic drag force opposing velocity:

    Equation:
        F_d = -0.5 * rho(h) * Cd * A * v * |v|
    """
    density = air_density_at_altitude(altitude, config)
    cd = config["cd"] * cd_scale
    return -0.5 * density * cd * config["area"] * velocity * abs(velocity)


def derivatives_1d(state: np.ndarray, time: float, config: dict, thrust_scale: float, cd_scale: float) -> np.ndarray:
    """State derivatives [dh/dt, dv/dt]."""
    altitude, velocity = state
    mass = mass_at_time(time, config)
    thrust = thrust_at_time(time, config, thrust_scale)
    gravity = mass * gravity_at_altitude(altitude, config)
    drag = drag_force_1d(altitude, velocity, config, cd_scale)
    acceleration = (thrust + drag - gravity) / mass
    return np.array([velocity, acceleration], dtype=float)


def simulate_flight_1d(config: dict, method: str = "rk4", thrust_scale: float = 1.0, cd_scale: float = 1.0) -> FlightResult1D:
    """Simulates 1D vertical flight using either Euler or RK4 integration."""
    step = config["time_step"]
    max_t = config["max_simulation_time"]
    state = np.array([0.0, 0.0], dtype=float)
    t = 0.0
    times = [t]
    states = [state.copy()]

    def f(s, cur_t):
        return derivatives_1d(s, cur_t, config, thrust_scale, cd_scale)

    while t < max_t:
        curr_s = states[-1]
        if method.lower() == "euler":
            next_s = curr_s + step * f(curr_s, t)
        else:
            k1 = f(curr_s, t)
            k2 = f(curr_s + 0.5 * step * k1, t + 0.5 * step)
            k3 = f(curr_s + 0.5 * step * k2, t + 0.5 * step)
            k4 = f(curr_s + step * k3, t + step)
            next_s = curr_s + (step / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

        next_t = min(t + step, max_t)

        # Ground impact interpolation
        if t > 0.0 and curr_s[0] > 0.0 and next_s[0] <= 0.0:
            fraction = curr_s[0] / (curr_s[0] - next_s[0])
            land_t = t + fraction * (next_t - t)
            land_v = curr_s[1] + fraction * (next_s[1] - curr_s[1])
            times.append(land_t)
            states.append(np.array([0.0, land_v]))
            break

        times.append(next_t)
        states.append(next_s)
        t = next_t

    time_arr = np.asarray(times)
    state_arr = np.asarray(states)
    altitude = np.maximum(state_arr[:, 0], 0.0)
    velocity = state_arr[:, 1]
    acceleration = np.array([f(s, cur_t)[1] for s, cur_t in zip(state_arr, time_arr)])

    return FlightResult1D(
        time=time_arr,
        altitude=altitude,
        velocity=velocity,
        acceleration=acceleration,
        landing_time=float(time_arr[-1]),
    )


# ---------------------------------------------------------------------------
# 3D Vector Flight Dynamics (Extension)
# ---------------------------------------------------------------------------

def derivatives_3d(state: np.ndarray, time: float, config: dict, thrust_scale: float, cd_scale: float, wind: np.ndarray) -> np.ndarray:
    """Calculates 3D translational dynamics [vx, vy, vz, ax, ay, az].

    Equations:
        1. Kinematics:
           d(r)/dt = v
        2. Relative wind velocity:
           v_rel = v - v_wind
           ||v_rel|| = sqrt(v_rel_x^2 + v_rel_y^2 + v_rel_z^2)
        3. 3D Aerodynamic Drag:
           F_drag = -0.5 * rho(z) * Cd * A * ||v_rel|| * v_rel
        4. Gravitational force:
           F_grav = [0, 0, -m * g(z)]^T
        5. Thrust vector (pointing along rocket heading/velocity vector):
           F_thrust = T(t) * (v / ||v||) during powered ascent
        6. Total acceleration:
           a = (F_thrust + F_drag + F_grav) / m
    """
    pos = state[0:3]
    vel = state[3:6]
    z = max(pos[2], 0.0)

    mass = mass_at_time(time, config)
    g = gravity_at_altitude(z, config)
    density = air_density_at_altitude(z, config)
    cd = config["cd"] * cd_scale
    area = config["area"]

    # Aerodynamic drag relative to wind field
    v_rel = vel - wind
    v_rel_mag = np.linalg.norm(v_rel)
    drag_force = -0.5 * density * cd * area * v_rel_mag * v_rel

    # Gravitational force
    gravity_force = np.array([0.0, 0.0, -mass * g])

    # Thrust vector along rocket flight path
    thrust_mag = thrust_at_time(time, config, thrust_scale)
    if thrust_mag > 0.0:
        vel_mag = np.linalg.norm(vel)
        if vel_mag > 0.1:
            thrust_dir = vel / vel_mag
        else:
            # Initial launch direction defined by elevation and azimuth angles
            elev = np.radians(config["launch_elevation_deg"])
            azim = np.radians(config["launch_azimuth_deg"])
            thrust_dir = np.array([
                np.cos(elev) * np.cos(azim),
                np.cos(elev) * np.sin(azim),
                np.sin(elev),
            ])
        thrust_force = thrust_mag * thrust_dir
    else:
        thrust_force = np.zeros(3)

    total_force = thrust_force + drag_force + gravity_force
    acceleration = total_force / mass

    return np.concatenate([vel, acceleration])


def simulate_flight_3d(config: dict, method: str = "rk4", thrust_scale: float = 1.0, cd_scale: float = 1.0, wind: np.ndarray | None = None) -> FlightResult3D:
    """Integrates 3D flight trajectory from launch pad to ground landing."""
    if wind is None:
        wind = np.array([config["wind_speed_x"], config["wind_speed_y"], 0.0])

    step = config["time_step"]
    max_t = config["max_simulation_time"]

    # Initial launch direction vector
    elev = np.radians(config["launch_elevation_deg"])
    azim = np.radians(config["launch_azimuth_deg"])
    v0_mag = 1.0  # nominal guide rail release velocity (1 m/s)
    v0 = v0_mag * np.array([np.cos(elev) * np.cos(azim), np.cos(elev) * np.sin(azim), np.sin(elev)])

    state = np.array([0.0, 0.0, 0.0, v0[0], v0[1], v0[2]], dtype=float)
    t = 0.0
    times = [t]
    states = [state.copy()]

    def f(s, cur_t):
        return derivatives_3d(s, cur_t, config, thrust_scale, cd_scale, wind)

    while t < max_t:
        curr_s = states[-1]
        if method.lower() == "euler":
            next_s = curr_s + step * f(curr_s, t)
        else:
            k1 = f(curr_s, t)
            k2 = f(curr_s + 0.5 * step * k1, t + 0.5 * step)
            k3 = f(curr_s + 0.5 * step * k2, t + 0.5 * step)
            k4 = f(curr_s + step * k3, t + step)
            next_s = curr_s + (step / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

        next_t = min(t + step, max_t)

        # Touchdown detection at z <= 0 (allow launch phase t > 1.0)
        if t > 1.0 and curr_s[2] > 0.0 and next_s[2] <= 0.0:
            fraction = curr_s[2] / (curr_s[2] - next_s[2])
            land_t = t + fraction * (next_t - t)
            land_pos = curr_s[0:3] + fraction * (next_s[0:3] - curr_s[0:3])
            land_pos[2] = 0.0
            land_vel = curr_s[3:6] + fraction * (next_s[3:6] - curr_s[3:6])
            times.append(land_t)
            states.append(np.concatenate([land_pos, land_vel]))
            break

        times.append(next_t)
        states.append(next_s)
        t = next_t

    time_arr = np.asarray(times)
    state_arr = np.asarray(states)
    position = state_arr[:, 0:3]
    velocity = state_arr[:, 3:6]
    speed = np.linalg.norm(velocity, axis=1)
    acceleration = np.array([f(s, cur_t)[3:6] for s, cur_t in zip(state_arr, time_arr)])
    is_burn_active = time_arr <= config["burn_time"]

    return FlightResult3D(
        time=time_arr,
        position=position,
        velocity=velocity,
        speed=speed,
        acceleration=acceleration,
        landing_time=float(time_arr[-1]),
        is_burn_active=is_burn_active,
    )


# ---------------------------------------------------------------------------
# Monte Carlo 3D Simulation
# ---------------------------------------------------------------------------

def run_monte_carlo_3d(config: dict) -> dict:
    """Runs 3D Monte Carlo flights with stochastic motor thrust, drag, and wind."""
    rng = np.random.default_rng(config["random_seed"])
    n_runs = config["monte_carlo_runs"]

    apogees = np.empty(n_runs)
    landing_x = np.empty(n_runs)
    landing_y = np.empty(n_runs)
    results_list: List[FlightResult3D] = []

    for i in range(n_runs):
        thrust_scale = rng.uniform(1.0 - config["thrust_variation"], 1.0 + config["thrust_variation"])
        cd_scale = max(0.5, rng.normal(1.0, config["cd_standard_deviation"]))
        wx = rng.normal(config["wind_speed_x"], config["wind_std_dev"])
        wy = rng.normal(config["wind_speed_y"], config["wind_std_dev"])
        wind = np.array([wx, wy, 0.0])

        res = simulate_flight_3d(config, method="rk4", thrust_scale=thrust_scale, cd_scale=cd_scale, wind=wind)
        apogees[i] = res.apogee
        landing_x[i] = res.landing_position[0]
        landing_y[i] = res.landing_position[1]
        results_list.append(res)

    landing_dist = np.hypot(landing_x, landing_y)
    return {
        "apogees": apogees,
        "landing_x": landing_x,
        "landing_y": landing_y,
        "landing_distances": landing_dist,
        "results": results_list,
    }


# ---------------------------------------------------------------------------
# 3D Animation & Visualization
# ---------------------------------------------------------------------------

def animate_3d_flight(result: FlightResult3D, config: dict, save_filename: str | Path = "rocket_flight") -> None:
    """Generates an animated 3D flight trajectory with speed colormap, live HUD, and ground plane."""
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    pos = result.position
    vel = result.velocity
    times = result.time
    speeds = result.speed
    apogee_idx = np.argmax(pos[:, 2])

    # Compute bounding box with equal aspect scaling
    x_span = max(float(np.ptp(pos[:, 0])), 100.0)
    y_span = max(float(np.ptp(pos[:, 1])), 100.0)
    z_span = max(float(pos[apogee_idx, 2]), 100.0)
    max_range = max(x_span, y_span, z_span) * 0.6

    x_mid = (np.max(pos[:, 0]) + np.min(pos[:, 0])) / 2.0
    y_mid = (np.max(pos[:, 1]) + np.min(pos[:, 1])) / 2.0
    z_mid = z_span / 2.0

    ax.set_xlim(x_mid - max_range, x_mid + max_range)
    ax.set_ylim(y_mid - max_range, y_mid + max_range)
    ax.set_zlim(0.0, z_mid + max_range)

    # Set equal aspect ratio so 3D angles and scale remain geometrically true
    ax.set_box_aspect((1, 1, 1))

    ax.set_xlabel("X (North, m)", labelpad=8)
    ax.set_ylabel("Y (East, m)", labelpad=8)
    ax.set_zlabel("Altitude Z (m)", labelpad=8)
    ax.set_title("3D Rocket Flight Trajectory Animation", fontsize=14, pad=15)

    # Ground surface plane
    grid_lim = max_range * 1.2
    gx = np.linspace(x_mid - grid_lim, x_mid + grid_lim, 15)
    gy = np.linspace(y_mid - grid_lim, y_mid + grid_lim, 15)
    gxx, gyy = np.meshgrid(gx, gy)
    gzz = np.zeros_like(gxx)
    ax.plot_surface(gxx, gyy, gzz, color="#E0E0E0", alpha=0.35, edgecolor="#BDBDBD", linewidth=0.5)

    # Markers: Launch, Apogee, Landing
    ax.scatter([0], [0], [0], color="black", s=60, marker="^", label="Launch Pad (0, 0, 0)")
    ax.scatter([pos[apogee_idx, 0]], [pos[apogee_idx, 1]], [pos[apogee_idx, 2]],
               color=PURPLE, s=80, marker="*", label=f"Apogee: {pos[apogee_idx, 2]:.1f} m")
    ax.scatter([pos[-1, 0]], [pos[-1, 1]], [0],
               color=ORANGE, s=70, marker="x", label=f"Landing: ({pos[-1, 0]:.1f}, {pos[-1, 1]:.1f}) m")

    # Rocket marker and velocity orientation vector
    rocket_point, = ax.plot([], [], [], marker="o", color=BLUE, markersize=8, label="Rocket")
    velocity_vector, = ax.plot([], [], [], color="#D55E00", linewidth=3, label="Velocity Direction")

    # Speed-colored dynamic trail
    points = pos.reshape(-1, 1, 3)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)
    lc = Line3DCollection(segments, cmap="plasma", linewidth=2.5)
    lc.set_array(speeds[:-1])
    lc.set_clim(0, np.max(speeds))
    ax.add_collection3d(lc)

    cbar = fig.colorbar(lc, ax=ax, shrink=0.55, aspect=12, pad=0.08)
    cbar.set_label("Speed (m/s)", rotation=270, labelpad=15)

    # Live HUD telemetry text overlay
    telemetry_box = ax.text2D(
        0.03, 0.95, "",
        transform=ax.transAxes,
        fontsize=10,
        fontfamily="monospace",
        verticalalignment="top",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="white", edgecolor="#CCCCCC", alpha=0.9),
    )

    # Frame sampling (~120 frames for smooth playback and fast rendering)
    total_samples = len(pos)
    num_frames = min(120, total_samples)
    frame_indices = np.linspace(0, total_samples - 1, num_frames, dtype=int)

    def update(frame_num: int):
        idx = frame_indices[frame_num]

        # Update growing trail
        if idx > 0:
            lc.set_segments(segments[:idx])
            lc.set_array(speeds[:idx])

        # Update rocket position marker
        curr_p = pos[idx]
        rocket_point.set_data_3d([curr_p[0]], [curr_p[1]], [curr_p[2]])

        # Update velocity orientation vector (arrow)
        spd = speeds[idx]
        if spd > 1.0:
            v_dir = vel[idx] / spd
            arrow_scale = max_range * 0.12
            arrow_tip = curr_p + v_dir * arrow_scale
            velocity_vector.set_data_3d(
                [curr_p[0], arrow_tip[0]],
                [curr_p[1], arrow_tip[1]],
                [curr_p[2], arrow_tip[2]],
            )
        else:
            velocity_vector.set_data_3d([], [], [])

        # Update HUD text
        phase = "BURN (Powered)" if result.is_burn_active[idx] else "COAST (Ballistic)"
        telemetry_box.set_text(
            f"T:      {times[idx]:6.2f} s\n"
            f"Alt:    {curr_p[2]:6.1f} m\n"
            f"Speed:  {spd:6.1f} m/s\n"
            f"Status: {phase}"
        )

        # Slow smooth camera rotation
        ax.view_init(elev=25, azim=35 + frame_num * 0.45)
        return rocket_point, velocity_vector, telemetry_box

    anim = FuncAnimation(fig, update, frames=num_frames, interval=33, blit=False)

    ax.legend(loc="upper right", fontsize=8)

    # Export animations
    print(f"\n[Export] Generating {save_filename}.gif via PillowWriter...")
    try:
        anim.save(f"{save_filename}.gif", writer=PillowWriter(fps=30))
        print(f" -> Successfully saved: {save_filename}.gif")
    except Exception as e:
        print(f" -> Could not save GIF: {e}")

    if FFMpegWriter.isAvailable():
        print(f"[Export] Generating {save_filename}.mp4 via FFMpegWriter...")
        try:
            anim.save(f"{save_filename}.mp4", writer=FFMpegWriter(fps=30, bitrate=1800))
            print(f" -> Successfully saved: {save_filename}.mp4")
        except Exception as e:
            print(f" -> Could not save MP4: {e}")
    else:
        print("[Export] ffmpeg not found in PATH; skipping MP4 export.")


def animate_monte_carlo_bundle(monte_results: dict, config: dict, save_filename: str | Path = "monte_carlo_bundle") -> None:
    """Animates 20 simultaneous flights showing trajectory and landing dispersion."""
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    runs: List[FlightResult3D] = monte_results["results"][:20]
    max_apogee = max(r.apogee for r in runs)

    all_x = np.concatenate([r.position[:, 0] for r in runs])
    all_y = np.concatenate([r.position[:, 1] for r in runs])
    max_r = max(float(np.max(np.abs(all_x))), float(np.max(np.abs(all_y))), 100.0) * 1.1

    ax.set_xlim(-max_r, max_r)
    ax.set_ylim(-max_r, max_r)
    ax.set_zlim(0, max_apogee * 1.1)
    ax.set_box_aspect((1, 1, 0.8))

    ax.set_xlabel("X (North, m)")
    ax.set_ylabel("Y (East, m)")
    ax.set_zlabel("Altitude Z (m)")
    ax.set_title("Monte Carlo Dispersion: 20 Simultaneous Flights", fontsize=14, pad=15)

    # Ground plane
    gx = np.linspace(-max_r, max_r, 10)
    gy = np.linspace(-max_r, max_r, 10)
    gxx, gyy = np.meshgrid(gx, gy)
    gzz = np.zeros_like(gxx)
    ax.plot_surface(gxx, gyy, gzz, color="#EEEEEE", alpha=0.3, edgecolor="#CCCCCC", linewidth=0.5)

    # Launch pad
    ax.scatter([0], [0], [0], color="black", s=60, marker="^", label="Launch Pad")

    # Distinct line and marker artists for each simulated flight
    lines = [ax.plot([], [], [], color=BLUE, alpha=0.6, linewidth=1.5)[0] for _ in runs]
    markers = [ax.plot([], [], [], marker="o", color=ORANGE, markersize=5)[0] for _ in runs]

    num_frames = 100

    def update(frame: int):
        for i, r in enumerate(runs):
            curr_idx = min(int((frame / num_frames) * len(r.position)), len(r.position) - 1)
            p = r.position[:curr_idx + 1]
            lines[i].set_data_3d(p[:, 0], p[:, 1], p[:, 2])
            markers[i].set_data_3d([p[-1, 0]], [p[-1, 1]], [p[-1, 2]])
        ax.view_init(elev=28, azim=30 + frame * 0.4)
        return lines + markers

    anim = FuncAnimation(fig, update, frames=num_frames, interval=33, blit=False)
    ax.legend(loc="upper right", fontsize=9)

    print(f"\n[Export] Generating {save_filename}.gif via PillowWriter...")
    try:
        anim.save(f"{save_filename}.gif", writer=PillowWriter(fps=30))
        print(f" -> Successfully saved: {save_filename}.gif")
    except Exception as e:
        print(f" -> Could not save bundle GIF: {e}")


# ---------------------------------------------------------------------------
# 1D Reporting, Comparison Plots & Statistics
# ---------------------------------------------------------------------------

def print_flight_summary_1d(label: str, result: FlightResult1D) -> None:
    print(f"\n{label}")
    print("-" * len(label))
    print(f"Apogee:               {result.apogee:10.2f} m")
    print(f"Maximum velocity:     {result.max_velocity:10.2f} m/s")
    print(f"Maximum acceleration: {result.max_acceleration:10.2f} m/s^2")
    print(f"Time to apogee:       {result.time_to_apogee:10.2f} s")
    print(f"Landing time:         {result.landing_time:10.2f} s")


def plot_flight_comparison_1d(euler_result: FlightResult1D, rk4_result: FlightResult1D) -> None:
    common_end = min(euler_result.time[-1], rk4_result.time[-1])
    common_time = np.linspace(0.0, common_end, 1000)
    euler_alt = np.interp(common_time, euler_result.time, euler_result.altitude)
    rk4_alt = np.interp(common_time, rk4_result.time, rk4_result.altitude)
    error = np.abs(euler_alt - rk4_alt)

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    fig.suptitle("1D Rocket Flight: Euler vs RK4 Integrator Comparison", fontsize=14)

    axes[0, 0].plot(euler_result.time, euler_result.altitude, color=ORANGE, label="Euler")
    axes[0, 0].plot(rk4_result.time, rk4_result.altitude, color=BLUE, label="RK4")
    axes[0, 0].set_title("Altitude vs Time")
    axes[0, 0].set_ylabel("Altitude (m)")
    axes[0, 0].legend()

    axes[0, 1].plot(euler_result.time, euler_result.velocity, color=ORANGE, label="Euler")
    axes[0, 1].plot(rk4_result.time, rk4_result.velocity, color=BLUE, label="RK4")
    axes[0, 1].set_title("Velocity vs Time")
    axes[0, 1].set_ylabel("Velocity (m/s)")
    axes[0, 1].legend()

    axes[1, 0].plot(euler_result.time, euler_result.acceleration, color=ORANGE, label="Euler")
    axes[1, 0].plot(rk4_result.time, rk4_result.acceleration, color=BLUE, label="RK4")
    axes[1, 0].set_title("Acceleration vs Time")
    axes[1, 0].set_xlabel("Time (s)")
    axes[1, 0].set_ylabel("Acceleration (m/s^2)")
    axes[1, 0].legend()

    axes[1, 1].plot(common_time, error, color=PURPLE)
    axes[1, 1].set_title("Absolute Altitude Error |Euler - RK4|")
    axes[1, 1].set_xlabel("Time (s)")
    axes[1, 1].set_ylabel("Error (m)")

    for ax in axes.flat:
        ax.grid(alpha=0.25)
    fig.tight_layout()


def run_monte_carlo_1d(config: dict) -> dict:
    rng = np.random.default_rng(config["random_seed"])
    n_runs = config["monte_carlo_runs"]
    apogees = np.empty(n_runs)
    landing_pos = np.empty(n_runs)

    for i in range(n_runs):
        t_scale = rng.uniform(1.0 - config["thrust_variation"], 1.0 + config["thrust_variation"])
        cd_scale = max(0.5, rng.normal(1.0, config["cd_standard_deviation"]))
        wind = rng.normal(0.0, config["wind_std_dev"])

        res = simulate_flight_1d(config, method="rk4", thrust_scale=t_scale, cd_scale=cd_scale)
        apogees[i] = res.apogee
        landing_pos[i] = wind * res.landing_time

    return {"apogees": apogees, "landing_positions": landing_pos}


def print_monte_carlo_summary(samples: dict) -> None:
    print("\nMonte Carlo Statistics (500 Runs)")
    print("-" * 40)
    for name, vals, unit in (("Apogee", samples["apogees"], "m"), ("Landing Position", samples["landing_positions"], "m")):
        mean = float(np.mean(vals))
        std = float(np.std(vals, ddof=1))
        se = std / np.sqrt(len(vals))
        ci95 = (mean - 1.96 * se, mean + 1.96 * se)
        p95 = np.percentile(vals, [2.5, 97.5])
        print(f"\n{name}:")
        print(f"  Mean:               {mean:10.2f} {unit}")
        print(f"  Standard Deviation: {std:10.2f} {unit}")
        print(f"  95% CI for Mean:    [{ci95[0]:.2f}, {ci95[1]:.2f}] {unit}")
        print(f"  Central 95% Spread: [{p95[0]:.2f}, {p95[1]:.2f}] {unit}")


def plot_monte_carlo_1d(samples: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    fig.suptitle("Monte Carlo Distributions (500 Flights)", fontsize=14)

    axes[0].hist(samples["apogees"], bins=25, color=BLUE, edgecolor="white")
    axes[0].axvline(np.mean(samples["apogees"]), color=DARK_GRAY, linestyle="--", label="Mean")
    axes[0].set_title("Distribution of Apogee")
    axes[0].set_xlabel("Apogee (m)")
    axes[0].set_ylabel("Count")
    axes[0].legend()

    axes[1].hist(samples["landing_positions"], bins=25, color=GREEN, edgecolor="white")
    axes[1].axvline(np.mean(samples["landing_positions"]), color=DARK_GRAY, linestyle="--", label="Mean")
    axes[1].set_title("Crosswind Landing Position Distribution")
    axes[1].set_xlabel("Landing Position (m)")
    axes[1].set_ylabel("Count")
    axes[1].legend()

    for ax in axes:
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()


def compare_propellants(config: dict) -> None:
    propellants = {
        "Solid APCP": 230.0,
        "Kerosene / LOX": 330.0,
        "Hydrogen / LOX": 450.0,
    }
    print("\nPropellant Chemistry Comparison")
    print("-" * 35)
    for name, isp in propellants.items():
        fc = dict(config)
        fc["isp"] = isp
        res = simulate_flight_1d(fc, method="rk4")
        print(f"{name:18s} | Isp = {isp:5.1f} s | Resulting Apogee = {res.apogee:8.2f} m")


# ---------------------------------------------------------------------------
# Main Routine
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 60)
    print("      ROCKET FLIGHT SIMULATOR & TRAJECTORY ANALYSIS         ")
    print("=" * 60)

    OUTPUT_DIR.mkdir(exist_ok=True)

    # 1. 1D Numerical Integration Comparison
    euler_res = simulate_flight_1d(CONFIG, method="euler")
    rk4_res = simulate_flight_1d(CONFIG, method="rk4")
    print_flight_summary_1d("Euler Integration (1D)", euler_res)
    print_flight_summary_1d("RK4 Integration (1D)", rk4_res)
    print(f"\nApogee Difference |Euler - RK4|: {abs(euler_res.apogee - rk4_res.apogee):.4f} m")
    plot_flight_comparison_1d(euler_res, rk4_res)

    # 2. Propellant Chemistry Comparison
    compare_propellants(CONFIG)

    # 3. 1D Monte Carlo Study
    mc_1d = run_monte_carlo_1d(CONFIG)
    print_monte_carlo_summary(mc_1d)
    plot_monte_carlo_1d(mc_1d)

    # 4. 3D Extension & Animation
    if USE_3D:
        print("\n" + "=" * 60)
        print("               3D FLIGHT DYNAMICS & ANIMATION               ")
        print("=" * 60)
        res_3d = simulate_flight_3d(CONFIG)
        print(f"3D Apogee:           {res_3d.apogee:10.2f} m")
        print(f"3D Max Speed:        {res_3d.max_speed:10.2f} m/s")
        print(f"3D Landing Position: X = {res_3d.landing_position[0]:.2f} m, Y = {res_3d.landing_position[1]:.2f} m")
        print(f"3D Landing Time:     {res_3d.landing_time:10.2f} s")

        print("\nComputing 3D Monte Carlo dispersion...")
        mc_3d = run_monte_carlo_3d(CONFIG)

        print("\nRendering animations...")
        animate_3d_flight(res_3d, CONFIG, save_filename=OUTPUT_DIR / "rocket_flight")
        animate_monte_carlo_bundle(mc_3d, CONFIG, save_filename=OUTPUT_DIR / "monte_carlo_bundle")

    print("\nDisplaying figures and interactive animation windows...")
    plt.show()


if __name__ == "__main__":
    main()
