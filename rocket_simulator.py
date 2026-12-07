"""Simple 1D rocket-flight simulator.

This script is intended for a B.Sc. student project. It demonstrates:

* A vertical (1D) rocket model with thrust, gravity, and aerodynamic drag.
* Euler and fourth-order Runge-Kutta (RK4) numerical integration.
* A Monte Carlo study with random thrust, wind, and drag-coefficient changes.
* A simple propellant comparison using specific impulse (Isp).

Install dependencies:
    python -m pip install numpy matplotlib

Run the complete study:
    python rocket_simulator.py

The script prints summary values and opens figures for the flight comparison,
Monte Carlo distributions, and propellant comparison.

Important modelling note:
    The main equations integrate only altitude and vertical velocity. The
    Monte Carlo landing position is a first-order crosswind estimate,
    x_landing = wind_speed * flight_time. A full 2D model would add horizontal
    position and velocity states and calculate drag from the wind-relative
    velocity vector.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

CONFIG = {
    # Vehicle and motor inputs (SI units)
    "dry_mass": 10.0,  # kg
    "propellant_mass": 6.0,  # kg
    "burn_time": 8.0,  # s
    "isp": 250.0,  # s, specific impulse
    "cd": 0.50,  # dimensionless drag coefficient
    "area": 0.010,  # m^2, reference cross-sectional area

    # Environment
    "sea_level_density": 1.225,  # kg/m^3
    "atmospheric_scale_height": 8500.0,  # m
    "earth_radius": 6.371e6,  # m
    "standard_gravity": 9.80665,  # m/s^2

    # Numerical settings
    "time_step": 0.02,  # s
    "max_simulation_time": 300.0,  # s

    # Monte Carlo settings
    "monte_carlo_runs": 500,
    "random_seed": 42,
    "thrust_variation": 0.05,  # uniform +/- 5%
    "wind_standard_deviation": 5.0,  # m/s, signed crosswind
    "cd_standard_deviation": 0.10,  # relative standard deviation
}

# A colorblind-friendly, high-contrast palette used consistently in the plots.
BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
PURPLE = "#CC79A7"
DARK_GRAY = "#333333"


@dataclass
class FlightResult:
    """Time history and key data from one simulated flight."""

    time: np.ndarray
    altitude: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray
    landing_time: float

    @property
    def apogee(self) -> float:
        """Maximum altitude in metres."""

        return float(np.max(self.altitude))

    @property
    def max_velocity(self) -> float:
        """Maximum upward velocity in metres per second."""

        return float(np.max(self.velocity))

    @property
    def max_acceleration(self) -> float:
        """Maximum upward acceleration in metres per second squared."""

        return float(np.max(self.acceleration))

    @property
    def time_to_apogee(self) -> float:
        """Time at which the maximum altitude is reached."""

        return float(self.time[np.argmax(self.altitude)])


# ---------------------------------------------------------------------------
# Physics equations
# ---------------------------------------------------------------------------


def mass_at_time(time: float, config: dict) -> float:
    """Return rocket mass m(t) while propellant is being consumed.

    m(t) = m_dry + max(m_propellant - m_dot * t, 0)
    """

    dry_mass = config["dry_mass"]
    propellant_mass = config["propellant_mass"]
    burn_time = config["burn_time"]
    mass_flow_rate = propellant_mass / burn_time
    remaining_propellant = max(propellant_mass - mass_flow_rate * time, 0.0)
    return dry_mass + remaining_propellant


def thrust_at_time(time: float, config: dict, thrust_scale: float = 1.0) -> float:
    """Return thrust from T = Isp * g0 * m_dot during the burn.

    ``thrust_scale`` is used by the Monte Carlo study to model motor-to-motor
    thrust variation.
    """

    if time >= config["burn_time"]:
        return 0.0

    mass_flow_rate = config["propellant_mass"] / config["burn_time"]
    ideal_thrust = config["isp"] * config["standard_gravity"] * mass_flow_rate
    return thrust_scale * ideal_thrust


def gravity_at_altitude(altitude: float, config: dict) -> float:
    """Return g(h) using the inverse-square gravity model.

    g(h) = g0 * (R / (R + h))^2
    """

    # Never use an altitude below the ground level in the atmosphere/gravity
    # equations. The integrator stops as soon as it detects landing.
    altitude = max(altitude, 0.0)
    radius = config["earth_radius"]
    return config["standard_gravity"] * (radius / (radius + altitude)) ** 2


def air_density_at_altitude(altitude: float, config: dict) -> float:
    """Return atmospheric density using rho(h) = rho0 * exp(-h/H)."""

    altitude = max(altitude, 0.0)
    return config["sea_level_density"] * np.exp(
        -altitude / config["atmospheric_scale_height"]
    )


def drag_force(altitude: float, velocity: float, config: dict, cd_scale: float) -> float:
    """Return signed vertical drag force.

    The magnitude is 0.5 * rho * v^2 * Cd * A. Multiplying by ``v * abs(v)``
    gives the correct sign: drag always opposes the direction of travel.
    """

    density = air_density_at_altitude(altitude, config)
    coefficient = config["cd"] * cd_scale
    return -0.5 * density * coefficient * config["area"] * velocity * abs(velocity)


def derivatives(
    state: np.ndarray,
    time: float,
    config: dict,
    thrust_scale: float,
    cd_scale: float,
) -> np.ndarray:
    """Return derivatives [d(altitude)/dt, d(velocity)/dt]."""

    altitude, velocity = state
    mass = mass_at_time(time, config)
    thrust = thrust_at_time(time, config, thrust_scale)
    gravity_force = mass * gravity_at_altitude(altitude, config)
    aerodynamic_force = drag_force(altitude, velocity, config, cd_scale)
    acceleration = (thrust + aerodynamic_force - gravity_force) / mass
    return np.array([velocity, acceleration], dtype=float)


# ---------------------------------------------------------------------------
# Numerical integration
# ---------------------------------------------------------------------------


def euler_step(
    state: np.ndarray,
    time: float,
    step_size: float,
    derivative_function: Callable[[np.ndarray, float], np.ndarray],
) -> np.ndarray:
    """Advance one step with the first-order Euler method."""

    return state + step_size * derivative_function(state, time)


def rk4_step(
    state: np.ndarray,
    time: float,
    step_size: float,
    derivative_function: Callable[[np.ndarray, float], np.ndarray],
) -> np.ndarray:
    """Advance one step with the classical fourth-order Runge-Kutta method."""

    k1 = derivative_function(state, time)
    k2 = derivative_function(state + 0.5 * step_size * k1, time + 0.5 * step_size)
    k3 = derivative_function(state + 0.5 * step_size * k2, time + 0.5 * step_size)
    k4 = derivative_function(state + step_size * k3, time + step_size)
    return state + (step_size / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


def simulate_flight(
    config: dict,
    method: str = "rk4",
    thrust_scale: float = 1.0,
    cd_scale: float = 1.0,
) -> FlightResult:
    """Simulate one vertical flight until landing or the time limit.

    The state is [altitude, velocity]. If a time step crosses altitude zero on
    descent, linear interpolation estimates the exact landing time inside that
    step. This keeps the reported landing time useful without complicating the
    student-level integrator.
    """

    if method.lower() not in {"euler", "rk4"}:
        raise ValueError("method must be 'euler' or 'rk4'")

    step_size = config["time_step"]
    max_time = config["max_simulation_time"]
    state = np.array([0.0, 0.0], dtype=float)
    time = 0.0
    times = [time]
    states = [state.copy()]

    def derivative_function(current_state: np.ndarray, current_time: float) -> np.ndarray:
        return derivatives(
            current_state,
            current_time,
            config,
            thrust_scale=thrust_scale,
            cd_scale=cd_scale,
        )

    while time < max_time:
        current_state = states[-1]
        if method.lower() == "euler":
            next_state = euler_step(current_state, time, step_size, derivative_function)
        else:
            next_state = rk4_step(current_state, time, step_size, derivative_function)

        next_time = min(time + step_size, max_time)

        # Detect descent through ground level and interpolate the event.
        if time > 0.0 and current_state[0] > 0.0 and next_state[0] <= 0.0:
            fraction = current_state[0] / (current_state[0] - next_state[0])
            landing_time = time + fraction * (next_time - time)
            landing_velocity = current_state[1] + fraction * (
                next_state[1] - current_state[1]
            )
            times.append(landing_time)
            states.append(np.array([0.0, landing_velocity]))
            break

        times.append(next_time)
        states.append(next_state)
        time = next_time

    time_array = np.asarray(times)
    state_array = np.asarray(states)
    altitude = np.maximum(state_array[:, 0], 0.0)
    velocity = state_array[:, 1]
    acceleration = np.array(
        [
            derivatives(
                state,
                current_time,
                config,
                thrust_scale=thrust_scale,
                cd_scale=cd_scale,
            )[1]
            for state, current_time in zip(state_array, time_array)
        ]
    )

    return FlightResult(
        time=time_array,
        altitude=altitude,
        velocity=velocity,
        acceleration=acceleration,
        landing_time=float(time_array[-1]),
    )


# ---------------------------------------------------------------------------
# Reporting and plots
# ---------------------------------------------------------------------------


def print_flight_summary(label: str, result: FlightResult) -> None:
    """Print the requested headline flight quantities."""

    print(f"\n{label}")
    print("-" * len(label))
    print(f"Apogee:             {result.apogee:10.2f} m")
    print(f"Maximum velocity:   {result.max_velocity:10.2f} m/s")
    print(f"Maximum acceleration:{result.max_acceleration:10.2f} m/s^2")
    print(f"Time to apogee:     {result.time_to_apogee:10.2f} s")
    print(f"Landing time:       {result.landing_time:10.2f} s")


def plot_flight_comparison(euler_result: FlightResult, rk4_result: FlightResult) -> None:
    """Plot the flight histories and the Euler-vs-RK4 altitude error."""

    common_end = min(euler_result.time[-1], rk4_result.time[-1])
    common_time = np.linspace(0.0, common_end, 1000)
    euler_altitude = np.interp(common_time, euler_result.time, euler_result.altitude)
    rk4_altitude = np.interp(common_time, rk4_result.time, rk4_result.altitude)
    altitude_error = np.abs(euler_altitude - rk4_altitude)

    figure, axes = plt.subplots(2, 2, figsize=(11, 8))
    figure.suptitle("1D Rocket Flight: Euler and RK4 Comparison", fontsize=14)

    axes[0, 0].plot(euler_result.time, euler_result.altitude, color=ORANGE, label="Euler")
    axes[0, 0].plot(rk4_result.time, rk4_result.altitude, color=BLUE, label="RK4")
    axes[0, 0].set_title("Altitude vs time")
    axes[0, 0].set_xlabel("Time (s)")
    axes[0, 0].set_ylabel("Altitude (m)")
    axes[0, 0].legend()

    axes[0, 1].plot(euler_result.time, euler_result.velocity, color=ORANGE, label="Euler")
    axes[0, 1].plot(rk4_result.time, rk4_result.velocity, color=BLUE, label="RK4")
    axes[0, 1].set_title("Velocity vs time")
    axes[0, 1].set_xlabel("Time (s)")
    axes[0, 1].set_ylabel("Velocity (m/s)")
    axes[0, 1].legend()

    axes[1, 0].plot(euler_result.time, euler_result.acceleration, color=ORANGE, label="Euler")
    axes[1, 0].plot(rk4_result.time, rk4_result.acceleration, color=BLUE, label="RK4")
    axes[1, 0].set_title("Acceleration vs time")
    axes[1, 0].set_xlabel("Time (s)")
    axes[1, 0].set_ylabel("Acceleration (m/s²)")
    axes[1, 0].legend()

    axes[1, 1].plot(common_time, altitude_error, color=PURPLE)
    axes[1, 1].set_title("Absolute altitude error |Euler - RK4|")
    axes[1, 1].set_xlabel("Time (s)")
    axes[1, 1].set_ylabel("Error (m)")

    for axis in axes.flat:
        axis.grid(alpha=0.25)
    figure.tight_layout()


def estimate_landing_position(wind_speed: float, flight_time: float) -> float:
    """Estimate lateral landing position from a constant crosswind.

    This is deliberately simple for the 1D project: positive wind gives a
    positive landing position, and the rocket is assumed to drift with the
    wind for the duration of the flight.
    """

    return wind_speed * flight_time


def run_monte_carlo(config: dict) -> dict[str, np.ndarray]:
    """Run randomised flights and return apogees, winds, and landing positions."""

    rng = np.random.default_rng(config["random_seed"])
    number_of_runs = config["monte_carlo_runs"]
    thrust_variation = config["thrust_variation"]

    apogees = np.empty(number_of_runs)
    winds = np.empty(number_of_runs)
    landing_positions = np.empty(number_of_runs)
    cd_scales = np.empty(number_of_runs)

    for index in range(number_of_runs):
        thrust_scale = rng.uniform(1.0 - thrust_variation, 1.0 + thrust_variation)
        wind_speed = rng.normal(0.0, config["wind_standard_deviation"])
        cd_scale = max(0.50, rng.normal(1.0, config["cd_standard_deviation"]))

        result = simulate_flight(
            config,
            method="rk4",
            thrust_scale=thrust_scale,
            cd_scale=cd_scale,
        )
        apogees[index] = result.apogee
        winds[index] = wind_speed
        cd_scales[index] = cd_scale
        landing_positions[index] = estimate_landing_position(
            wind_speed, result.landing_time
        )

    return {
        "apogees": apogees,
        "winds": winds,
        "landing_positions": landing_positions,
        "cd_scales": cd_scales,
    }


def summary_statistics(samples: np.ndarray) -> dict[str, float | tuple[float, float]]:
    """Return sample statistics and a 95% confidence interval for the mean."""

    mean = float(np.mean(samples))
    standard_deviation = float(np.std(samples, ddof=1))
    standard_error = standard_deviation / np.sqrt(samples.size)
    confidence_interval = (mean - 1.96 * standard_error, mean + 1.96 * standard_error)
    central_95_interval = tuple(np.percentile(samples, [2.5, 97.5]))
    return {
        "mean": mean,
        "standard_deviation": standard_deviation,
        "confidence_interval": confidence_interval,
        "central_95_interval": central_95_interval,
    }


def print_monte_carlo_summary(samples: dict[str, np.ndarray]) -> None:
    """Print Monte Carlo mean, spread, and 95% intervals."""

    print("\nMonte Carlo summary")
    print("-------------------")
    print(f"Number of simulations: {len(samples['apogees'])}")

    for name, values, unit in (
        ("Apogee", samples["apogees"], "m"),
        ("Landing position", samples["landing_positions"], "m"),
    ):
        stats = summary_statistics(values)
        ci_low, ci_high = stats["confidence_interval"]
        interval_low, interval_high = stats["central_95_interval"]
        print(f"\n{name}:")
        print(f"  Mean:                 {stats['mean']:.2f} {unit}")
        print(f"  Standard deviation:   {stats['standard_deviation']:.2f} {unit}")
        print(f"  95% CI for mean:      [{ci_low:.2f}, {ci_high:.2f}] {unit}")
        print(f"  Central 95% outcomes: [{interval_low:.2f}, {interval_high:.2f}] {unit}")


def plot_monte_carlo(samples: dict[str, np.ndarray]) -> None:
    """Plot Monte Carlo histograms with units and descriptive titles."""

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    figure.suptitle("Monte Carlo Results (500 simulated flights)", fontsize=14)

    axes[0].hist(samples["apogees"], bins=25, color=BLUE, edgecolor="white")
    axes[0].axvline(np.mean(samples["apogees"]), color=DARK_GRAY, linestyle="--", label="Mean")
    axes[0].set_title("Distribution of apogee")
    axes[0].set_xlabel("Apogee (m)")
    axes[0].set_ylabel("Number of simulations")
    axes[0].legend()

    axes[1].hist(
        samples["landing_positions"], bins=25, color=GREEN, edgecolor="white"
    )
    axes[1].axvline(
        np.mean(samples["landing_positions"]),
        color=DARK_GRAY,
        linestyle="--",
        label="Mean",
    )
    axes[1].set_title("Distribution of crosswind landing position")
    axes[1].set_xlabel("Landing position (m; positive = wind direction)")
    axes[1].set_ylabel("Number of simulations")
    axes[1].legend()

    for axis in axes:
        axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()


# ---------------------------------------------------------------------------
# Propellant comparison
# ---------------------------------------------------------------------------


def compare_propellants(config: dict) -> dict[str, dict[str, float]]:
    """Compare representative Isp values while keeping vehicle inputs fixed."""

    propellants = {
        "Solid APCP": 230.0,
        "Kerosene / LOX": 330.0,
        "Hydrogen / LOX": 450.0,
    }
    comparison = {}

    for name, isp in propellants.items():
        fuel_config = dict(config)
        fuel_config["isp"] = isp
        result = simulate_flight(fuel_config, method="rk4")
        comparison[name] = {"isp": isp, "apogee": result.apogee}

    print("\nPropellant comparison")
    print("---------------------")
    for name, values in comparison.items():
        print(
            f"{name:18s} Isp = {values['isp']:6.1f} s, "
            f"apogee = {values['apogee']:8.2f} m"
        )
    return comparison


def plot_propellant_comparison(comparison: dict[str, dict[str, float]]) -> None:
    """Plot Isp and resulting apogee as separate, single-axis charts."""

    names = list(comparison)
    isps = [comparison[name]["isp"] for name in names]
    apogees = [comparison[name]["apogee"] for name in names]
    colors = [BLUE, ORANGE, GREEN]
    positions = np.arange(len(names))

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    figure.suptitle("Representative Propellant Comparison", fontsize=14)

    axes[0].bar(positions, isps, color=colors, edgecolor="white")
    axes[0].set_title("Specific impulse")
    axes[0].set_ylabel("Isp (s)")
    axes[0].set_xticks(positions, names, rotation=15, ha="right")

    axes[1].bar(positions, apogees, color=colors, edgecolor="white")
    axes[1].set_title("Resulting simulated apogee")
    axes[1].set_ylabel("Apogee (m)")
    axes[1].set_xticks(positions, names, rotation=15, ha="right")

    for axis in axes:
        axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()


# ---------------------------------------------------------------------------
# Main program
# ---------------------------------------------------------------------------


def main() -> None:
    """Run all parts of the student project."""

    euler_result = simulate_flight(CONFIG, method="euler")
    rk4_result = simulate_flight(CONFIG, method="rk4")
    print_flight_summary("Euler result", euler_result)
    print_flight_summary("RK4 result", rk4_result)
    print(
        f"\nEuler/RK4 apogee difference: "
        f"{abs(euler_result.apogee - rk4_result.apogee):.4f} m"
    )
    plot_flight_comparison(euler_result, rk4_result)

    monte_carlo_samples = run_monte_carlo(CONFIG)
    print_monte_carlo_summary(monte_carlo_samples)
    plot_monte_carlo(monte_carlo_samples)

    comparison = compare_propellants(CONFIG)
    plot_propellant_comparison(comparison)

    # Display all figures together after calculations and printed reports are
    # complete. Close the windows to let the program exit.
    plt.show()


if __name__ == "__main__":
    main()
