"""Command-line entry point for the educational 6DOF flight simulator."""

import argparse
import csv
import os
import time
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np

from aerodynamics import Aircraft, compute_air_data, default_aircraft
from atmosphere import GRAVITY_M_S2, isa
from dynamics import quat_to_euler, step_6dof
from visualization import HUD, plot_states, plot_trajectory

DT_SECONDS = 0.01
DEMO_DURATION_SECONDS = 30.0
RAMP_SECONDS = 0.5


def _copy_state(state: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Return an independent state snapshot for history logging."""
    return {key: value.copy() for key, value in state.items()}


def _copy_controls(controls: Dict[str, float]) -> Dict[str, float]:
    """Return an independent control snapshot for history logging."""
    return {key: float(value) for key, value in controls.items()}


def create_trimmed_state(aircraft: Aircraft, altitude_m: float, airspeed_mps: float) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
    """Create an approximate wings-level, northbound trimmed initial condition."""
    if altitude_m < 0.0 or airspeed_mps <= 0.0:
        raise ValueError("altitude_m must be non-negative and airspeed_mps must be positive")
    atmosphere = isa(altitude_m)
    dynamic_pressure = 0.5 * atmosphere.density * airspeed_mps ** 2
    required_cl = aircraft.mass * GRAVITY_M_S2 / (dynamic_pressure * aircraft.wing_area)
    alpha = (required_cl - aircraft.CL0) / aircraft.CL_alpha
    alpha = float(np.clip(alpha, -np.deg2rad(45.0), np.deg2rad(45.0)))
    cl = aircraft.CL0 + aircraft.CL_alpha * alpha
    cd = aircraft.CD0 + aircraft.k * cl ** 2
    drag = dynamic_pressure * aircraft.wing_area * cd
    throttle = float(np.clip(drag / aircraft.max_thrust_N, 0.10, 1.0))
    state = {
        "pos": np.array([0.0, 0.0, -altitude_m], dtype=np.float64),
        "vel": np.array([airspeed_mps, 0.0, 0.0], dtype=np.float64),
        "quat": np.array([np.cos(alpha / 2.0), 0.0, np.sin(alpha / 2.0), 0.0], dtype=np.float64),
        "omega": np.zeros(3, dtype=np.float64),
    }
    controls = {"aileron": 0.0, "elevator": 0.0, "rudder": 0.0, "throttle": throttle}
    return state, controls


def _phase_target(time_s: float) -> Dict[str, float]:
    """Return the explicit normalized control target for the scripted maneuver."""
    if time_s < 5.0:
        return {"aileron": 0.0, "elevator": 0.10, "rudder": 0.0}
    if time_s < 10.0:
        return {"aileron": 0.18, "elevator": 0.04, "rudder": 0.10}
    if time_s < 20.0:
        return {"aileron": 0.0, "elevator": 0.0, "rudder": 0.0}
    if time_s < 25.0:
        return {"aileron": 0.30, "elevator": 0.0, "rudder": 0.0}
    return {"aileron": 0.0, "elevator": -0.10, "rudder": 0.0}


def _ramp(previous: float, target: float, dt: float, duration: float = RAMP_SECONDS) -> float:
    """Move one control toward target with a bounded linear ramp."""
    fraction = min(1.0, dt / duration)
    return previous + fraction * (target - previous)


def run_scripted(aircraft: Aircraft) -> Tuple[List[float], List[Dict[str, np.ndarray]], List[Dict[str, float]]]:
    """Run the deterministic 30-second scripted maneuver."""
    state, controls = create_trimmed_state(aircraft, 1000.0, 60.0)
    times = [0.0]
    states = [_copy_state(state)]
    controls_history = [_copy_controls(controls)]
    steps = int(round(DEMO_DURATION_SECONDS / DT_SECONDS))
    for index in range(steps):
        time_s = index * DT_SECONDS
        target = _phase_target(time_s)
        for key in ("aileron", "elevator", "rudder"):
            controls[key] = _ramp(controls[key], target[key], DT_SECONDS)
        state = step_6dof(state, controls, aircraft, DT_SECONDS)
        times.append((index + 1) * DT_SECONDS)
        states.append(_copy_state(state))
        controls_history.append(_copy_controls(controls))
    return times, states, controls_history


def _telemetry_row(time_s: float, state: Dict[str, np.ndarray], controls: Dict[str, float]) -> Dict[str, Any]:
    """Build one self-describing CSV row."""
    air_data = compute_air_data(state["vel"])
    roll, pitch, yaw = quat_to_euler(state["quat"])
    return {
        "time_s": time_s,
        "north_m": state["pos"][0], "east_m": state["pos"][1], "down_m": state["pos"][2], "altitude_m": -state["pos"][2],
        "u_mps": state["vel"][0], "v_mps": state["vel"][1], "w_mps": state["vel"][2], "airspeed_mps": air_data.speed,
        "alpha_deg": np.degrees(air_data.alpha), "beta_deg": np.degrees(air_data.beta),
        "roll_deg": np.degrees(roll), "pitch_deg": np.degrees(pitch), "heading_deg": np.degrees(yaw),
        "p_rad_s": state["omega"][0], "q_rad_s": state["omega"][1], "r_rad_s": state["omega"][2],
        "quat_w": state["quat"][0], "quat_x": state["quat"][1], "quat_y": state["quat"][2], "quat_z": state["quat"][3],
        "aileron": controls["aileron"], "elevator": controls["elevator"], "rudder": controls["rudder"], "throttle": controls["throttle"],
    }


def write_csv(path: str, times: Sequence[float], states: Sequence[Dict[str, np.ndarray]], controls_history: Sequence[Dict[str, float]]) -> None:
    """Write aligned simulation histories to a new UTF-8 CSV file."""
    if not (len(times) == len(states) == len(controls_history)):
        raise ValueError("times, states, and controls_history must have equal lengths")
    if not times:
        raise ValueError("histories must not be empty")
    destination = os.path.abspath(path)
    if os.path.exists(destination):
        raise FileExistsError(f"CSV destination already exists: {path}")
    parent = os.path.dirname(destination)
    if not os.path.isdir(parent):
        raise FileNotFoundError(f"CSV parent directory does not exist: {parent}")
    rows = [_telemetry_row(t, s, c) for t, s, c in zip(times, states, controls_history)]
    with open(destination, "x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def run_interactive(aircraft: Aircraft) -> Tuple[List[float], List[Dict[str, np.ndarray]], List[Dict[str, float]]]:
    """Run the fixed-step simulator until Escape or the live window closes."""
    state, initial_controls = create_trimmed_state(aircraft, 1000.0, 60.0)
    times = [0.0]
    states = [_copy_state(state)]
    controls_history = [_copy_controls(initial_controls)]
    figure = plt.figure(figsize=(11, 7))
    axis = figure.add_subplot(111, projection="3d")
    axis.set_title("Interactive 6DOF Flight HUD")
    axis.set_xlabel("North (m)"); axis.set_ylabel("East (m)"); axis.set_zlabel("Altitude (m)")
    line, = axis.plot([], [], [], color="#1769aa")
    hud = HUD(figure, initial_controls["throttle"])
    wall_start = time.perf_counter()
    sim_time = 0.0
    last_draw = 0
    while not hud.stop_requested and plt.fignum_exists(figure.number):
        elapsed = time.perf_counter() - wall_start
        catch_up = 0
        while sim_time + DT_SECONDS <= elapsed and catch_up < 5:
            controls = hud.update_controls(DT_SECONDS)
            state = step_6dof(state, controls, aircraft, DT_SECONDS)
            sim_time += DT_SECONDS
            times.append(sim_time); states.append(_copy_state(state)); controls_history.append(_copy_controls(controls))
            catch_up += 1
        if len(states) - last_draw >= 5:
            positions = np.asarray([item["pos"] for item in states])
            line.set_data(positions[:, 0], positions[:, 1]); line.set_3d_properties(-positions[:, 2])
            air_data = compute_air_data(state["vel"])
            roll, pitch, yaw = quat_to_euler(state["quat"])
            hud.set_telemetry(f"t={sim_time:7.2f} s\nalt={-state['pos'][2]:7.1f} m\nV={air_data.speed:6.1f} m/s\nalpha={np.degrees(air_data.alpha):6.2f} deg\nroll={np.degrees(roll):6.1f} deg\npitch={np.degrees(pitch):6.1f} deg\nheading={np.degrees(yaw):6.1f} deg\nthrottle={controls['throttle']:.2f}")
            figure.canvas.draw_idle(); plt.pause(0.001); last_draw = len(states)
        else:
            plt.pause(0.001)
    hud.disconnect()
    return times, states, controls_history


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(description="Educational 6DOF flight simulator")
    parser.add_argument("--interactive", action="store_true", help="run keyboard-controlled HUD mode")
    parser.add_argument("--csv", metavar="PATH", help="write telemetry CSV to a new path")
    parser.add_argument("--no-show", action="store_true", help="create plots without opening a GUI")
    return parser


def main(argv: Sequence[str] = None) -> int:
    """Run scripted or interactive simulation and return a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    aircraft = default_aircraft()
    try:
        if args.interactive:
            times, states, controls_history = run_interactive(aircraft)
        else:
            times, states, controls_history = run_scripted(aircraft)
        if args.csv:
            write_csv(args.csv, times, states, controls_history)
        trajectory_fig, _ = plot_trajectory(states)
        states_fig, _ = plot_states(times, states)
        if args.no_show:
            plt.close(trajectory_fig); plt.close(states_fig)
        else:
            plt.show()
    except (FileExistsError, FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
