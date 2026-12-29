"""Matplotlib visualization and keyboard HUD for the flight simulator."""

from typing import Any, Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np

from aerodynamics import compute_air_data
from dynamics import quat_to_euler

__all__ = ["plot_trajectory", "plot_states", "HUD"]


def _validate_history(states: Sequence[Dict[str, Any]]) -> None:
    """Validate that a plotting state sequence is non-empty."""
    if not states:
        raise ValueError("states must not be empty")


def plot_trajectory(traj: Sequence[Dict[str, Any]]) -> Tuple[Any, Any]:
    """Plot North/East/positive-up altitude trajectory and return figure/axes."""
    _validate_history(traj)
    positions = np.asarray([state["pos"] for state in traj], dtype=np.float64)
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError("each state must contain pos with shape (3,)")

    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(positions[:, 0], positions[:, 1], -positions[:, 2], color="#1769aa", linewidth=2)
    ax.scatter(positions[0, 0], positions[0, 1], -positions[0, 2], color="#2e7d32", s=45, label="Start")
    ax.scatter(positions[-1, 0], positions[-1, 1], -positions[-1, 2], color="#c62828", s=45, label="End")
    ax.set_title("6DOF Flight Trajectory")
    ax.set_xlabel("North (m)")
    ax.set_ylabel("East (m)")
    ax.set_zlabel("Altitude (m)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig, ax


def _state_telemetry(states: Sequence[Dict[str, Any]]) -> Dict[str, np.ndarray]:
    """Derive plotted telemetry from raw states."""
    altitude: List[float] = []
    airspeed: List[float] = []
    alpha: List[float] = []
    beta: List[float] = []
    roll: List[float] = []
    pitch: List[float] = []
    heading: List[float] = []
    for state in states:
        altitude.append(float(-state["pos"][2]))
        air_data = compute_air_data(state["vel"])
        airspeed.append(air_data.speed)
        alpha.append(np.degrees(air_data.alpha))
        beta.append(np.degrees(air_data.beta))
        euler = quat_to_euler(state["quat"])
        roll.append(np.degrees(euler[0]))
        pitch.append(np.degrees(euler[1]))
        heading.append(np.degrees(euler[2]))
    return {
        "altitude": np.asarray(altitude),
        "airspeed": np.asarray(airspeed),
        "alpha": np.asarray(alpha),
        "beta": np.asarray(beta),
        "roll": np.asarray(roll),
        "pitch": np.asarray(pitch),
        "heading": np.unwrap(np.radians(heading)) * 180.0 / np.pi,
    }


def plot_states(
    times: Sequence[float], states: Sequence[Dict[str, Any]]
) -> Tuple[Any, np.ndarray]:
    """Plot seven state histories in a readable 4x2 layout.

    The eighth panel is a compact summary. Angles are displayed in degrees;
    heading is unwrapped so a continuous turn remains visually continuous.
    """
    _validate_history(states)
    if len(times) != len(states):
        raise ValueError("times and states must have equal lengths")
    time_array = np.asarray(times, dtype=np.float64)
    if time_array.ndim != 1 or not np.all(np.isfinite(time_array)):
        raise ValueError("times must be a finite one-dimensional sequence")

    telemetry = _state_telemetry(states)
    fig, axes = plt.subplots(4, 2, figsize=(13, 12), sharex=True)
    flat_axes = axes.ravel()
    specifications = [
        ("altitude", "Altitude", "Altitude (m)"),
        ("airspeed", "Airspeed", "Airspeed (m/s)"),
        ("alpha", "Angle of attack", "Alpha (deg)"),
        ("beta", "Sideslip", "Beta (deg)"),
        ("pitch", "Pitch", "Pitch (deg)"),
        ("roll", "Roll", "Roll (deg)"),
        ("heading", "Heading", "Heading (deg)"),
    ]
    for axis, (key, title, ylabel) in zip(flat_axes, specifications):
        axis.plot(time_array, telemetry[key], color="#1769aa", linewidth=1.5)
        axis.set_title(title)
        axis.set_ylabel(ylabel)
        axis.grid(True, alpha=0.3)
    for axis in flat_axes[6:8]:
        axis.set_xlabel("Time (s)")
    summary = flat_axes[7]
    summary.clear()
    summary.axis("off")
    summary.text(
        0.05,
        0.75,
        "Educational rigid-body model\n\n"
        f"Duration: {time_array[-1] - time_array[0]:.2f} s\n"
        f"Samples: {len(states)}\n"
        f"Final altitude: {telemetry['altitude'][-1]:.1f} m\n"
        f"Final airspeed: {telemetry['airspeed'][-1]:.1f} m/s",
        transform=summary.transAxes,
        va="top",
    )
    fig.suptitle("6DOF Flight State History", fontsize=15)
    fig.tight_layout()
    return fig, flat_axes


class HUD:
    """Matplotlib keyboard HUD using key press/release events, not OS hooks."""

    def __init__(self, figure: Any, initial_throttle: float = 0.5) -> None:
        """Create a HUD attached to a figure and initialize controls."""
        self.figure = figure
        self.active_keys = set()
        self.controls = {
            "aileron": 0.0,
            "elevator": 0.0,
            "rudder": 0.0,
            "throttle": float(np.clip(initial_throttle, 0.0, 1.0)),
        }
        self.stop_requested = False
        self._press_connection = figure.canvas.mpl_connect("key_press_event", self._on_key_press)
        self._release_connection = figure.canvas.mpl_connect("key_release_event", self._on_key_release)
        self._close_connection = figure.canvas.mpl_connect("close_event", self._on_close)
        self.telemetry_text = figure.text(0.02, 0.96, "", va="top", family="monospace")
        figure.text(
            0.02,
            0.02,
            "W/S elevator  A/D aileron  Q/E rudder  Shift/Ctrl throttle  Esc stop",
            fontsize=9,
        )

    def _on_key_press(self, event: Any) -> None:
        """Record a pressed key and handle the Escape stop command."""
        key = event.key or ""
        if key == "escape":
            self.stop_requested = True
        else:
            self.active_keys.add(key.lower())

    def _on_key_release(self, event: Any) -> None:
        """Remove a released key; surfaces return to neutral through update."""
        self.active_keys.discard((event.key or "").lower())

    def _on_close(self, _event: Any) -> None:
        """Stop simulation when the live window is closed."""
        self.stop_requested = True

    def update_controls(self, dt: float) -> Dict[str, float]:
        """Derive held-key surface commands and integrate throttle changes."""
        self.controls["elevator"] = float(("w" in self.active_keys) - ("s" in self.active_keys))
        self.controls["aileron"] = float(("d" in self.active_keys) - ("a" in self.active_keys))
        self.controls["rudder"] = float(("e" in self.active_keys) - ("q" in self.active_keys))
        throttle_rate = 0.35
        if "shift" in self.active_keys:
            self.controls["throttle"] += throttle_rate * dt
        if "control" in self.active_keys or "ctrl" in self.active_keys:
            self.controls["throttle"] -= throttle_rate * dt
        self.controls["throttle"] = float(np.clip(self.controls["throttle"], 0.0, 1.0))
        return self.controls.copy()

    def set_telemetry(self, telemetry: str) -> None:
        """Replace the text shown in the HUD telemetry block."""
        self.telemetry_text.set_text(telemetry)

    def disconnect(self) -> None:
        """Disconnect callbacks owned by this HUD."""
        self.figure.canvas.mpl_disconnect(self._press_connection)
        self.figure.canvas.mpl_disconnect(self._release_connection)
        self.figure.canvas.mpl_disconnect(self._close_connection)
