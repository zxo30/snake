# 6DOF Flight Simulator

A complete, educational six-degree-of-freedom fixed-wing flight simulator in Python. It uses only NumPy and Matplotlib and is organized as flat modules for easy VS Code development.

> **Educational caveat:** this is a pedagogical rigid-body model, not a flight-certified simulator or a prediction/control tool for a real aircraft. It omits stall, compressibility, wind and gusts, ground contact, actuator lag, propulsion dynamics, structural limits, and validated aircraft data.

## Setup

```bash
cd flight-sim
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
python -m pip install -r requirements.txt
```

In VS Code, open the `flight-sim` folder itself and select the project virtual-environment interpreter with **Python: Select Interpreter**.

## Run

```bash
python main.py
python main.py --no-show
python main.py --csv logs/flight.csv
python main.py --interactive
```

The default run performs 30 seconds at 100 Hz, then opens a 3D North/East/Altitude trajectory and a seven-panel state-history plot. `--no-show` still constructs both figures but skips GUI display, which is useful for automation. `--csv` writes a new telemetry file and refuses to overwrite an existing path. Interactive mode uses Matplotlib key events only: focus the live figure and hold `W/S` for elevator, `A/D` for aileron, `Q/E` for rudder, `Shift/Ctrl` for throttle, and `Esc` to stop.

Press **F5** with the `Run Flight Sim` launch configuration after opening this folder as the VS Code workspace.

## Modules

- `atmosphere.py`: ISA atmosphere from 0 to 32 km, including density, temperature, pressure, and speed of sound.
- `aerodynamics.py`: validated `Aircraft` dataclass, air-data helper, and linear aerodynamic force/moment model.
- `integrator.py`: generic RK4 plus packing/unpacking of the 13-element state vector.
- `dynamics.py`: body/NED rigid-body equations, quaternion helpers, gravity projection, and thrust.
- `visualization.py`: trajectory/state-history plots and a Matplotlib keyboard HUD.
- `main.py`: trim initialization, scripted maneuver, interactive loop, CSV logging, and CLI.

## Conventions and equations

The inertial frame is North-East-Down (NED). Body axes are x-forward, y-right, z-down. The quaternion is body-to-NED in `(w, x, y, z)` order. Body velocity is air-relative velocity because the default wind is zero.

The simulator integrates:

```text
pos_dot = R_body_to_NED @ vel_body
vel_dot = -omega x vel + (F_aero + F_thrust + F_gravity) / mass
J @ omega_dot = M - omega x (J @ omega)
q_dot = 0.5 * q ⊗ [0, p, q, r]
```

The atmosphere uses the standard closed-form ISA barometric equations in the troposphere, isothermal lower stratosphere, and positive-lapse upper stratosphere. Aerodynamic forces use dynamic pressure and the requested linear coefficient model. For example:

```python
from atmosphere import isa
rho, temperature, pressure, speed_of_sound = isa(1_000.0)
```

```python
from dynamics import quat_to_rotmat
import numpy as np
assert np.allclose(quat_to_rotmat(np.array([1., 0., 0., 0.])), np.eye(3))
```

## Default maneuver

The initial condition is an approximate trimmed, wings-level, northbound flight state at 1,000 m and 60 m/s. The 30-second scripted sequence uses smooth 0.5-second control ramps:

1. 0–5 s: climb (`elevator=+0.10`)
2. 5–10 s: right turn (`aileron=+0.18`, `rudder=+0.10`, `elevator=+0.04`)
3. 10–20 s: level flight
4. 20–25 s: roll (`aileron=+0.30`)
5. 25–30 s: descent (`elevator=-0.10`)

## Headless verification

With dependencies installed, run:

```bash
MPLBACKEND=Agg python -m py_compile atmosphere.py aerodynamics.py integrator.py dynamics.py visualization.py main.py
MPLBACKEND=Agg python main.py --no-show
```

The run should finish without exceptions, create exactly 3,001 logged states internally, keep all values finite, and normalize the quaternion after every step. The plotting functions return figures and axes, making them straightforward to exercise in a standard-library smoke test.

## CSV schema

CSV rows include timestamp, NED position and derived altitude, body velocity and airspeed, alpha/beta, Euler angles, body rates, quaternion components, and the applied normalized controls. Units are included in every physical column name.
