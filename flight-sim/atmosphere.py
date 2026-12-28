"""Standard atmosphere model.

Provides :func:`isa`, the International Standard Atmosphere for altitudes
from sea level to 32 km, returning density, temperature, pressure, and
speed of sound.

Layers implemented
------------------
Troposphere (0-11 km)
    temperature lapse rate ``L = -0.0065 K/m``:

    T = T0 + L * h
    p = p0 * (T / T0)**(-g / (R * L))

Lower stratosphere (11-20 km)
    isothermal at ``T = 216.65 K``:

    p = p11 * exp(-g * (h - 11000) / (R * T))

Upper stratosphere (20-32 km)
    temperature lapse rate ``L = +0.001 K/m``:

    T = T20 + L * (h - 20000)
    p = p20 * (T / T20)**(-g / (R * L))

Inputs are clamped to [0, 32000] m so callers never leave the supported
range unintentionally.

All altitudes in this module are treated as geopotential altitude; over
the simulator's 0-32 km range the difference from geometric altitude is
negligible for an educational model.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import exp, isfinite, sqrt

# Standard atmosphere constants.
SEA_LEVEL_TEMPERATURE_K = 288.15
SEA_LEVEL_PRESSURE_PA = 101325.0
SEA_LEVEL_DENSITY_KG_M3 = 1.225
GRAVITY_M_S2 = 9.80665
GAS_CONSTANT_J_KG_K = 287.05287
RATIO_OF_SPECIFIC_HEATS = 1.4

# ISA layer boundaries in metres.
LAYER_0_M = 0.0
LAYER_1_M = 11_000.0
LAYER_2_M = 20_000.0
LAYER_3_M = 32_000.0

# Layer lapse rates in K/m.
LAPSE_TROPOSPHERE_K_M = -0.0065
LAPSE_LOWER_STRATOSPHERE_K_M = 0.0
LAPSE_UPPER_STRATOSPHERE_K_M = 0.001


@dataclass(frozen=True)
class Atmosphere:
    """Standard atmosphere values at one altitude.

    Attributes:
        density: Air density in kg/m^3.
        temperature: Air temperature in K.
        pressure: Static pressure in Pa.
        speed_of_sound: Speed of sound in m/s.
    """

    density: float
    temperature: float
    pressure: float
    speed_of_sound: float

    def __iter__(self):
        """Support tuple unpacking as (density, temperature, pressure, speed_of_sound)."""
        return iter(
            (self.density, self.temperature, self.pressure, self.speed_of_sound)
        )


def isa(altitude_m: float) -> Atmosphere:
    """Return standard atmosphere values for a given altitude.

    Altitude is clamped to [0, 32000] m and interpreted as geopotential
    altitude.

    Parameters:
        altitude_m: Altitude in metres.

    Returns:
        An :class:`Atmosphere` object that also unpacks as::

            rho, temperature, pressure, speed_of_sound = isa(altitude_m)
    """
    altitude = float(altitude_m)
    if not isfinite(altitude):
        raise ValueError(f"altitude must be finite, got {altitude!r}")
    altitude = min(max(altitude, LAYER_0_M), LAYER_3_M)

    if altitude <= LAYER_1_M:
        # Troposphere: linear temperature lapse.
        temperature = SEA_LEVEL_TEMPERATURE_K + LAPSE_TROPOSPHERE_K_M * altitude
        pressure = SEA_LEVEL_PRESSURE_PA * (
            temperature / SEA_LEVEL_TEMPERATURE_K
        ) ** (-GRAVITY_M_S2 / (GAS_CONSTANT_J_KG_K * LAPSE_TROPOSPHERE_K_M))
    elif altitude <= LAYER_2_M:
        # Lower stratosphere: isothermal lapse rate zero. Propagate pressure
        # from the top of the troposphere.
        temperature = SEA_LEVEL_TEMPERATURE_K + LAPSE_TROPOSPHERE_K_M * LAYER_1_M
        pressure_11km = SEA_LEVEL_PRESSURE_PA * (
            temperature / SEA_LEVEL_TEMPERATURE_K
        ) ** (-GRAVITY_M_S2 / (GAS_CONSTANT_J_KG_K * LAPSE_TROPOSPHERE_K_M))
        pressure = pressure_11km * exp(
            -GRAVITY_M_S2 * (altitude - LAYER_1_M) / (GAS_CONSTANT_J_KG_K * temperature)
        )
    else:
        # Upper stratosphere: positive lapse rate. Propagate pressure from
        # the top of the lower stratosphere.
        temperature_11km = (
            SEA_LEVEL_TEMPERATURE_K + LAPSE_TROPOSPHERE_K_M * LAYER_1_M
        )
        pressure_11km = SEA_LEVEL_PRESSURE_PA * (
            temperature_11km / SEA_LEVEL_TEMPERATURE_K
        ) ** (-GRAVITY_M_S2 / (GAS_CONSTANT_J_KG_K * LAPSE_TROPOSPHERE_K_M))
        temperature_20km = temperature_11km
        pressure_20km = pressure_11km * exp(
            -GRAVITY_M_S2 * (LAYER_2_M - LAYER_1_M)
            / (GAS_CONSTANT_J_KG_K * temperature_20km)
        )
        temperature = temperature_20km + LAPSE_UPPER_STRATOSPHERE_K_M * (
            altitude - LAYER_2_M
        )
        pressure = pressure_20km * (
            temperature / temperature_20km
        ) ** (
            -GRAVITY_M_S2 / (GAS_CONSTANT_J_KG_K * LAPSE_UPPER_STRATOSPHERE_K_M)
        )

    density = pressure / (GAS_CONSTANT_J_KG_K * temperature)
    speed_of_sound = float(
        sqrt(RATIO_OF_SPECIFIC_HEATS * GAS_CONSTANT_J_KG_K * temperature)
    )

    return Atmosphere(
        density=float(density),
        temperature=float(temperature),
        pressure=float(pressure),
        speed_of_sound=float(speed_of_sound),
    )
