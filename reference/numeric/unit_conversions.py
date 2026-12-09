"""T046: Typed and nonlinear unit conversions (I061, I062).

Implements:
1. Dimensional representation as small exponent vectors [L, M, T, I, Theta, N, J].
2. Dimension checking: rejects dimensionally incompatible conversions.
3. Explicit affine transformations for temperatures (C, F, K) including negative values.
4. Reciprocal transformations (e.g. mpg <-> L/100km).
5. Compound unit conversions (speed, area, volume, force, energy, pressure).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar


class IncompatibleDimensionsError(ValueError):
    """Raised when attempting to convert between quantities with different dimensions."""


class ReciprocalZeroDivisionError(ZeroDivisionError):
    """Raised when converting zero through a reciprocal transformation."""


@dataclass(frozen=True)
class Dimension:
    # SI base dimensions: Length, Mass, Time, Current, Temperature, Amount, Luminous
    l: int = 0
    m: int = 0
    t: int = 0
    i: int = 0
    theta: int = 0
    n: int = 0
    j: int = 0

    def as_tuple(self) -> tuple[int, int, int, int, int, int, int]:
        return (self.l, self.m, self.t, self.i, self.theta, self.n, self.j)

    def is_compatible(self, other: Dimension) -> bool:
        return self.as_tuple() == other.as_tuple()


@dataclass(frozen=True)
class UnitSpec:
    name: str
    dimension: Dimension
    scale_to_base: float
    offset_to_base: float = 0.0
    is_reciprocal: bool = False
    reciprocal_constant: float = 0.0  # used if is_reciprocal


# Base dimension singletons
DIM_DIMENSIONLESS = Dimension()
DIM_LENGTH = Dimension(l=1)
DIM_MASS = Dimension(m=1)
DIM_TIME = Dimension(t=1)
DIM_CURRENT = Dimension(i=1)
DIM_TEMP = Dimension(theta=1)
DIM_AMOUNT = Dimension(n=1)
DIM_LUMINOUS = Dimension(j=1)

# Derived dimensions
DIM_SPEED = Dimension(l=1, t=-1)
DIM_AREA = Dimension(l=2)
DIM_VOLUME = Dimension(l=3)
DIM_FORCE = Dimension(l=1, m=1, t=-2)
DIM_ENERGY = Dimension(l=2, m=1, t=-2)
DIM_POWER = Dimension(l=2, m=1, t=-3)
DIM_PRESSURE = Dimension(l=-1, m=1, t=-2)
DIM_FUEL_ECONOMY = Dimension(l=-2)  # Area^-1 or Volume / Length


UNIT_REGISTRY: dict[str, UnitSpec] = {
    # Length
    "m": UnitSpec("m", DIM_LENGTH, 1.0),
    "km": UnitSpec("km", DIM_LENGTH, 1000.0),
    "cm": UnitSpec("cm", DIM_LENGTH, 0.01),
    "mm": UnitSpec("mm", DIM_LENGTH, 0.001),
    "in": UnitSpec("in", DIM_LENGTH, 0.0254),
    "ft": UnitSpec("ft", DIM_LENGTH, 0.3048),
    "yd": UnitSpec("yd", DIM_LENGTH, 0.9144),
    "mi": UnitSpec("mi", DIM_LENGTH, 1609.344),

    # Mass
    "kg": UnitSpec("kg", DIM_MASS, 1.0),
    "g": UnitSpec("g", DIM_MASS, 0.001),
    "mg": UnitSpec("mg", DIM_MASS, 1e-6),
    "lb": UnitSpec("lb", DIM_MASS, 0.45359237),
    "oz": UnitSpec("oz", DIM_MASS, 0.028349523125),

    # Time
    "s": UnitSpec("s", DIM_TIME, 1.0),
    "min": UnitSpec("min", DIM_TIME, 60.0),
    "hr": UnitSpec("hr", DIM_TIME, 3600.0),
    "day": UnitSpec("day", DIM_TIME, 86400.0),

    # Current
    "A": UnitSpec("A", DIM_CURRENT, 1.0),
    "mA": UnitSpec("mA", DIM_CURRENT, 0.001),

    # Temperature (Base is Kelvin)
    "K": UnitSpec("K", DIM_TEMP, 1.0, 0.0),
    "C": UnitSpec("C", DIM_TEMP, 1.0, 273.15),
    "F": UnitSpec("F", DIM_TEMP, 5.0 / 9.0, 255.3722222222222),  # K = (F - 32) * 5/9 + 273.15 = F*5/9 + 255.372222...

    # Amount
    "mol": UnitSpec("mol", DIM_AMOUNT, 1.0),
    "mmol": UnitSpec("mmol", DIM_AMOUNT, 0.001),

    # Luminous
    "cd": UnitSpec("cd", DIM_LUMINOUS, 1.0),

    # Speed
    "m/s": UnitSpec("m/s", DIM_SPEED, 1.0),
    "km/h": UnitSpec("km/h", DIM_SPEED, 1000.0 / 3600.0),
    "mph": UnitSpec("mph", DIM_SPEED, 1609.344 / 3600.0),

    # Area
    "m^2": UnitSpec("m^2", DIM_AREA, 1.0),
    "ft^2": UnitSpec("ft^2", DIM_AREA, 0.3048 ** 2),

    # Volume
    "m^3": UnitSpec("m^3", DIM_VOLUME, 1.0),
    "L": UnitSpec("L", DIM_VOLUME, 0.001),
    "mL": UnitSpec("mL", DIM_VOLUME, 1e-6),
    "gal": UnitSpec("gal", DIM_VOLUME, 0.003785411784),

    # Force, Energy, Power, Pressure
    "N": UnitSpec("N", DIM_FORCE, 1.0),
    "J": UnitSpec("J", DIM_ENERGY, 1.0),
    "W": UnitSpec("W", DIM_POWER, 1.0),
    "Pa": UnitSpec("Pa", DIM_PRESSURE, 1.0),

    # Reciprocal fuel economies
    # Base: m^-2. mpg and L/100km
    "mpg": UnitSpec("mpg", DIM_FUEL_ECONOMY, 1.0, is_reciprocal=False),
    "L/100km": UnitSpec("L/100km", DIM_FUEL_ECONOMY, 1.0, is_reciprocal=True, reciprocal_constant=235.214583),
}


class UnitConverter:
    """Typed unit converter supporting dimension checking, affine transforms, and reciprocal units."""

    REGISTRY: ClassVar[dict[str, UnitSpec]] = UNIT_REGISTRY

    @classmethod
    def convert_typed(cls, value: float, from_unit_name: str, to_unit_name: str) -> float:
        """Arm 2: Typed conversion with dimension validation, affine scaling, and reciprocal logic."""
        if from_unit_name not in cls.REGISTRY:
            raise KeyError(f"Unknown source unit: {from_unit_name}")
        if to_unit_name not in cls.REGISTRY:
            raise KeyError(f"Unknown target unit: {to_unit_name}")

        u_from = cls.REGISTRY[from_unit_name]
        u_to = cls.REGISTRY[to_unit_name]

        if not u_from.dimension.is_compatible(u_to.dimension):
            raise IncompatibleDimensionsError(
                f"Cannot convert {from_unit_name} {u_from.dimension.as_tuple()} to {to_unit_name} {u_to.dimension.as_tuple()}"
            )

        # Handle reciprocal conversions (e.g. mpg <-> L/100km)
        if u_from.is_reciprocal != u_to.is_reciprocal:
            if abs(value) < 1e-12:
                raise ReciprocalZeroDivisionError("Reciprocal fuel economy conversion cannot divide by zero")
            constant = u_from.reciprocal_constant if u_from.is_reciprocal else u_to.reciprocal_constant
            return constant / value

        # Temperature affine handling
        if u_from.dimension == DIM_TEMP and u_to.dimension == DIM_TEMP:
            # Direct affine paths for exactness
            if u_from.name == u_to.name:
                return value
            if u_from.name == "C" and u_to.name == "F":
                return value * 1.8 + 32.0
            if u_from.name == "F" and u_to.name == "C":
                return (value - 32.0) * (5.0 / 9.0)
            if u_from.name == "C" and u_to.name == "K":
                return value + 273.15
            if u_from.name == "K" and u_to.name == "C":
                return value - 273.15
            if u_from.name == "F" and u_to.name == "K":
                return (value - 32.0) * (5.0 / 9.0) + 273.15
            if u_from.name == "K" and u_to.name == "F":
                return (value - 273.15) * 1.8 + 32.0

        # General linear conversion through base unit
        val_base = (value * u_from.scale_to_base) + u_from.offset_to_base
        val_target = (val_base - u_to.offset_to_base) / u_to.scale_to_base
        return val_target

    @classmethod
    def convert_naive_heuristic(cls, value: float, from_unit_name: str, to_unit_name: str) -> float:
        """Arm 1: Naive/heuristic converter that ignores dimensions and treats all transforms as linear ratios.
        
        Fails on temperature offsets, negative values, reciprocal quantities, and incompatible dimensions.
        """
        if from_unit_name not in cls.REGISTRY or to_unit_name not in cls.REGISTRY:
            return value
        u_from = cls.REGISTRY[from_unit_name]
        u_to = cls.REGISTRY[to_unit_name]
        # Ignores dimension check!
        # Ignores affine offset!
        # Ignores reciprocal!
        scale_ratio = u_from.scale_to_base / u_to.scale_to_base
        return value * scale_ratio
