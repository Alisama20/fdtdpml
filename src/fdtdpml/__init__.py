"""FDTD in one, two and three dimensions, with absorbing layers of known reflection."""

from fdtdpml.layer import Layer, design, reflection
from fdtdpml.monitors import Power, Spectrum
from fdtdpml.simulation import Simulation

__version__ = "0.2.0"

__all__ = ["Layer", "Power", "Simulation", "Spectrum", "design", "reflection"]
