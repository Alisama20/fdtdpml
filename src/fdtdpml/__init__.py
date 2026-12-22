"""FDTD in one and two dimensions, with absorbing layers of known reflection."""

from fdtdpml.layer import Layer, design, reflection
from fdtdpml.simulation import Simulation

__version__ = "0.1.0"

__all__ = ["Layer", "Simulation", "design", "reflection"]
