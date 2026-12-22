"""Perfectly matched layers and the reflection they give on the grid."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import minimize

__all__ = ["Layer", "design", "reflection"]


@dataclass(frozen=True)
class Layer:
    r"""Convolutional perfectly matched layer.

    Inside the layer, each derivative normal to it is divided by

    .. math::
        s = \kappa + \frac{\sigma}{\alpha + i\omega},

    where :math:`\sigma` and :math:`\kappa - 1` grow with the depth as a power
    law, and :math:`\alpha` decreases linearly. The grid ends in a perfect
    conductor behind the layer.

    Parameters
    ----------
    cells
        Thickness in cells.
    r0
        Reflection of the continuous layer at normal incidence, which fixes the
        largest :math:`\sigma`. The grid adds its own reflection. A value that
        is too small makes it worse, see :func:`design`.
    order
        Exponent of the power law.
    kappa
        Largest value of :math:`\kappa`, at the outer end.
    alpha
        Largest value of :math:`\alpha`, at the inner end, in units of the
        inverse of the length. Below a frequency of :math:`\alpha/2\pi` the layer
        absorbs little. In three dimensions it lets out the static field of the
        sources, and 0.05 over the spacing is a good value. Otherwise, zero is.
    """

    cells: int = 10
    r0: float = 1e-8
    order: float = 3.0
    kappa: float = 1.0
    alpha: float = 0.0

    def __post_init__(self) -> None:
        if self.cells < 1:
            raise ValueError(f"cells must be 1 or more, got {self.cells}")
        if not 0 < self.r0 <= 1:
            raise ValueError(f"r0 must be between 0 and 1, got {self.r0}")
        if not self.order >= 0:
            raise ValueError(f"order must not be negative, got {self.order}")
        if not self.kappa >= 1:
            raise ValueError(f"kappa must be 1 or more, got {self.kappa}")
        if not self.alpha >= 0:
            raise ValueError(f"alpha must not be negative, got {self.alpha}")

    def coefficients(
        self, depth: ArrayLike, spacing: float, dt: float
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        r"""Coefficients of the update of a derivative ``d`` inside the layer.

        The derivative becomes ``d / kappa + psi``, with
        ``psi = b * psi + a * d`` at each step (Roden and Gedney, 2000).

        Parameters
        ----------
        depth
            Distance from the inner end, in cells.
        spacing
            Size of a cell.
        dt
            Time step.

        Returns
        -------
        a, b, kappa
            One value of each per depth.
        """
        fraction = np.asarray(depth, dtype=np.float64) / self.cells
        grading = fraction**self.order
        largest = -(self.order + 1) * np.log(self.r0) / (2 * self.cells * spacing)
        sigma = largest * grading
        kappa = 1 + (self.kappa - 1) * grading
        alpha = self.alpha * (1 - fraction)
        rate = sigma / kappa + alpha
        b = np.exp(-rate * dt)
        a = np.divide(sigma * (b - 1), kappa**2 * rate, out=np.zeros_like(sigma), where=rate > 0)
        return a, b, kappa


def reflection(
    layer: Layer,
    frequency: ArrayLike,
    angle: ArrayLike = 0.0,
    *,
    spacing: float,
    dt: float,
    permittivity: float = 1.0,
) -> NDArray[np.complex128]:
    r"""Reflection of a plane wave by the layer, as the simulation gives it.

    It solves the discrete equations of the layer for one frequency, so it
    includes the error of the grid and of the time step. A simulation with the
    same parameters measures the same value up to rounding.

    Parameters
    ----------
    layer
        Layer with the perfect conductor behind it.
    frequency
        Frequency of the wave, the inverse of its wavelength in vacuum.
    angle
        Angle of incidence in radians. Its sine is the ratio between the
        transverse and the total wavenumber on the grid.
    spacing
        Size of a cell in the direction normal to the layer.
    dt
        Time step.
    permittivity
        Relative permittivity of the medium.

    Returns
    -------
    ndarray
        Ratio between the reflected and the incident electric field at the
        inner end of the layer. The time dependence is
        :math:`e^{i\omega t}`.
    """
    omega, theta = np.broadcast_arrays(
        2 * np.pi * np.asarray(frequency, dtype=np.float64), np.asarray(angle, dtype=np.float64)
    )
    if not (np.all(omega > 0) and np.all(omega * dt < np.pi)):
        raise ValueError("the frequency must be positive and below 1 / (2 dt)")
    if not np.all(np.abs(theta) < np.pi / 2):
        raise ValueError("the angle must be between -pi / 2 and pi / 2")
    # Normal wavenumber on the grid, times half a cell.
    normal = 2 * np.sin(omega * dt / 2) / dt * np.sqrt(permittivity) * np.cos(theta)
    sine = normal * spacing / 2
    if np.any(sine >= 1):
        raise ValueError("the grid is too coarse for this frequency")

    shift = np.exp(-1j * omega * dt)

    def stretch(depth: float) -> NDArray[np.complex128]:
        a, b, kappa = layer.coefficients(depth, spacing, dt)
        return np.asarray(1 / kappa + a / (1 - b * shift), dtype=np.complex128)

    # From the conductor inwards. Each half cell gives one flux h = s de/dx.
    curvature = (normal * spacing) ** 2
    here = np.ones(omega.shape, dtype=np.complex128)
    flux = -stretch(layer.cells - 0.5) * here
    for depth in range(layer.cells - 1, 0, -1):
        flux = flux + curvature * here / stretch(depth)
        here = here - flux / stretch(depth - 0.5)
    before = here - (flux + curvature * here)
    phase = np.exp(2j * np.arcsin(sine))
    result: NDArray[np.complex128] = (here * phase - before) / (before - here / phase)
    return result


def design(
    cells: int,
    *,
    spacing: float,
    dt: float,
    frequencies: Sequence[float] | NDArray[np.float64],
    angles: Sequence[float] | NDArray[np.float64] = (0.0,),
    permittivity: float = 1.0,
    kappa: float = 1.0,
    alpha: float = 0.0,
) -> Layer:
    """Find the layer that reflects least for a band of frequencies and angles.

    It minimises the largest value of :func:`reflection` over all the pairs of
    frequency and angle, by changing ``r0`` and ``order``. No simulation is
    needed.

    Parameters
    ----------
    cells
        Thickness of the layer in cells.
    spacing, dt, permittivity
        As in :func:`reflection`.
    frequencies
        Frequencies that matter in the simulation.
    angles
        Angles of incidence that matter, in radians.
    kappa, alpha
        Those of the :class:`Layer`. They do not change.
    """
    frequency, angle = np.meshgrid(frequencies, angles)

    def layer(parameters: NDArray[np.float64]) -> Layer:
        exponent, order = np.clip(parameters, (0.0, 0.0), (100.0, 10.0))
        r0, order = float(10**-exponent), float(order)
        return Layer(cells=cells, r0=r0, order=order, kappa=kappa, alpha=alpha)

    def worst(parameters: NDArray[np.float64]) -> float:
        value = reflection(
            layer(parameters), frequency, angle, spacing=spacing, dt=dt, permittivity=permittivity
        )
        return float(np.log(np.abs(value).max()))

    options = {"xatol": 1e-3, "fatol": 1e-3}
    trials = [
        minimize(worst, (exponent, 3.0), method="Nelder-Mead", options=options)
        for exponent in (3.0, 6.0, 12.0)
    ]
    best = min(trials, key=lambda trial: float(trial.fun))
    return layer(best.x)
