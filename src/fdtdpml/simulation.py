"""Finite differences in the time domain on the Yee grid, in one and two dimensions."""

from __future__ import annotations

import operator
from collections.abc import Callable, Iterator, Sequence
from typing import Any, Literal, NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

from fdtdpml.layer import Layer

__all__ = ["Simulation"]

Boundary = Layer | Literal["conductor", "periodic"]
Boundaries = Boundary | Sequence[Boundary | tuple[Boundary, Boundary]]
Waveform = Callable[[float], ArrayLike]

# Sign of the derivative of the electric field along x and y in Faraday's law.
_SIGNS = (1, -1)


class _Slab(NamedTuple):
    """Part of a field inside a layer, with the memory of its derivative."""

    region: tuple[slice | int, ...]
    a: NDArray[np.float64]
    b: NDArray[np.float64]
    kappa: NDArray[np.float64]
    memory: NDArray[np.float64]


class Simulation:
    r"""Electromagnetic waves with the electric field along z.

    The equations are, with :math:`c = \varepsilon_0 = \mu_0 = 1`,

    .. math::
        \varepsilon \frac{\partial E_z}{\partial t} + \sigma E_z =
            \frac{\partial H_y}{\partial x} - \frac{\partial H_x}{\partial y} - J_z, \qquad
        \frac{\partial H_x}{\partial t} = -\frac{\partial E_z}{\partial y}, \qquad
        \frac{\partial H_y}{\partial t} = \frac{\partial E_z}{\partial x}.

    In one dimension there is no y. Lengths can be in any unit, and the time is
    then in that unit over the speed of light.

    Parameters
    ----------
    shape
        Number of points along each axis, one or two. The layers go outside.
    spacing
        Distance between points: one number, or one per axis.
    boundaries
        What there is at the ends of the grid: a :class:`Layer`,
        ``"conductor"`` or ``"periodic"``. One value for all of them, or one per
        axis. The value of an axis can be a pair, for its two ends.
    permittivity
        Relative permittivity, a number or an array of shape ``shape``. The
        layers continue the values at the ends.
    conductivity
        Conductivity :math:`\sigma`, in the same way.
    dt
        Time step. By default, 0.95 times the largest stable one.

    Attributes
    ----------
    time
        Time of the electric field. The magnetic field is half a step behind.
    dt
        Time step.
    """

    def __init__(
        self,
        shape: int | Sequence[int],
        spacing: float | Sequence[float],
        *,
        boundaries: Boundaries = Layer(),  # noqa: B008
        permittivity: ArrayLike = 1.0,
        conductivity: ArrayLike = 0.0,
        dt: float | None = None,
    ) -> None:
        self.shape = tuple(operator.index(n) for n in np.atleast_1d(shape))
        ndim = len(self.shape)
        if ndim not in (1, 2) or min(self.shape) < 3:
            raise ValueError(f"shape must have one or two numbers, 3 or more each, got {shape}")
        self.spacing = tuple(float(d) for d in np.broadcast_to(spacing, ndim))
        if not all(np.isfinite(d) and d > 0 for d in self.spacing):
            raise ValueError(f"spacing must be finite and positive, got {spacing}")
        self._ends = _ends(boundaries, ndim)

        before = [low.cells if isinstance(low, Layer) else 0 for low, _ in self._ends]
        after = [high.cells if isinstance(high, Layer) else 0 for _, high in self._ends]
        self._inside = tuple(slice(b, b + n) for b, n in zip(before, self.shape, strict=True))
        padding = list(zip(before, after, strict=True))
        epsilon = np.pad(self._material(permittivity, "permittivity"), padding, mode="edge")
        sigma = np.pad(self._material(conductivity, "conductivity"), padding, mode="edge")
        if not np.all(epsilon > 0):
            raise ValueError("the permittivity must be positive")
        if not np.all(sigma >= 0):
            raise ValueError("the conductivity must not be negative")

        limit = np.sqrt(epsilon.min() / sum(d**-2 for d in self.spacing))
        self.dt = 0.95 * limit if dt is None else float(dt)
        if not 0 < self.dt <= limit * (1 + 1e-12):
            raise ValueError(f"dt must be positive and at most {limit:g}, got {dt}")

        loss = sigma * self.dt / (2 * epsilon)
        self._keep = (1 - loss) / (1 + loss)
        self._gain = self.dt / epsilon / (1 + loss)
        self.time = 0.0
        self._e = np.zeros(epsilon.shape)
        self._h = [np.zeros(self._staggered(epsilon.shape, axis)) for axis in range(ndim)]
        # Space for the derivatives, to not allocate it at each step.
        self._slope_e = np.empty_like(self._e)
        self._slopes_h = [np.empty_like(h) for h in self._h]
        sides = [
            (layer, axis, high)
            for axis, ends in enumerate(self._ends)
            for layer, high in zip(ends, (False, True), strict=True)
            if isinstance(layer, Layer)
        ]
        # The points of the field in a layer are at depths 1, 2... in cells, and
        # those of the magnetic field at 0.5, 1.5...
        self._slabs_e = [self._slab(self._e, 1.0, *side) for side in sides]
        self._slabs_h = [self._slab(self._h[side[1]], 0.5, *side) for side in sides]

    @property
    def coordinates(self) -> tuple[NDArray[np.float64], ...]:
        """Positions of the points along each axis, from zero."""
        ends = ((n - 1) * d for n, d in zip(self.shape, self.spacing, strict=True))
        return tuple(np.linspace(0, end, n) for end, n in zip(ends, self.shape, strict=True))

    @property
    def ez(self) -> NDArray[np.float64]:
        """Electric field, without the layers. It can be modified."""
        return self._e[self._inside]

    @property
    def hy(self) -> NDArray[np.float64]:
        """Magnetic field along y, halfway between the points along x."""
        return self._h[0][self._between(0)]

    @property
    def hx(self) -> NDArray[np.float64]:
        """Magnetic field along x, halfway between the points along y."""
        if len(self.shape) == 1:
            raise AttributeError("there is no hx in one dimension")
        return self._h[1][self._between(1)]

    def run(
        self,
        steps: int,
        *,
        sources: Sequence[tuple[Any, Waveform]] = (),
        probes: Sequence[Any] = (),
    ) -> NDArray[np.float64]:
        """Advance a number of time steps.

        Parameters
        ----------
        steps
            Number of steps.
        sources
            Pairs of a position and a current. The position is an index of
            :attr:`ez`, and the current a function of the time. In two
            dimensions it is the current of a wire along z, and in one, the
            current of a sheet per unit of length. If the index selects several
            points, each one has that current.
        probes
            Indices of the points where the electric field is recorded.

        Returns
        -------
        ndarray
            Electric field at each probe after each step, of shape
            ``(steps, len(probes))``.
        """
        inside, gain = self.ez, self._gain[self._inside] / np.prod(self.spacing)
        record = np.empty((steps, len(probes)))
        for step in range(steps):
            self._update_h()
            self._update_e()
            for position, current in sources:
                inside[position] -= gain[position] * current(self.time + self.dt / 2)
            self._ground()
            self.time += self.dt
            for column, position in enumerate(probes):
                record[step, column] = inside[position]
        return record

    def _update_h(self) -> None:
        slabs = iter(self._slabs_h)
        for axis, (h, slope) in enumerate(zip(self._h, self._slopes_h, strict=True)):
            if self._periodic(axis):
                slope[:] = np.roll(self._e, -1, axis)
                slope -= self._e
            else:
                after, before = _along(axis, slice(1, None)), _along(axis, slice(-1))
                np.subtract(self._e[after], self._e[before], out=slope)
            slope *= _SIGNS[axis] * self.dt / self.spacing[axis]
            self._stretch(slope, axis, slabs)
            h += slope

    def _update_e(self) -> None:
        slabs = iter(self._slabs_e)
        slope = self._slope_e
        self._e *= self._keep
        for axis, h in enumerate(self._h):
            if self._periodic(axis):
                np.subtract(h, np.roll(h, 1, axis), out=slope)
            else:
                slope[_along(axis, 0)] = 0
                slope[_along(axis, -1)] = 0
                after, before = _along(axis, slice(1, None)), _along(axis, slice(-1))
                np.subtract(h[after], h[before], out=slope[_along(axis, slice(1, -1))])
            slope *= _SIGNS[axis] / self.spacing[axis]
            self._stretch(slope, axis, slabs)
            slope *= self._gain
            self._e += slope

    def _stretch(self, slope: NDArray[np.float64], axis: int, slabs: Iterator[_Slab]) -> None:
        """Apply the layers at the ends of an axis to a derivative along it."""
        for end in self._ends[axis]:
            if isinstance(end, Layer):
                region, a, b, kappa, memory = next(slabs)
                part = slope[region]
                memory *= b
                memory += a * part
                part /= kappa
                part += memory

    def _ground(self) -> None:
        """Set the field to zero at the conductors."""
        for axis in range(len(self.shape)):
            if not self._periodic(axis):
                self._e[_along(axis, 0)] = 0
                self._e[_along(axis, -1)] = 0

    def _periodic(self, axis: int) -> bool:
        return self._ends[axis][0] == "periodic"

    def _staggered(self, shape: tuple[int, ...], axis: int) -> tuple[int, ...]:
        """Shape of the magnetic field between points along an axis."""
        return tuple(n - (k == axis and not self._periodic(k)) for k, n in enumerate(shape))

    def _between(self, axis: int) -> tuple[slice, ...]:
        """Region of the magnetic field between points of the inside."""
        region = list(self._inside)
        if not self._periodic(axis):
            region[axis] = slice(region[axis].start, region[axis].stop - 1)
        return tuple(region)

    def _material(self, values: ArrayLike, name: str) -> NDArray[np.float64]:
        array = np.asarray(values, dtype=np.float64)
        if array.shape not in ((), self.shape):
            raise ValueError(f"the {name} has shape {array.shape}, the grid has {self.shape}")
        if not np.all(np.isfinite(array)):
            raise ValueError(f"the {name} must be finite")
        return np.broadcast_to(array, self.shape)

    def _slab(
        self, field: NDArray[np.float64], first: float, layer: Layer, axis: int, high: bool
    ) -> _Slab:
        """Coefficients of a layer for a field whose first point is at that depth."""
        size = field.shape[axis]
        region = _along(axis, slice(size - layer.cells, size) if high else slice(layer.cells))
        depth = first + np.arange(layer.cells)
        shape = [1] * field.ndim
        shape[axis] = -1
        a, b, kappa = (
            values.reshape(shape)
            for values in layer.coefficients(
                depth if high else depth[::-1], self.spacing[axis], self.dt
            )
        )
        return _Slab(region, a, b, kappa, np.zeros_like(field[region]))


def _along(axis: int, index: int | slice) -> tuple[slice | int, ...]:
    return (*[slice(None)] * axis, index)


def _ends(boundaries: Boundaries, ndim: int) -> list[tuple[Boundary, Boundary]]:
    """Pair of boundaries of each axis."""
    if isinstance(boundaries, Layer | str):
        boundaries = [boundaries] * ndim
    if len(boundaries) != ndim:
        raise ValueError(f"boundaries must have one value per axis, got {len(boundaries)}")
    ends = []
    for boundary in boundaries:
        low, high = (boundary, boundary) if isinstance(boundary, Layer | str) else boundary
        for end in (low, high):
            if not isinstance(end, Layer) and end not in ("conductor", "periodic"):
                raise ValueError(f'a boundary is a Layer, "conductor" or "periodic", got {end!r}')
        if (low == "periodic") != (high == "periodic"):
            raise ValueError("an axis must be periodic at both ends or at none")
        ends.append((low, high))
    return ends
