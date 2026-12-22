"""Fourier transforms of the field, computed while the simulation runs."""

from __future__ import annotations

import operator
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, NamedTuple, Protocol, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

if TYPE_CHECKING:
    from fdtdpml.simulation import Component, Simulation

__all__ = ["Power", "Spectrum"]

Array = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]


class Monitor(Protocol):
    """What a simulation needs from a monitor."""

    def attach(self, simulation: Simulation) -> None:
        """Prepare to follow a simulation."""

    def record(self) -> None:
        """Add the field after a step."""


class _Transform:
    """What the two monitors share: the frequencies, the simulation and the phases."""

    def __init__(self, frequencies: ArrayLike) -> None:
        self.frequencies = np.atleast_1d(np.asarray(frequencies, dtype=np.float64))
        self._simulation: Simulation | None = None

    def attach(self, simulation: Simulation) -> None:
        """Prepare to follow a simulation. It is called by :meth:`Simulation.run`."""
        if self._simulation is None:
            self._simulation = simulation
            self._prepare(simulation)
        elif self._simulation is not simulation:
            raise ValueError("a monitor can only follow one simulation")

    def _prepare(self, simulation: Simulation) -> None:
        raise NotImplementedError

    def _phases(self, magnetic: bool) -> ComplexArray:
        """Phases of the last step. The magnetic field is half a step behind."""
        assert self._simulation is not None
        time = self._simulation.time - magnetic * self._simulation.dt / 2
        phases = np.exp(-2j * np.pi * self.frequencies * time) * self._simulation.dt
        return np.asarray(phases, dtype=np.complex128)


class Spectrum(_Transform):
    r"""Fourier transform of a component of the field at some points.

    It is :math:`\sum_n F(t_n)\,e^{-i\omega t_n}\,\Delta t`, and only the sum is
    stored.

    Parameters
    ----------
    frequencies
        Frequencies, one or several.
    position
        Index of the points in the component. By default, all of them.
    component
        Name of the component. By default, the one along z.

    Attributes
    ----------
    values
        Transform, of shape ``(frequencies, *points)``.
    """

    def __init__(
        self, frequencies: ArrayLike, position: Any = ..., component: Component | None = None
    ) -> None:
        super().__init__(frequencies)
        self._position = position
        self._component = component
        self.values: ComplexArray = np.zeros(0, dtype=np.complex128)

    def _prepare(self, simulation: Simulation) -> None:
        component = self._component or simulation.main
        self._field = simulation.field(component)
        self._is_magnetic = component.startswith("h")
        shape = np.shape(self._field[self._position])
        self.values = np.zeros((len(self.frequencies), *shape), dtype=np.complex128)

    def record(self) -> None:
        """Add the field after a step."""
        phases = self._phases(self._is_magnetic)
        self.values += np.multiply.outer(phases, self._field[self._position])


class _Product(NamedTuple):
    """An electric and a magnetic component that carry power across a face."""

    electric: Array
    magnetic: tuple[Array, Array]
    weights: Array
    electric_sum: ComplexArray
    magnetic_sum: ComplexArray


class Power(_Transform):
    r"""Power that crosses a surface at each frequency.

    It is the integral of :math:`\mathrm{Re}(E\times H^*)/2`, with the transforms
    of the fields as in :class:`Spectrum`. Without losses or sources, the power
    that leaves a closed box is zero up to rounding.

    Parameters
    ----------
    frequencies
        Frequencies, one or several.
    region
        Region of the points, with one entry per axis. With an integer and
        slices for the other axes, it is a plane, and the power towards higher
        indices is positive. With slices only, it is a closed box, and the power
        that leaves it is positive. Each slice goes from its first point to its
        last one. Over a periodic axis, ``slice(None)`` is a whole period.
    """

    def __init__(self, frequencies: ArrayLike, region: int | slice | Sequence[int | slice]) -> None:
        super().__init__(frequencies)
        self._region = tuple(region) if isinstance(region, Sequence) else (region,)
        self._products: list[_Product] = []

    @property
    def values(self) -> Array:
        """Power at each frequency."""
        total = np.zeros(len(self.frequencies))
        for product in self._products:
            density = (product.electric_sum * product.magnetic_sum.conj()).real
            total += (density * product.weights).reshape(len(total), -1).sum(axis=1) / 2
        return total

    def _prepare(self, simulation: Simulation) -> None:
        shape = simulation.shape
        if len(self._region) != len(shape):
            raise ValueError(f"the region has {len(self._region)} axes, the grid has {len(shape)}")
        if any(isinstance(entry, slice) and entry.step not in (None, 1) for entry in self._region):
            raise ValueError("the slices of the region must have a step of 1")
        fixed = [k for k, entry in enumerate(self._region) if not isinstance(entry, slice)]
        if len(fixed) > 1:
            raise ValueError("the region must have one integer at most")
        spans = [
            slice(*entry.indices(n)[:2]) if isinstance(entry, slice) else slice(0)
            for entry, n in zip(self._region, shape, strict=True)
        ]
        for axis, span in enumerate(spans):
            if axis not in fixed and span.stop - span.start < 2:
                raise ValueError("a slice of the region must have two points or more")
        if fixed:
            (axis,) = fixed
            index = range(shape[axis])[operator.index(cast(int, self._region[axis]))]
            self._add_face(simulation, spans, axis, index, 1.0)
            return
        for axis, span in enumerate(spans):
            if not _whole_period(simulation, axis, span):
                self._add_face(simulation, spans, axis, span.start, -1.0)
                self._add_face(simulation, spans, axis, span.stop - 1, 1.0)

    def _add_face(
        self, simulation: Simulation, spans: list[slice], axis: int, index: int, sign: float
    ) -> None:
        """Add the two products of E x H that cross a plane."""
        first, second = (axis + 1) % 3, (axis + 2) % 3
        for along, across, s in ((first, second, sign), (second, first, -sign)):
            names = "e" + "xyz"[along], "h" + "xyz"[across]
            if not set(names) <= set(simulation.components):
                continue
            region: list[slice] = []
            weights = np.array(s)
            for k, span in enumerate(spans):
                if k == axis:
                    region.append(slice(index, index + 1))
                    weights = weights[..., None]
                    continue
                spacing = simulation.spacing[k]
                count = span.stop - span.start
                if _whole_period(simulation, k, span):
                    line = np.full(count, spacing)
                elif k == along:
                    span, line = slice(span.start, span.stop - 1), np.full(count - 1, spacing)
                else:
                    line = np.full(count, spacing)
                    line[[0, -1]] /= 2
                region.append(span)
                weights = np.multiply.outer(weights, line)
            planes = simulation._planes(names[0], names[1], axis, region)
            if planes is not None:
                size = (len(self.frequencies), *weights.shape)
                sums = (np.zeros(size, dtype=np.complex128) for _ in range(2))
                self._products.append(_Product(planes[0], planes[1:], weights, *sums))

    def record(self) -> None:
        """Add the field after a step."""
        electric, magnetic = self._phases(False), self._phases(True) / 2
        for product in self._products:
            product.electric_sum[...] += np.multiply.outer(electric, product.electric)
            before, after = product.magnetic
            product.magnetic_sum[...] += np.multiply.outer(magnetic, before + after)


def _whole_period(simulation: Simulation, axis: int, span: slice) -> bool:
    return simulation._periodic(axis) and span.stop - span.start == simulation.shape[axis]
