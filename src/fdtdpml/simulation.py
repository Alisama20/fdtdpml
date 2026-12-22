"""Finite differences in the time domain on the Yee grid, in one, two and three dimensions."""

from __future__ import annotations

import operator
from collections.abc import Callable, Sequence
from typing import Any, Literal, NamedTuple, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from fdtdpml.layer import Layer
from fdtdpml.materials import Cells, Material
from fdtdpml.monitors import Monitor

__all__ = ["Simulation"]

Array = NDArray[np.float64]
Component = Literal["ex", "ey", "ez", "hx", "hy", "hz"]
Boundary = Layer | Literal["conductor", "periodic"]
Boundaries = Boundary | Sequence[Boundary | tuple[Boundary, Boundary]]
Waveform = Callable[[float], ArrayLike]

_ELECTRIC: tuple[Component, ...] = ("ex", "ey", "ez")
_MAGNETIC: tuple[Component, ...] = ("hx", "hy", "hz")
_POLARIZATIONS: dict[str, tuple[Component, ...]] = {
    "ez": ("ez", "hx", "hy"),
    "hz": ("hz", "ex", "ey"),
}


class _Slab(NamedTuple):
    """Part of a derivative inside a layer, with its memory."""

    part: Array
    a: Array
    b: Array
    kappa: Array
    memory: Array


class _Term(NamedTuple):
    """One derivative in the update of a component."""

    differences: list[tuple[Array, Array, Array]]
    result: Array
    factor: float
    slabs: list[_Slab]


class _Field(NamedTuple):
    """The part of a component that changes, and the derivatives that change it."""

    values: Array
    keep: Array | None
    gain: Array | None
    terms: list[_Term]


class Simulation:
    r"""Electromagnetic waves on a grid.

    The equations are, with :math:`c = \varepsilon_0 = \mu_0 = 1`,

    .. math::
        \varepsilon \frac{\partial E}{\partial t} + \sigma E = \nabla\times H - J, \qquad
        \frac{\partial H}{\partial t} = -\nabla\times E - M.

    Lengths can be in any unit, and the time is then in that unit over the speed
    of light.

    Parameters
    ----------
    shape
        Number of points along each axis: one, two or three. The layers go outside.
    spacing
        Distance between points: one number, or one per axis.
    boundaries
        What there is at the ends of the grid: a :class:`Layer`,
        ``"conductor"`` or ``"periodic"``. One value for all of them, or one per
        axis. The value of an axis can be a pair, for its two ends. By default,
        ``Layer()``, with ``alpha`` equal to 0.05 over the spacing in three
        dimensions.
    permittivity
        Relative permittivity: a number, an array of shape ``shape``, or a
        function of the coordinates. A function gets one array per axis, which
        broadcast together, and is averaged in each cell. The layers continue the
        values at the ends.
    conductivity
        Conductivity :math:`\sigma`, in the same way.
    polarization
        In one and two dimensions, the component along z: ``"ez"``, with ``hx``
        and ``hy``, or ``"hz"``, with ``ex`` and ``ey``. Three dimensions have
        all the components.
    dt
        Time step. By default, 0.95 times the largest stable one.

    Attributes
    ----------
    time
        Time of the electric field. The magnetic field is half a step behind.
    dt
        Time step.
    components
        Names of the components of the field that are not always zero.
    main
        Name of the component of :meth:`field` by default.
    """

    def __init__(
        self,
        shape: int | Sequence[int],
        spacing: float | Sequence[float],
        *,
        boundaries: Boundaries | None = None,
        permittivity: Material = 1.0,
        conductivity: Material = 0.0,
        polarization: Literal["ez", "hz"] | None = None,
        dt: float | None = None,
    ) -> None:
        self.shape = tuple(operator.index(n) for n in np.atleast_1d(shape))
        self._ndim = len(self.shape)
        if self._ndim not in (1, 2, 3) or min(self.shape) < 3:
            raise ValueError(f"shape must have one to three numbers, 3 or more each, got {shape}")
        self.spacing = tuple(float(d) for d in np.broadcast_to(spacing, self._ndim))
        if not all(np.isfinite(d) and d > 0 for d in self.spacing):
            raise ValueError(f"spacing must be finite and positive, got {spacing}")
        if polarization is not None and (self._ndim == 3 or polarization not in _POLARIZATIONS):
            raise ValueError(
                'polarization must be "ez" or "hz", and only in one or two dimensions, '
                f"got {polarization!r}"
            )
        self.main: Component = polarization or "ez"
        candidates = _ELECTRIC + _MAGNETIC if self._ndim == 3 else _POLARIZATIONS[self.main]
        # A component without derivatives along the axes of the grid is always zero.
        self.components = tuple(c for c in candidates if self._ndim > 1 or c[1] != "x")

        if boundaries is None:
            alpha = 0.05 / min(self.spacing) if self._ndim == 3 else 0.0
            boundaries = Layer(alpha=alpha)
        self._ends = _ends(boundaries, self._ndim)
        before = [low.cells if isinstance(low, Layer) else 0 for low, _ in self._ends]
        after = [high.cells if isinstance(high, Layer) else 0 for _, high in self._ends]
        self._offset = tuple(before)
        self._padding = list(zip(before, after, strict=True))
        self._full = tuple(b + n + a for b, n, a in zip(before, self.shape, after, strict=True))

        epsilon = self._material(permittivity, "permittivity")
        sigma = self._material(conductivity, "conductivity")
        if not all(np.all(values > 0) for values in epsilon.values()):
            raise ValueError("the permittivity must be positive")
        if not all(np.all(values >= 0) for values in sigma.values()):
            raise ValueError("the conductivity must not be negative")

        smallest = min(float(values.min()) for values in epsilon.values())
        limit = float(np.sqrt(smallest / sum(d**-2 for d in self.spacing)))
        self.dt = 0.95 * limit if dt is None else float(dt)
        if not 0 < self.dt <= limit * (1 + 1e-12):
            raise ValueError(f"dt must be positive and at most {limit:g}, got {dt}")

        self.time = 0.0
        self._fields = {c: np.zeros(self._staggered(c)) for c in self.components}
        self._gain: dict[Component, Array] = {}
        self._updates_h = [self._magnetic(c) for c in self.components if c in _MAGNETIC]
        self._updates_e = [
            self._electric(c, epsilon[c], sigma[c]) for c in self.components if c in _ELECTRIC
        ]
        # The electric field along a conductor is zero.
        self._grounds = [
            self._fields[c][_along(axis, end)]
            for c in self.components
            if c in _ELECTRIC
            for axis in self._walls(c)
            for end in (slice(1), slice(-1, None))
        ]

    @property
    def coordinates(self) -> tuple[Array, ...]:
        """Positions of the points along each axis, from zero."""
        ends = ((n - 1) * d for n, d in zip(self.shape, self.spacing, strict=True))
        return tuple(np.linspace(0, end, n) for end, n in zip(ends, self.shape, strict=True))

    @property
    def ex(self) -> Array:
        """Electric field along x, halfway between the points along x."""
        return self.field("ex")

    @property
    def ey(self) -> Array:
        """Electric field along y, halfway between the points along y."""
        return self.field("ey")

    @property
    def ez(self) -> Array:
        """Electric field along z, halfway between the points along z, if there is a z."""
        return self.field("ez")

    @property
    def hx(self) -> Array:
        """Magnetic field along x, halfway between the points along the other axes."""
        return self.field("hx")

    @property
    def hy(self) -> Array:
        """Magnetic field along y, halfway between the points along the other axes."""
        return self.field("hy")

    @property
    def hz(self) -> Array:
        """Magnetic field along z, halfway between the points along the other axes."""
        return self.field("hz")

    def field(self, component: Component | None = None) -> Array:
        """Return a component of the field, without the layers.

        Parameters
        ----------
        component
            Name of the component. By default, the one along z of the
            polarization, and ``"ez"`` in three dimensions.

        Returns
        -------
        ndarray
            View of the field, which can be modified. Along an axis where the
            component is halfway between the points there is one value less than
            points, unless the axis is periodic.
        """
        name = component or self.main
        if name not in self._fields:
            raise AttributeError(f"there is no {name} here, only {', '.join(self.components)}")
        return self._fields[name][self._inside(name)]

    def run(
        self,
        steps: int,
        *,
        sources: Sequence[tuple[Any, Waveform] | tuple[Any, Waveform, Component]] = (),
        probes: Sequence[Any] = (),
        monitors: Sequence[Monitor] = (),
    ) -> Array:
        """Advance a number of time steps.

        Parameters
        ----------
        steps
            Number of steps.
        sources
            Tuples of a position, a current and a component. The position is an
            index of the component, and the current a function of the time. The
            component is the one of :meth:`field` if it is not given. In three
            dimensions, the current is that of a short dipole times its length.
            In two, the current of a wire along z, or that of a dipole in the
            plane per unit of length along z. In one, the current of a sheet per
            unit of length. For a magnetic component it is a magnetic current. If
            the index selects several points, each one has that current.
        probes
            Points where the field is recorded: an index of the component along
            z, or a pair of an index and a component.
        monitors
            :class:`Spectrum` and :class:`Power` that follow the simulation.

        Returns
        -------
        ndarray
            Field at each probe after each step, of shape ``(steps, len(probes))``.
        """
        volume = float(np.prod(self.spacing))
        electric, magnetic = [], []
        for position, current, *rest in sources:
            name = rest[0] if rest else self.main
            field = self.field(name)
            if name in _ELECTRIC:
                gain = self._gain[name]
                gain = gain[self._inside(name)] if gain.ndim else np.broadcast_to(gain, field.shape)
                electric.append((field, position, gain[position] / volume, current))
            else:
                magnetic.append((field, position, self.dt / volume, current))
        records = [
            (self.field(probe[1]), probe[0])
            if isinstance(probe, tuple) and isinstance(probe[-1], str)
            else (self.field(), probe)
            for probe in probes
        ]
        result = np.empty((steps, len(probes)))
        for monitor in monitors:
            monitor.attach(self)
        self._ground()
        for step in range(steps):
            _update(self._updates_h)
            for field, position, factor, current in magnetic:
                field[position] -= np.multiply(factor, current(self.time))
            _update(self._updates_e)
            for field, position, factor, current in electric:
                field[position] -= np.multiply(factor, current(self.time + self.dt / 2))
            self._ground()
            self.time += self.dt
            for column, (field, position) in enumerate(records):
                result[step, column] = field[position]
            for monitor in monitors:
                monitor.record()
        return result

    def current_spectrum(
        self,
        current: Waveform,
        frequencies: ArrayLike,
        steps: int,
        component: Component | None = None,
    ) -> NDArray[np.complex128]:
        """Fourier transform of the current of a source, as a simulation from zero takes it.

        Dividing the result of a monitor by it gives the response to a current of
        amplitude one.

        Parameters
        ----------
        current
            Current of the source.
        frequencies
            Frequencies, one or several.
        steps
            Number of steps of the simulation.
        component
            Component of the source.
        """
        half = 0.5 if (component or self.main) in _ELECTRIC else 0.0
        times = (np.arange(steps) + half) * self.dt
        values = np.array([current(time) for time in times], dtype=np.float64)
        phases = np.exp(-2j * np.pi * np.multiply.outer(np.atleast_1d(frequencies), times))
        return np.asarray(phases @ values * self.dt, dtype=np.complex128)

    def _planes(
        self, electric: str, magnetic: str, axis: int, region: Sequence[slice]
    ) -> tuple[Array, Array, Array] | None:
        """Return an electric component on a plane, and a magnetic one at both sides.

        The region is that of the points, with a slice of one of them along the
        axis. On a conductor there is no power, and the result is None.
        """
        shifted = [
            slice(span.start + b, span.stop + b)
            for span, b in zip(region, self._offset, strict=True)
        ]
        index = shifted[axis].start
        if not self._periodic(axis) and index in (0, self._full[axis] - 1):
            return None
        after = shifted.copy()
        before = shifted.copy()
        previous = (index - 1) % self._full[axis]
        before[axis] = slice(previous, previous + 1)
        fields = self._fields
        return (
            fields[cast(Component, electric)][tuple(shifted)],
            fields[cast(Component, magnetic)][tuple(before)],
            fields[cast(Component, magnetic)][tuple(after)],
        )

    def _ground(self) -> None:
        for plane in self._grounds:
            plane[...] = 0

    def _periodic(self, axis: int) -> bool:
        """Whether an axis is periodic."""
        return self._ends[axis][0] == "periodic"

    def _halfway(self, component: Component, axis: int) -> bool:
        """Whether a component is halfway between the points along an axis."""
        return (component[1] == "xyz"[axis]) == (component in _ELECTRIC)

    def _staggered(self, component: Component) -> tuple[int, ...]:
        """Shape of a component with the layers."""
        return tuple(
            n - (self._halfway(component, axis) and not self._periodic(axis))
            for axis, n in enumerate(self._full)
        )

    def _inside(self, component: Component) -> tuple[slice, ...]:
        """Region of a component without the layers."""
        return tuple(
            slice(b, b + n - (self._halfway(component, axis) and not self._periodic(axis)))
            for axis, (b, n) in enumerate(zip(self._offset, self.shape, strict=True))
        )

    def _walls(self, component: Component) -> list[int]:
        """Axes at whose ends an electric component is along a conductor."""
        return [
            axis
            for axis in range(self._ndim)
            if not self._halfway(component, axis) and not self._periodic(axis)
        ]

    def _material(self, material: Material, name: str) -> dict[Component, Array]:
        """Value of a material for each electric component."""
        cells = Cells(material, self.shape, self.spacing, name)
        values = {}
        for component in self.components:
            if component in _ELECTRIC:
                axis = _ELECTRIC.index(component)
                values[component] = (
                    cells.between(axis, self._padding, self._periodic(axis))
                    if axis < self._ndim
                    else cells.at_points(self._padding)
                )
        return values

    def _magnetic(self, component: Component) -> _Field:
        values = self._fields[component]
        terms = self._terms(component, values, _MAGNETIC, _ELECTRIC, -self.dt)
        return _Field(values, None, None, terms)

    def _electric(self, component: Component, epsilon: Array, sigma: Array) -> _Field:
        loss = sigma * self.dt / (2 * epsilon)
        gain = np.asarray(self.dt / epsilon / (1 + loss), dtype=np.float64)
        self._gain[component] = gain
        # The points on a conductor do not change.
        walls = self._walls(component)
        inner = tuple(slice(1, -1) if k in walls else slice(None) for k in range(self._ndim))
        values = self._fields[component][inner]
        keep = np.asarray((1 - loss) / (1 + loss), dtype=np.float64) if np.any(sigma) else None
        if keep is not None and keep.ndim:
            keep = keep[inner]
        scale = 1.0 if gain.ndim else float(gain)
        terms = self._terms(component, values, _ELECTRIC, _MAGNETIC, scale)
        return _Field(values, keep, gain[inner] if gain.ndim else None, terms)

    def _terms(
        self,
        component: Component,
        values: Array,
        own: tuple[Component, ...],
        other: tuple[Component, ...],
        scale: float,
    ) -> list[_Term]:
        """List the derivatives in a component of the curl of the other field."""
        k = own.index(component)
        first, second = (k + 1) % 3, (k + 2) % 3
        work = np.empty_like(values)
        return [
            self._term(component, work, other[of], axis, sign * scale / self.spacing[axis])
            for axis, of, sign in ((first, second, 1), (second, first, -1))
            if axis < self._ndim
        ]

    def _term(
        self, component: Component, work: Array, source: Component, axis: int, factor: float
    ) -> _Term:
        electric = component in _ELECTRIC
        field = self._fields[source]
        if electric:
            # Only the points that change, across the other axes.
            walls = self._walls(component)
            field = field[
                tuple(
                    slice(1, -1) if k in walls and k != axis else slice(None)
                    for k in range(self._ndim)
                )
            ]
        after, before = field[_along(axis, slice(1, None))], field[_along(axis, slice(-1))]
        if self._periodic(axis):
            first, last = field[_along(axis, slice(1))], field[_along(axis, slice(-1, None))]
            rest = slice(1, None) if electric else slice(-1)
            edge = slice(1) if electric else slice(-1, None)
            differences = [
                (after, before, work[_along(axis, rest)]),
                (first, last, work[_along(axis, edge)]),
            ]
        else:
            differences = [(after, before, work)]
        slabs = []
        for layer, high in zip(self._ends[axis], (False, True), strict=True):
            if isinstance(layer, Layer):
                # Depths 1, 2... in cells for the electric field, without the
                # conductor, and 0.5, 1.5... for the magnetic field.
                depth = np.arange(1, layer.cells) if electric else np.arange(layer.cells) + 0.5
                slabs.append(self._slab(layer, depth, work, axis, high))
        return _Term(differences, work, factor, slabs)

    def _slab(self, layer: Layer, depth: ArrayLike, work: Array, axis: int, high: bool) -> _Slab:
        depth = np.asarray(depth, dtype=np.float64)
        count, size = len(depth), work.shape[axis]
        part = work[_along(axis, slice(size - count, size) if high else slice(count))]
        shape = [1] * self._ndim
        shape[axis] = -1
        a, b, kappa = (
            values.reshape(shape)
            for values in layer.coefficients(
                depth if high else depth[::-1], self.spacing[axis], self.dt
            )
        )
        return _Slab(part, a, b, kappa, np.zeros_like(part))


def _update(fields: list[_Field]) -> None:
    """Advance the electric or the magnetic field one step."""
    for values, keep, gain, terms in fields:
        if keep is not None:
            values *= keep
        for differences, result, factor, slabs in terms:
            for after, before, out in differences:
                np.subtract(after, before, out=out)
            result *= factor
            for part, a, b, kappa, memory in slabs:
                memory *= b
                memory += a * part
                part /= kappa
                part += memory
            if gain is not None:
                result *= gain
            values += result


def _along(axis: int, index: slice) -> tuple[slice, ...]:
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
