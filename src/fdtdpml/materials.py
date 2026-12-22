"""Permittivity and conductivity where each component of the electric field is."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

Material = ArrayLike | Callable[..., ArrayLike]

# Samples per cell and axis of a function, for one, two and three dimensions.
_SAMPLES = {1: 64, 2: 16, 3: 6}
_BLOCK = 2**22


class Cells:
    """Averages of a material in the cell around each point.

    Parameters
    ----------
    material
        Number, array with one value per point, or function of the coordinates.
    shape, spacing
        Those of the grid.
    name
        Name of the material in the errors.
    """

    def __init__(
        self, material: Material, shape: tuple[int, ...], spacing: Sequence[float], name: str
    ) -> None:
        self.mean: NDArray[np.float64]
        self._halves: list[NDArray[np.float64]] | None = None
        if callable(material):
            self.mean, self._halves = _sample(material, shape, spacing)
        else:
            self.mean = np.asarray(material, dtype=np.float64)
            if self.mean.shape not in ((), shape):
                raise ValueError(f"the {name} has shape {self.mean.shape}, the grid has {shape}")
        if not np.all(np.isfinite(self.mean)):
            raise ValueError(f"the {name} must be finite")

    def between(
        self, axis: int, padding: Sequence[tuple[int, int]], periodic: bool
    ) -> NDArray[np.float64]:
        """Harmonic mean along an axis, from each point to the next one."""
        if self.mean.ndim == 0:
            return self.mean
        with np.errstate(divide="ignore"):
            if self._halves is None:
                before = after = np.pad(1 / self.mean, padding, mode="edge")
            else:
                before, after = (np.pad(half, padding, mode="edge") for half in self._halves[axis])
            if periodic:
                return np.asarray(2 / (after + np.roll(before, -1, axis)), dtype=np.float64)
            region = (slice(None),) * axis
            total = after[(*region, slice(-1))] + before[(*region, slice(1, None))]
            return np.asarray(2 / total, dtype=np.float64)

    def at_points(self, padding: Sequence[tuple[int, int]]) -> NDArray[np.float64]:
        """Arithmetic mean around each point."""
        return self.mean if self.mean.ndim == 0 else np.pad(self.mean, padding, mode="edge")


def _sample(
    function: Callable[..., ArrayLike], shape: tuple[int, ...], spacing: Sequence[float]
) -> tuple[NDArray[np.float64], list[NDArray[np.float64]]]:
    """Mean of a function in each cell, and means of its inverse in each half of the cell.

    For the second ones, the function is first averaged across the axis.
    """
    ndim = len(shape)
    samples = _SAMPLES[ndim]
    offsets = (np.arange(samples) + 0.5) / samples - 0.5
    axes = [
        ((np.arange(n)[:, None] + offsets) * d).ravel() for n, d in zip(shape, spacing, strict=True)
    ]
    mean = np.empty(shape)
    halves = [np.empty((2, *shape)) for _ in shape]
    inner = tuple(range(1, 2 * ndim, 2))
    rows = max(1, _BLOCK // (samples**ndim * int(np.prod(shape[1:]))))
    for start in range(0, shape[0], rows):
        block = slice(start, start + rows)
        grid = np.meshgrid(
            axes[0][start * samples : (start + rows) * samples],
            *axes[1:],
            indexing="ij",
            sparse=True,
        )
        values = np.asarray(function(*grid), dtype=np.float64)
        points = (grid[0].size // samples, *shape[1:])
        fine = np.broadcast_to(values, [n * samples for n in points])
        fine = fine.reshape([size for n in points for size in (n, samples)])
        mean[block] = fine.mean(axis=inner)
        for axis, half in enumerate(halves):
            across = tuple(k for k in inner if k != 2 * axis + 1)
            line = np.moveaxis(fine.mean(axis=across), axis + 1, -1)
            with np.errstate(divide="ignore"):
                half[0, block] = (1 / line[..., : samples // 2]).mean(axis=-1)
                half[1, block] = (1 / line[..., samples // 2 :]).mean(axis=-1)
    return mean, halves
