"""A Luneburg lens turns the wave of a wire into a beam.

Writes ``lens.png`` and ``lens.gif``.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from fdtdpml import Simulation, design

IMAGES = Path(__file__).parents[1] / "docs" / "images"
SHAPE, CENTER, RADIUS = (241, 141), (80, 70), 50
WAVELENGTH = 14
WIRE = (CENTER[0] - RADIUS, CENTER[1])
COLORS = plt.get_cmap("RdBu_r", 31)  # few colors, for a small animation


def lens(center):
    """Permittivity 2 - (r / R)^2 inside the lens."""

    def permittivity(x, y):
        r2 = ((x - center[0]) ** 2 + (y - center[1]) ** 2) / RADIUS**2
        return np.where(r2 < 1, 2 - r2, 1.0)

    return permittivity


def current(t):
    """Return a sine wave that starts smoothly."""
    ramp = 1 - np.exp(-((t / (2 * WAVELENGTH)) ** 2))
    return ramp * np.sin(2 * np.pi * t / WAVELENGTH)


def frames(boundaries, count, every, pad=0):
    """Field every few steps. A pad moves the ends of the grid away."""
    shape = tuple(n + 2 * pad for n in SHAPE)
    permittivity = lens([c + pad for c in CENTER])
    simulation = Simulation(shape, 1.0, boundaries=boundaries, permittivity=permittivity)
    source = (WIRE[0] + pad, WIRE[1] + pad)
    window = tuple(slice(pad, pad + n) for n in SHAPE)
    result = np.empty((count, *SHAPE))
    for frame in result:
        simulation.run(every, sources=[(source, current)])
        frame[:] = simulation.ez[window]
    return result


def draw(axes, field, scale):
    image = axes.imshow(field.T, cmap=COLORS, vmin=-scale, vmax=scale, origin="lower")
    axes.add_patch(plt.Circle(CENTER, RADIUS, fill=False, color="black", linewidth=0.8))
    axes.plot(*WIRE, "o", color="black", markersize=3)
    axes.set(xticks=[], yticks=[])
    return image


def main():
    dt = 0.95 / np.sqrt(2)
    band = np.array([0.8, 1, 1.2]) / WAVELENGTH
    layer = design(10, spacing=1.0, dt=dt, frequencies=band, angles=np.radians([0, 40, 80]))
    absorbed = frames(layer, 60, 9)
    reflected = frames("conductor", 60, 9)
    # With this pad, nothing comes back from the ends in time.
    reference = frames("conductor", 60, 9, pad=175)
    error = np.abs(absorbed - reference).max() / np.abs(reference[:, 200:]).max()
    print(f"largest error of the layer, against the field of the beam: {error:.1e}")

    scale = 1.3 * np.abs(reference[-1][150:]).max()
    figure, axes = plt.subplots(1, 2, figsize=(11, 3.6), layout="constrained")
    for ax, field, title in zip(
        axes, (absorbed, reflected), ("Layers of 10 cells", "Perfect conductor"), strict=True
    ):
        draw(ax, field[-1], scale)
        ax.set_title(title)
    figure.savefig(IMAGES / "lens.png", dpi=130)

    figure, ax = plt.subplots(figsize=(4.82, 2.82))
    figure.subplots_adjust(0, 0, 1, 1)
    image = draw(ax, absorbed[0], scale)

    def update(frame):
        image.set_data(absorbed[frame].T)
        return (image,)

    animation = FuncAnimation(figure, update, frames=len(absorbed))
    animation.save(IMAGES / "lens.gif", writer=PillowWriter(fps=12), dpi=75)


if __name__ == "__main__":
    main()
