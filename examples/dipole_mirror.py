"""Power of a dipole in front of a mirror, in three dimensions.

The wave that comes back from the mirror changes the power that the dipole
radiates. Writes ``dipole_mirror.png``.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from fdtdpml import Layer, Power, Simulation, Spectrum

IMAGES = Path(__file__).parents[1] / "docs" / "images"
HEIGHT = 12
LAYER = Layer(10, r0=1e-7, alpha=0.05)


def current(t):
    s = (t - 26) / 4.5
    return -s * np.exp(-(s**2))


def exact(height, component):
    """Power over that without the mirror, for a height in wavelengths."""
    x = 4 * np.pi * height
    if component == "ez":
        return 1 + 3 * (np.sin(x) / x**3 - np.cos(x) / x**2)
    return 1 - 1.5 * (np.sin(x) / x + np.cos(x) / x**2 - np.sin(x) / x**3)


def power(component, frequencies, mirror):
    """Power that leaves a box around the dipole."""
    simulation = Simulation((17, 17, HEIGHT + 9), 1.0, boundaries=[LAYER, LAYER, (mirror, LAYER)])
    box = Power(frequencies, (slice(5, 12), slice(5, 12), slice(HEIGHT - 3, HEIGHT + 5)))
    simulation.run(700, sources=[((8, 8, HEIGHT), current, component)], monitors=[box])
    return box.values


def field(component):
    """Field in the plane of the dipole, for one frequency."""
    simulation = Simulation((91, 25, 56), 1.0, boundaries=[LAYER, LAYER, ("conductor", LAYER)])
    plane = Spectrum(0.07, (slice(None), 12), component)
    simulation.run(260, sources=[((45, 12, HEIGHT), current, component)], monitors=[plane])
    return plane.values[0].imag


def main():
    frequencies = np.linspace(0.01, 0.1, 37)
    # A component along z is halfway between the points.
    heights = {"ez": HEIGHT + 0.5, "ex": HEIGHT}
    names = {"ez": "normal to the mirror", "ex": "along the mirror"}
    colors = {"ez": "#0072B2", "ex": "#D55E00"}

    figure, axes = plt.subplots(1, 3, figsize=(12, 3.5), layout="constrained")
    errors = []
    for ax, component in zip(axes, names, strict=False):
        image = field(component)
        # The field next to the dipole is much larger than the wave.
        scale = np.quantile(np.abs(image), 0.97)
        ax.imshow(
            image.T, cmap="RdBu_r", vmin=-scale, vmax=scale, origin="lower", interpolation="bicubic"
        )
        ax.axhline(0, color="black", linewidth=4)
        ax.set(xticks=[], yticks=[])
        ax.set_title(f"dipole {names[component]}", color=colors[component], fontsize=11)

        ratio = power(component, frequencies, "conductor") / power(component, frequencies, LAYER)
        height = heights[component] * frequencies
        errors.extend(np.abs(ratio - exact(height, component)))
        fine = np.linspace(0.02, 1.25, 400)
        axes[2].plot(fine, exact(fine, component), color=colors[component], linewidth=1.2)
        axes[2].plot(height, ratio, "o", color=colors[component], markersize=4)
    print(f"largest difference with the exact result: {max(errors):.1e}")
    axes[2].axhline(1, color="black", linewidth=0.8, linestyle=":")
    axes[2].set(xlabel="height / wavelength", ylabel="power / power without mirror")
    axes[2].set_title("Lines: exact. Dots: fdtdpml", fontsize=11)
    figure.savefig(IMAGES / "dipole_mirror.png", dpi=130)


if __name__ == "__main__":
    main()
