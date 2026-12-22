"""Reflection of glass against the angle, for the two polarisations.

At the angle of Brewster, glass does not reflect the light with the electric
field in the plane of incidence. Writes ``brewster.png``.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from fdtdpml import Power, Simulation, Spectrum, design

IMAGES = Path(__file__).parents[1] / "docs" / "images"
INDEX = 1.5
SURFACE = 75.5  # distance from the source of the beam to the glass
DT = 0.67
NAMES = {"ez": "electric field out of the plane", "hz": "electric field in the plane"}
COLORS = {"ez": "#0072B2", "hz": "#D55E00"}
LAYER = design(
    14, spacing=1.0, dt=DT, frequencies=[0.03, 0.05, 0.07], angles=np.radians([0, 25, 50, 75])
)


def exact(angle, polarization):
    """Fresnel reflection, as a fraction of the power."""
    cos = np.cos(angle)
    inside = np.sqrt(INDEX**2 - np.sin(angle) ** 2)
    ratio = inside if polarization == "ez" else inside / INDEX**2
    return ((cos - ratio) / (cos + ratio)) ** 2


def measure(polarization, angle):
    """Reflection at an angle."""
    # One wavelength along the glass fits in the period.
    period = round(20 / np.sin(angle))
    frequency = 1 / (period * np.sin(angle))
    # The pulse has nothing at the frequency of the waves that travel along the glass.
    width = max(60, 3.2 / (np.pi * (frequency - 1 / period)))
    profile = np.cos(2 * np.pi * np.arange(period) / period)

    def current(t):
        s = t - 3.5 * width
        return np.exp(-((s / width) ** 2)) * np.sin(2 * np.pi * frequency * s) * profile

    powers = []
    for permittivity in (lambda x, y: np.where(x > 30.5, INDEX**2, 1.0), 1.0):
        simulation = Simulation(
            (50, period),
            1.0,
            boundaries=[LAYER, "periodic"],
            permittivity=permittivity,
            polarization=polarization,
            dt=DT,
        )
        monitor = Power(frequency, (20, slice(None)))
        steps = round((7 * width + 600) / DT)
        simulation.run(steps, sources=[((5, slice(None)), current)], monitors=[monitor])
        powers.append(monitor.values[0])
    return 1 - powers[0] / powers[1]


def beam(polarization, angle):
    """Field of a beam that hits the glass at an angle, from its source on."""
    shape, wavelength, source = (190, 290), 12, 10
    # A component along y is halfway between the points, and there is one less.
    y = np.arange(shape[1] - (polarization == "hz"))
    phase = 2 * np.pi * np.sin(angle) * y / wavelength
    profile = np.exp(-(((y - 60) / 28) ** 2))

    def current(t):
        return (1 - np.exp(-((t / 40) ** 2))) * np.sin(2 * np.pi * t / wavelength - phase) * profile

    simulation = Simulation(
        shape,
        1.0,
        boundaries=LAYER,
        permittivity=lambda x, y: np.where(x > SURFACE + source, INDEX**2, 1.0),
        polarization=polarization,
        dt=DT,
    )
    sources = [((source, slice(None)), current)]
    simulation.run(900, sources=sources)
    monitor = Spectrum(1 / wavelength)
    simulation.run(round(20 * wavelength / DT), sources=sources, monitors=[monitor])
    return monitor.values[0, source + 1 :].real


def main():
    figure, axes = plt.subplots(
        1, 3, figsize=(11, 4), layout="constrained", width_ratios=[1, 1, 1.9]
    )
    brewster = np.arctan(INDEX)
    for ax, polarization in zip(axes, NAMES, strict=False):
        field = beam(polarization, brewster)
        scale = 0.8 * np.abs(field).max()
        ax.imshow(field.T, cmap="RdBu_r", vmin=-scale, vmax=scale, origin="lower")
        ax.axvspan(SURFACE, field.shape[0] - 0.5, color="black", alpha=0.1, linewidth=0)
        ax.set(xticks=[], yticks=[])
        ax.set_title(NAMES[polarization], color=COLORS[polarization], fontsize=11)

    angles = np.radians(np.linspace(0, 90, 361))
    chosen = np.radians([15, 25, 35, 45, 52, np.degrees(brewster), 62, 68, 74])
    errors = []
    for polarization, color in COLORS.items():
        reflected = np.array([measure(polarization, angle) for angle in chosen])
        errors.extend(np.abs(reflected - exact(chosen, polarization)))
        axes[2].plot(np.degrees(angles), exact(angles, polarization), color=color, linewidth=1.2)
        axes[2].plot(np.degrees(chosen), reflected, "o", color=color, markersize=4)
    print(f"largest difference with the exact result: {max(errors):.1e}")
    axes[2].axvline(np.degrees(brewster), color="black", linewidth=0.8, linestyle=":")
    axes[2].set(xlabel="angle (degrees)", ylabel="reflected power", xlim=(0, 90), ylim=(-0.02, 1))
    axes[2].set_title("Lines: exact. Dots: fdtdpml", fontsize=11)
    figure.savefig(IMAGES / "brewster.png", dpi=130)


if __name__ == "__main__":
    main()
