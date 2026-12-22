"""Spectrum of a Bragg mirror from a single pulse, against the exact result.

Writes ``bragg_mirror.png``.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from fdtdpml import Layer, Simulation

IMAGES = Path(__file__).parents[1] / "docs" / "images"
SPACING = 1 / 200
LOW, HIGH, PAIRS = 1.45, 2.3, 8
# Layers of a quarter of a wavelength for a wavelength of 1.
INDICES = np.tile([HIGH, LOW], PAIRS)
WIDTHS = 1 / (4 * INDICES)
START, LENGTH = 0.5, 4.0
SOURCE, BEFORE, AFTER = 0.1, 0.3, 3.7


def exact(frequencies):
    """Reflection and transmission from the product of the matrices of the layers."""
    total = np.tile(np.eye(2, dtype=complex), (len(frequencies), 1, 1))
    for index, width in zip(INDICES, WIDTHS, strict=True):
        phase = 2 * np.pi * frequencies * index * width
        cos, sin = np.cos(phase), 1j * np.sin(phase)
        total = total @ np.moveaxis(np.array([[cos, sin / index], [sin * index, cos]]), 2, 0)
    (a, b), (c, d) = np.moveaxis(total, 0, 2)
    return np.abs((a + b - c - d) / (a + b + c + d)) ** 2, np.abs(2 / (a + b + c + d)) ** 2


def cell_average(x):
    """Average permittivity of the cell around each point."""
    edges = START + np.concatenate([[0], np.cumsum(WIDTHS)])
    integral = np.concatenate([[0], np.cumsum(WIDTHS * (INDICES**2 - 1))])
    ends = np.interp(np.append(x - SPACING / 2, x[-1] + SPACING / 2), edges, integral)
    return 1 + np.diff(ends) / SPACING


def pulse(t):
    s = (t - 1.5) / 0.3
    return np.exp(-(s**2)) * np.sin(2 * np.pi * (t - 1.5))


def main():
    x = np.arange(round(LENGTH / SPACING) + 1) * SPACING
    source, before, after = (round(place / SPACING) for place in (SOURCE, BEFORE, AFTER))
    signals = []
    for permittivity in (cell_average(x), 1.0):
        simulation = Simulation(
            len(x),
            SPACING,
            boundaries=Layer(20, r0=1e-8),
            permittivity=permittivity,
            dt=0.95 * SPACING,
        )
        steps = round(80 / simulation.dt)
        signals.append(simulation.run(steps, sources=[(source, pulse)], probes=[before, after]))
    mirror, vacuum = signals

    frequencies = np.linspace(0.5, 1.5, 81)
    times = simulation.dt * np.arange(1, steps + 1)
    kernel = np.exp(-2j * np.pi * np.outer(frequencies, times))
    incident = np.abs(kernel @ vacuum) ** 2
    reflected = np.abs(kernel @ (mirror - vacuum)[:, 0]) ** 2 / incident[:, 0]
    transmitted = np.abs(kernel @ mirror[:, 1]) ** 2 / incident[:, 1]
    difference = np.abs([reflected, transmitted] - np.array(exact(frequencies))).max()
    print(f"largest difference with the exact result: {difference:.1e}")
    print(f"largest value of |R + T - 1|: {np.abs(reflected + transmitted - 1).max():.1e}")

    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained")
    left.step(x, np.sqrt(cell_average(x)), where="mid", color="black", linewidth=1)
    left.set(xlabel="position / design wavelength", ylabel="refractive index", ylim=(0.9, 2.5))
    left.set_title(f"{PAIRS} pairs of layers")

    fine = np.linspace(0.5, 1.5, 1001)
    for curve, points, color, name in zip(
        exact(fine), (reflected, transmitted), ("#D55E00", "#0072B2"), ("R", "T"), strict=True
    ):
        right.plot(fine, curve, color=color, linewidth=1, label=f"{name}, exact")
        right.plot(frequencies, points, "o", color=color, markersize=3.5, label=f"{name}, fdtdpml")
    right.set(xlabel="frequency / design frequency", ylabel="fraction of the power")
    right.set_title("One pulse gives the whole spectrum")
    right.legend(frameon=False, loc="center")
    figure.savefig(IMAGES / "bragg_mirror.png", dpi=130)


if __name__ == "__main__":
    main()
