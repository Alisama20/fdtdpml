"""Reflection of a layer: predicted, measured in a simulation, and optimised.

Writes ``reflection.png``.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from fdtdpml import Layer, Simulation, design, reflection

IMAGES = Path(__file__).parents[1] / "docs" / "images"
DT = 0.95 / np.sqrt(2)
FREQUENCY = 0.05  # 20 cells per wavelength


def measure(layers, points, steps=2600):
    """Reflection of a wave with one period along y by each layer, and its angle.

    It compares each grid with one where the right end is out of reach.
    """
    profile = np.cos(2 * np.pi * np.arange(points) / points)
    absorber = Layer(40, r0=1e-9)

    def current(t):
        s = (t - 500) / 140
        return np.exp(-(s**2)) * np.sin(2 * np.pi * FREQUENCY * t) * profile

    signals = []
    for size, end in ((1000, "conductor"), *((120, layer) for layer in layers)):
        simulation = Simulation(
            (size, points), 1.0, boundaries=[(absorber, end), "periodic"], dt=DT
        )
        arguments = {"sources": [((90, slice(None)), current)], "probes": [(119, 0)]}
        signals.append(simulation.run(steps, **arguments)[:, 0])
    wave = np.exp(-2j * np.pi * FREQUENCY * DT * np.arange(1, steps + 1))
    incident, *totals = (wave @ signal for signal in signals)
    angle = np.arcsin(2 * np.sin(np.pi / points) * DT / (2 * np.sin(np.pi * FREQUENCY * DT)))
    return angle, [abs(total / incident - 1) for total in totals]


def main():
    default = Layer(10)
    band = {"frequencies": np.linspace(0.02, 0.1, 9), "angles": np.radians([0, 20, 40, 60, 80])}
    best = design(10, spacing=1.0, dt=DT, **band)

    layers = {"Layer(10)": default, "design(10)": best}
    measured = [measure(layers.values(), points) for points in (24, 28, 40, 58)]

    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained")
    angles = np.radians(np.linspace(0, 85, 341))
    errors = []
    for k, ((name, layer), color) in enumerate(
        zip(layers.items(), ("#0072B2", "#D55E00"), strict=True)
    ):
        predicted = np.abs(reflection(layer, FREQUENCY, angles, spacing=1.0, dt=DT))
        left.semilogy(np.degrees(angles), predicted, color=color, linewidth=1.2, label=name)
        for angle, values in measured:
            expected = abs(reflection(layer, FREQUENCY, angle, spacing=1.0, dt=DT))
            errors.append(abs(values[k] / expected - 1))
            left.semilogy(np.degrees(angle), values[k], "o", color=color, markersize=5)
    print(f"largest relative difference with the simulation: {max(errors):.1e}")
    left.set(xlabel="angle of incidence (degrees)", ylabel="|R|", ylim=(1e-7, 1))
    left.set_title("Lines: predicted. Dots: simulation")
    left.legend(frameon=False, loc="upper left")

    cells = np.arange(4, 31, 2)
    frequency, angle = np.meshgrid(band["frequencies"], band["angles"])

    def worst(layer):
        return np.abs(reflection(layer, frequency, angle, spacing=1.0, dt=DT)).max()

    curves = {
        r"$R_0 = 10^{-6}$": [worst(Layer(n, r0=1e-6)) for n in cells],
        r"usual rule, $\sigma_{max} = 0.8\,(m+1)/\Delta x$": [
            worst(Layer(n, r0=np.exp(-1.6 * n))) for n in cells
        ],
        "design": [worst(design(int(n), spacing=1.0, dt=DT, **band)) for n in cells],
    }
    for (name, values), color in zip(
        curves.items(), ("#0072B2", "#999999", "#D55E00"), strict=True
    ):
        right.semilogy(cells, values, "o-", color=color, markersize=4, linewidth=1.2, label=name)
    for n in (10, 20, 30):
        print(n, *(f"{values[list(cells).index(n)]:.1e}" for values in curves.values()))
    right.set(xlabel="cells of the layer", ylabel="largest |R|")
    right.set_title("10 to 50 cells per wavelength, up to 80 degrees")
    right.legend(frameon=False)
    figure.savefig(IMAGES / "reflection.png", dpi=130)


if __name__ == "__main__":
    main()
