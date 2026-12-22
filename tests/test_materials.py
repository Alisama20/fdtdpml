import numpy as np
import pytest
from scipy.special import h2vp, hankel2, jv, jvp

from fdtdpml import Layer, Simulation, Spectrum
from fdtdpml.materials import Cells


def test_averages_at_a_flat_surface():
    # The surface is at x = 2.25, in the cell of the third point.
    cells = Cells(lambda x, y: np.where(x < 2.25, 1.0, 4.0), (5, 4), (1.0, 1.0), "permittivity")
    mean = cells.at_points([(0, 0), (0, 0)])
    np.testing.assert_allclose(mean[:, 1], [1, 1, 0.75 + 0.25 * 4, 4, 4])
    across = cells.between(0, [(0, 0), (0, 0)], periodic=False)
    np.testing.assert_allclose(across[:, 1], [1, 1, 1 / (0.25 + 0.75 / 4), 4])
    np.testing.assert_allclose(cells.between(1, [(0, 0), (0, 0)], periodic=True)[:, 3], mean[:, 1])


def test_an_array_and_a_function_agree_when_the_surfaces_are_between_points():
    index = np.indices((6, 7, 5))
    function = Cells(lambda x, y, z: 1.0 + (x > 2.5) + 2 * (y > 3.5), (6, 7, 5), (1, 1, 1), "")
    array = Cells(1.0 + (index[0] > 2) + 2 * (index[1] > 3), (6, 7, 5), (1, 1, 1), "")
    padding = [(2, 0), (0, 1), (0, 0)]
    np.testing.assert_allclose(function.at_points(padding), array.at_points(padding))
    for axis in range(3):
        for periodic in (False, True):
            np.testing.assert_allclose(
                function.between(axis, padding, periodic), array.between(axis, padding, periodic)
            )


def test_a_metal_is_a_conductor():
    # The walls of a box, made of points with a large conductivity.
    def run(conductivity, shape, offset):
        simulation = Simulation(
            shape, 1.0, boundaries="conductor", conductivity=conductivity, dt=0.5
        )
        source = (tuple(offset + k for k in (3, 4, 2)), lambda t: np.exp(-((t - 5) ** 2) / 4), "ex")
        simulation.run(150, sources=[source])
        return simulation

    metal = np.full((14, 13, 12), 1e10)
    metal[4:10, 4:9, 4:8] = 0
    inside, box = run(metal, metal.shape, 3), run(0.0, (8, 7, 6), 0)
    for name in ("ex", "ey", "ez", "hx", "hy", "hz"):
        expected = box.field(name)
        window = tuple(slice(3, 3 + n) for n in expected.shape)
        np.testing.assert_allclose(inside.field(name)[window], expected, atol=1e-8)


def cylinder(polarization, omega, distance, r, angle, permittivity=4.0):
    """Exact field of a wire next to a cylinder of radius 1, for a current of 1."""
    inner = omega * np.sqrt(permittivity)
    scale = inner / (permittivity if polarization == "hz" else 1)
    total = hankel2(0, omega * np.sqrt(r**2 + distance**2 - 2 * r * distance * np.cos(angle)))
    for n in range(-30, 31):
        j, dj = jv(n, inner), scale * jvp(n, inner)
        amplitude = (j * omega * jvp(n, omega) - dj * jv(n, omega)) / (
            dj * hankel2(n, omega) - j * omega * h2vp(n, omega)
        )
        wave = hankel2(n, omega * distance) * hankel2(n, omega * r) * np.exp(1j * n * angle)
        total = total + amplitude * wave
    return -omega / 4 * total


@pytest.mark.parametrize(("polarization", "order"), [("ez", 2.0), ("hz", 1.4)])
def test_field_of_a_wire_next_to_a_cylinder(polarization, order):
    # The order is lower if the electric field crosses a curved surface.
    frequency, half, distance = 0.3, 2.0, 1.6
    omega = 2 * np.pi * frequency

    def current(t):
        return np.exp(-(((t - 4) / 1.3) ** 2)) * np.sin(omega * (t - 4))

    def error(cells):
        # A magnetic component is halfway between the points.
        shift = 0.5 / cells if polarization == "hz" else 0.0
        simulation = Simulation(
            (round(2 * half * cells) + 1,) * 2,
            1 / cells,
            boundaries=Layer(12),
            permittivity=lambda x, y: np.where(
                (x - half - shift) ** 2 + (y - half - shift) ** 2 < 1, 4.0, 1.0
            ),
            polarization=polarization,
        )
        steps = round(60 / simulation.dt)
        center = round(half * cells)
        near, side = round(1.5 * cells), round(1.2 * cells)
        points = ([center - near, center, center + side], [center, center + near, center + side])
        monitor = Spectrum(frequency, points)
        source = ((center + round(distance * cells), center), current)
        simulation.run(steps, sources=[source], monitors=[monitor])
        x, y = ((np.array(p) - center) / cells for p in points)
        exact = cylinder(polarization, omega, distance, np.hypot(x, y), np.arctan2(y, x))
        measured = monitor.values[0] / simulation.current_spectrum(current, frequency, steps)
        return np.abs(measured - exact).max() / np.abs(exact).max()

    coarse, fine = error(10), error(20)
    assert np.log2(coarse / fine) == pytest.approx(order, abs=0.3)
    assert fine < 0.02


@pytest.mark.parametrize("material", [lambda x: x[:2], lambda x: x * np.nan])
def test_bad_functions_are_rejected(material):
    with pytest.raises(ValueError, match=r"broadcast|finite"):
        Simulation(10, 1.0, permittivity=material)
