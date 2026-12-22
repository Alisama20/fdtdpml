import numpy as np
import pytest
from scipy.special import hankel2

from fdtdpml import Layer, Simulation


def pulse(t, center=3.0, width=0.6):
    s = (t - center) / width
    return -s * np.exp(-(s**2))


def test_a_sheet_of_current_radiates_half_of_it_to_each_side():
    # E = -I(t - |x|) / 2 in vacuum.
    def error(points):
        spacing = 8 / (points - 1)
        simulation = Simulation(points, spacing, boundaries="conductor", dt=spacing / 2)
        steps = round(5 / simulation.dt)
        simulation.run(steps, sources=[(points // 2, lambda t: pulse(t, center=2.5))])
        (x,) = simulation.coordinates
        near = np.abs(x - 4) < 2  # not reached by what comes back from the ends
        exact = -pulse(5 - np.abs(x - 4), center=2.5) / 2
        return np.abs(simulation.ez - exact)[near].max()

    assert np.log2(error(401) / error(801)) == pytest.approx(2, abs=0.05)


def test_a_wire_radiates_a_cylindrical_wave():
    # E / I = -(omega / 4) H0(omega r), with the second Hankel function.
    frequencies = np.array([0.4, 0.6])

    def error(cells):
        spacing, half = 1 / cells, round(1.5 * cells)
        layer = Layer(cells, r0=1e-8)
        simulation = Simulation((2 * half + 1,) * 2, spacing, boundaries=layer)
        probes = [(half + cells, half), (half + cells, half + cells)]
        signal = simulation.run(
            round(14 / simulation.dt), sources=[((half, half), pulse)], probes=probes
        )
        dt = simulation.dt
        times = dt * np.arange(1, len(signal) + 1)
        kernel = np.exp(-2j * np.pi * np.outer(frequencies, times))
        half_step = np.exp(1j * np.pi * frequencies * dt)[:, None]
        current = kernel @ pulse(times - dt / 2)[:, None] * half_step
        omega = 2 * np.pi * frequencies[:, None]
        exact = -omega / 4 * hankel2(0, omega * np.array([1, np.sqrt(2)]))
        return np.abs(kernel @ signal / current / exact - 1).max()

    coarse, fine = error(16), error(32)
    assert np.log2(coarse / fine) == pytest.approx(2, abs=0.15)
    assert fine < 5e-3


def test_a_mode_of_a_box_oscillates_with_the_discrete_frequency():
    simulation = Simulation((21, 31), (0.1, 0.05), boundaries="conductor")
    x, y = np.meshgrid(*simulation.coordinates, indexing="ij")
    wavenumbers = np.array([2 * np.pi / 2.0, 3 * np.pi / 1.5])
    mode = np.sin(wavenumbers[0] * x) * np.sin(wavenumbers[1] * y)
    dt = simulation.dt
    simulation.ez[...] = mode
    # At rest at t = 0, so the magnetic field is odd in time.
    simulation.hy[...] = -dt / 2 * np.diff(mode, axis=0) / 0.1
    simulation.hx[...] = dt / 2 * np.diff(mode, axis=1) / 0.05
    simulation.run(1000)
    spatial = np.sum((np.sin(wavenumbers * [0.05, 0.025]) / [0.1, 0.05]) ** 2)
    omega = 2 / dt * np.arcsin(dt * np.sqrt(spatial))
    np.testing.assert_allclose(simulation.ez, mode * np.cos(1000 * omega * dt), atol=1e-11)


def energy(simulation, permittivity):
    """Discrete energy that the scheme conserves without losses."""
    hx, hy = simulation.hx.copy(), simulation.hy.copy()
    electric = np.sum(permittivity * simulation.ez**2)
    simulation.run(1)
    return electric + np.sum(hx * simulation.hx) + np.sum(hy * simulation.hy)


def test_energy_is_conserved_with_any_material():
    rng = np.random.default_rng(0)
    permittivity = rng.uniform(1, 4, (20, 24))
    simulation = Simulation(
        (20, 24), 1.0, boundaries=["conductor", "periodic"], permittivity=permittivity
    )
    simulation.ez[1:-1] = rng.standard_normal((18, 24))
    first = energy(simulation, permittivity)
    simulation.run(2000)
    assert energy(simulation, permittivity) == pytest.approx(first, rel=1e-11)


def slab_transmission(frequency, thickness, permittivity, conductivity):
    """Exact transmission of a slab in vacuum at normal incidence."""
    omega = 2 * np.pi * frequency
    index = np.sqrt(permittivity - 1j * conductivity / omega)
    phase = omega * index * thickness
    return 1 / (np.cos(phase) + 0.5j * (index + 1 / index) * np.sin(phase))


def test_transmission_of_a_lossy_slab():
    frequencies = np.array([0.3, 0.5, 0.8])

    def error(cells):
        # From x = 2 to x = 3. The points at its faces take half of each side.
        points = 5 * cells + 1
        inside = np.zeros(points)
        inside[2 * cells : 3 * cells + 1] = 1
        inside[[2 * cells, 3 * cells]] = 0.5
        layer, signals = Layer(2 * cells, r0=1e-9), []
        for amount in (inside, 0 * inside):
            simulation = Simulation(
                points,
                1 / cells,
                boundaries=layer,
                permittivity=1 + 3 * amount,
                conductivity=0.5 * amount,
                dt=0.9 / cells,
            )
            steps = round(40 * cells / 0.9)
            signals.append(simulation.run(steps, sources=[(cells, pulse)], probes=[4 * cells]))
        times = simulation.dt * np.arange(1, steps + 1)
        kernel = np.exp(-2j * np.pi * np.outer(frequencies, times))
        through, alone = (kernel @ signal[:, 0] for signal in signals)
        # The slab replaces one unit of vacuum.
        measured = through / alone * np.exp(-2j * np.pi * frequencies)
        return np.abs(measured - slab_transmission(frequencies, 1.0, 4.0, 0.5)).max()

    coarse, fine = error(32), error(64)
    assert np.log2(coarse / fine) == pytest.approx(2, abs=0.2)
    assert fine < 1e-2


def test_a_grid_with_layers_matches_a_larger_one():
    # A source close to a corner, next to a dielectric that enters the layer.
    # The waves along the edge reach the layer at grazing angles.
    points, pad, steps = 40, 110, 200

    def record(layer, pad):
        size = points + 2 * pad
        permittivity = np.where(np.arange(size) > pad + 25, 2.5, 1.0)
        permittivity = np.broadcast_to(permittivity[:, None], (size, size))
        simulation = Simulation((size, size), 1.0, boundaries=layer, permittivity=permittivity)
        window = (slice(pad, pad + points),) * 2
        frames = []
        for _ in range(steps // 5):
            simulation.run(5, sources=[((pad + 4, pad + 5), lambda t: pulse(t, 25, 6))])
            frames.append(simulation.ez[window].copy())
        return np.array(frames)

    expected = record("conductor", pad)
    result = record(Layer(12, r0=1e-7), 0)
    assert np.abs(result - expected).max() < 1e-5 * np.abs(expected).max()


def test_the_axes_and_their_ends_are_equivalent():
    layer = Layer(6, kappa=2, alpha=0.1)
    options = {"boundaries": [(layer, "conductor"), "periodic"]}
    simulation = Simulation((20, 16), (1.0, 0.8), **options)
    simulation.run(100, sources=[((8, 3), lambda t: pulse(t, 6, 2))])

    mirrored = Simulation((20, 16), (1.0, 0.8), boundaries=[("conductor", layer), "periodic"])
    mirrored.run(100, sources=[((11, 3), lambda t: pulse(t, 6, 2))])
    np.testing.assert_allclose(mirrored.ez[::-1], simulation.ez, atol=1e-15)

    swapped = Simulation((16, 20), (0.8, 1.0), boundaries=["periodic", (layer, "conductor")])
    swapped.run(100, sources=[((3, 8), lambda t: pulse(t, 6, 2))])
    np.testing.assert_allclose(swapped.ez.T, simulation.ez, atol=1e-15)
    np.testing.assert_allclose(swapped.hx.T, -simulation.hy, atol=1e-15)

    moved = Simulation((20, 16), (1.0, 0.8), **options)
    moved.run(100, sources=[((8, 10), lambda t: pulse(t, 6, 2))])
    np.testing.assert_allclose(moved.ez, np.roll(simulation.ez, 7, axis=1), atol=1e-15)


def test_the_field_keeps_leaving_after_many_steps():
    layer = Layer(10, alpha=0.1)
    simulation = Simulation((24, 24), 1.0, boundaries=layer)
    signal = simulation.run(300, sources=[((9, 14), lambda t: pulse(t, 20, 3))], probes=[(3, 3)])
    largest = [np.abs(signal).max()]
    for steps in (4000, 8000):
        simulation.run(steps)
        largest.append(np.abs(simulation.ez).max())
    assert largest[1] < 1e-5 * largest[0]
    assert largest[2] < 0.05 * largest[1]


@pytest.mark.parametrize("shape", [20, np.int64(20), (20,), np.array([20])])
def test_the_shape_can_be_any_integer(shape):
    assert Simulation(shape, 1.0).ez.shape == (20,)


def test_one_dimension_has_no_hx():
    simulation = Simulation(10, 1.0)
    assert simulation.hy.shape == (9,)
    with pytest.raises(AttributeError, match="no hx here, only ez, hy"):
        _ = simulation.hx


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"shape": (5, 5, 5, 5)}, "one to three numbers"),
        ({"polarization": "ex"}, "polarization must be"),
        ({"shape": (5, 5, 5), "polarization": "ez"}, "only in one or two dimensions"),
        ({"shape": 2}, "3 or more"),
        ({"spacing": 0.0}, "spacing must be finite and positive"),
        ({"dt": 1.0}, "dt must be positive and at most"),
        ({"permittivity": -1.0}, "permittivity must be positive"),
        ({"permittivity": np.nan}, "permittivity must be finite"),
        ({"permittivity": np.ones(3)}, "permittivity has shape"),
        ({"conductivity": -1.0}, "conductivity must not be negative"),
        ({"boundaries": "open"}, "a boundary is a Layer"),
        ({"boundaries": [Layer()]}, "one value per axis"),
        ({"boundaries": [Layer(), ("periodic", Layer())]}, "periodic at both ends"),
    ],
)
def test_bad_input_is_rejected(options, message):
    with pytest.raises(ValueError, match=message):
        Simulation(**{"shape": (8, 8), "spacing": 1.0, **options})
