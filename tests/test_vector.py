"""Three dimensions, and the polarisation with the magnetic field along z."""

import numpy as np
import pytest

from fdtdpml import Layer, Simulation, Spectrum


def pulse(t, center=8.0, width=2.5):
    s = (t - center) / width
    return -s * np.exp(-(s**2))


@pytest.mark.parametrize("polarization", ["ez", "hz"])
def test_three_dimensions_reduce_to_two(polarization):
    rng = np.random.default_rng(1)
    permittivity, conductivity = rng.uniform(1, 3, (14, 12)), rng.uniform(0, 0.2, (14, 12))
    ends = [(Layer(5, kappa=2, alpha=0.1), "conductor"), Layer(4)]
    flat = Simulation(
        (14, 12),
        (1.0, 0.8),
        boundaries=ends,
        permittivity=permittivity,
        conductivity=conductivity,
        polarization=polarization,
        dt=0.4,
    )
    flat.run(80, sources=[((5, 6), pulse)])
    deep = Simulation(
        (14, 12, 3),
        (1.0, 0.8, 0.7),
        boundaries=[*ends, "periodic"],
        permittivity=np.repeat(permittivity[..., None], 3, axis=2),
        conductivity=np.repeat(conductivity[..., None], 3, axis=2),
        dt=0.4,
    )
    # The current of a wire is that of a dipole over its length.
    source = ((5, 6, slice(None)), lambda t: 0.7 * pulse(t), polarization)
    deep.run(80, sources=[source])
    for name in flat.components:
        expected = flat.field(name)[..., None]
        np.testing.assert_allclose(
            deep.field(name), np.broadcast_to(expected, deep.field(name).shape), atol=1e-14
        )
    others = set(deep.components) - set(flat.components)
    assert all(np.all(deep.field(name) == 0) for name in others)


def test_the_three_axes_are_equivalent():
    rng = np.random.default_rng(2)
    shape, spacing = (9, 10, 11), (1.0, 0.9, 0.8)
    permittivity = rng.uniform(1, 3, shape)
    ends = [(Layer(4), "conductor"), "periodic", (Layer(3, kappa=3), Layer(5, alpha=0.2))]
    first = Simulation(shape, spacing, boundaries=ends, permittivity=permittivity)
    first.run(40, sources=[((4, 5, 6), pulse, "ex")])
    # Move each axis one place: x to y, y to z and z to x.
    second = Simulation(
        (11, 9, 10),
        (0.8, 1.0, 0.9),
        boundaries=[ends[2], ends[0], ends[1]],
        permittivity=np.moveaxis(permittivity, 2, 0),
    )
    second.run(40, sources=[((6, 4, 5), pulse, "ey")])
    for kind in "eh":
        for old, new in ("xy", "yz", "zx"):
            expected = np.moveaxis(first.field(kind + old), 2, 0)
            assert np.abs(expected).max() > 0
            np.testing.assert_allclose(second.field(kind + new), expected, atol=1e-15)


def test_a_mode_of_a_box_oscillates_with_the_discrete_frequency():
    shape, spacing = (9, 11, 8), np.array([0.1, 0.05, 0.08])
    simulation = Simulation(shape, spacing, boundaries="conductor")
    wavenumbers = np.array([2, 3, 1]) * np.pi / ((np.array(shape) - 1) * spacing)
    discrete = 2 / spacing * np.sin(wavenumbers * spacing / 2)
    # The discrete divergence is zero if the amplitudes are normal to this vector.
    amplitudes = np.cross(discrete, [1.0, 2.0, -1.0])
    modes = {}
    for c, name in enumerate(("ex", "ey", "ez")):
        factors = []
        for k in range(3):
            half = k == c
            x = (np.arange(shape[k] - half) + half / 2) * spacing[k]
            factors.append((np.cos if half else np.sin)(wavenumbers[k] * x))
        modes[name] = amplitudes[c] * np.einsum("i,j,k", *factors)
        simulation.field(name)[...] = modes[name]
    simulation.run(500)
    dt = simulation.dt
    phase = np.arcsin(dt / 2 * np.linalg.norm(discrete))  # omega dt / 2
    # Without magnetic field at -dt / 2, the electric field is even around that time.
    ratio = np.cos(1001 * phase) / np.cos(phase)
    for name, mode in modes.items():
        np.testing.assert_allclose(simulation.field(name), ratio * mode, atol=1e-10)


def test_energy_is_conserved_with_any_material():
    rng = np.random.default_rng(3)
    shape = (8, 9, 7)
    points = rng.uniform(1, 4, shape)
    ends = ["conductor", "periodic", "conductor"]
    simulation = Simulation(shape, (1.0, 0.7, 0.9), boundaries=ends, permittivity=points)
    permittivity = {}
    for axis, name in enumerate(("ex", "ey", "ez")):
        mean = 2 / (1 / points + 1 / np.roll(points, -1, axis))
        permittivity[name] = mean if ends[axis] == "periodic" else np.delete(mean, -1, axis)
        simulation.field(name)[...] = rng.standard_normal(simulation.field(name).shape)
    simulation.run(1)

    def energy():
        electric = sum(np.sum(e * simulation.field(c) ** 2) for c, e in permittivity.items())
        before = {c: simulation.field(c).copy() for c in ("hx", "hy", "hz")}
        simulation.run(1)
        return electric + sum(np.sum(h * simulation.field(c)) for c, h in before.items())

    first = energy()
    simulation.run(1000)
    assert energy() == pytest.approx(first, rel=1e-11)


def test_a_dipole_radiates_the_exact_field():
    # In the plane normal to the dipole, at two distances, one along a diagonal.
    frequency = 0.4
    omega = 2 * np.pi * frequency

    def current(t):
        return pulse(t, center=2.5, width=0.7)

    def error(cells):
        half = round(1.2 * cells)
        layer = Layer(8, r0=1e-6)
        simulation = Simulation((2 * half + 1,) * 3, 1 / cells, boundaries=layer)
        steps = round(9 / simulation.dt)
        points = ([half + cells] * 2, [half, half + cells], [half] * 2)
        monitor = Spectrum(frequency, points)
        simulation.run(steps, sources=[((half, half, half), current)], monitors=[monitor])
        measured = monitor.values[0] / simulation.current_spectrum(current, frequency, steps)
        x = omega * np.array([1, np.sqrt(2)])
        exact = -1j * omega**2 / (4 * np.pi * x) * np.exp(-1j * x) * (1 - 1j / x - 1 / x**2)
        return np.abs(measured / exact - 1).max()

    coarse, fine = error(5), error(10)
    assert np.log2(coarse / fine) == pytest.approx(2, abs=0.3)
    assert fine < 0.01


def test_layers_in_three_dimensions_match_a_larger_grid():
    # A dipole next to a corner, on a dielectric that enters the layers.
    points, pad, steps = 14, 24, 70

    def record(layer, pad):
        shape = (points + 2 * pad,) * 3
        permittivity = np.where(np.arange(shape[0]) > pad + 8, 2.0, 1.0)[:, None, None]
        simulation = Simulation(
            shape, 1.0, boundaries=layer, permittivity=np.broadcast_to(permittivity, shape), dt=0.55
        )
        window = (slice(pad, pad + points - 1),) * 3
        source = ((pad + 3, pad + 4, pad + 3), pulse, "ey")
        frames = []
        for _ in range(steps // 5):
            simulation.run(5, sources=[source])
            frames.append([simulation.field(c)[window].copy() for c in simulation.components])
        return np.array(frames)

    expected = record("conductor", pad)
    difference = record(Layer(10), 0) - expected
    assert np.abs(difference).max() < 1e-4 * np.abs(expected).max()


def test_the_field_of_a_dipole_leaves():
    # Without alpha, part of the field close to the dipole stays forever.
    simulation = Simulation((12, 12, 12), 1.0)
    source = ((6, 6, 6), lambda t: pulse(t, 18, 3))
    peak = np.abs(simulation.run(100, sources=[source], probes=[(9, 9, 6)])).max()
    simulation.run(900)
    assert max(np.abs(simulation.field(c)).max() for c in simulation.components) < 1e-5 * peak


@pytest.mark.parametrize("polarization", ["ez", "hz"])
def test_transmission_of_a_plate_at_an_angle(polarization):
    # The faces are not at points of the grid. One wavelength fits in the periodic axis.
    period, left, right, permittivity = 1.5, 2.0125, 3.0, 2.25
    frequencies = np.array([0.8, 0.9, 1.1])
    wavenumber = 2 * np.pi / period
    omega = 2 * np.pi * frequencies
    outside = np.sqrt(omega**2 - wavenumber**2)
    inside = np.sqrt(permittivity * omega**2 - wavenumber**2)
    ratio = inside / outside / (permittivity if polarization == "hz" else 1)
    phase = inside * (right - left)
    exact = np.exp(1j * outside * (right - left)) / (
        np.cos(phase) + 0.5j * (ratio + 1 / ratio) * np.sin(phase)
    )

    # A narrow band. Waves close to the cutoff at 1 / period take too long to leave.
    def wave(t):
        return np.exp(-(((t - 10) / 3) ** 2)) * np.sin(2 * np.pi * 0.95 * t)

    def error(cells):
        shape = (5 * cells + 1, round(period * cells))
        profile = np.cos(wavenumber * np.arange(shape[1]) / cells)
        layer = Layer(20, r0=1e-12, order=4)
        signals = []
        for value in (permittivity, 1.0):
            simulation = Simulation(
                shape,
                1 / cells,
                boundaries=[layer, "periodic"],
                permittivity=lambda x, y, value=value: np.where((x > left) & (x < right), value, 1),
                polarization=polarization,
                dt=0.65 / cells,
            )
            # In the period, a magnetic component is halfway between the points.
            monitor = Spectrum(frequencies, (4 * cells, 0))
            source = ((cells, slice(None)), lambda t: wave(t) * profile)
            simulation.run(round(60 / simulation.dt), sources=[source], monitors=[monitor])
            signals.append(monitor.values)
        return np.abs(signals[0] / signals[1] - exact).max()

    coarse, fine = error(16), error(32)
    assert np.log2(coarse / fine) == pytest.approx(2, abs=0.25)
    assert fine < 0.04
