import numpy as np
import pytest

from fdtdpml import Layer, Power, Simulation, Spectrum

FREQUENCIES = np.array([0.04, 0.06, 0.08])


def pulse(t):
    # It starts at 1e-15. A sudden start would leave charges, with a static field.
    s = (t - 42) / 7
    return -s * np.exp(-(s**2))


@pytest.mark.parametrize(
    ("shape", "component", "steps", "exact"),
    [
        # In one dimension, half of the current goes to each side: 2 (I / 2)^2 / 2.
        ((40,), "ez", 500, lambda omega: 1 / 4),
        ((40,), "hz", 500, lambda omega: 1 / 4),
        ((30, 28), "ez", 1500, lambda omega: omega / 8),
        ((30, 28), "hz", 1500, lambda omega: omega / 8),
        ((16, 15, 14), "ex", 500, lambda omega: omega**2 / (12 * np.pi)),
    ],
)
def test_radiated_power(shape, component, steps, exact):
    simulation = Simulation(
        shape,
        1.0,
        polarization=component if len(shape) < 3 else None,
    )
    center = tuple(n // 2 for n in shape)
    small, large = (
        Power(FREQUENCIES, [slice(c - size, c + size + 1) for c in center]) for size in (2, 5)
    )
    empty = Power(FREQUENCIES, [slice(1, 5)] * len(shape))
    simulation.run(steps, sources=[(center, pulse, component)], monitors=[small, large, empty])
    current = simulation.current_spectrum(pulse, FREQUENCIES, steps, component)
    # The power does not depend on the box, and nothing leaves one without sources.
    np.testing.assert_allclose(small.values, large.values, rtol=1e-6)
    np.testing.assert_allclose(empty.values / large.values, 0, atol=1e-6)
    # The error of the grid is about (omega spacing)^2 / 8 at most here.
    expected = exact(2 * np.pi * FREQUENCIES) * np.abs(current) ** 2
    np.testing.assert_allclose(large.values, expected, rtol=0.035)


def test_planes_add_up_to_a_box():
    simulation = Simulation((20, 18), 1.0, boundaries=[Layer(6), "periodic"])
    box = Power(FREQUENCIES, (slice(4, 15), slice(None)))
    left, right = (Power(FREQUENCIES, (k, slice(None))) for k in (4, -6))
    monitors = [box, left, right]
    # Two runs are the same as one.
    for _ in range(2):
        simulation.run(300, sources=[((8, 3), pulse)], monitors=monitors)
    assert np.all(left.values < 0)
    assert np.all(right.values > 0)
    np.testing.assert_allclose(right.values - left.values, box.values, rtol=1e-12)


def test_no_power_enters_a_conductor():
    simulation = Simulation((20, 18), 1.0, boundaries=[("conductor", Layer(6)), "conductor"])
    whole = Power(FREQUENCIES, (slice(None), slice(None)))
    open_end = Power(FREQUENCIES, (19, slice(None)))
    wall = Power(FREQUENCIES, (0, slice(None)))
    simulation.run(300, sources=[((8, 3), pulse)], monitors=[whole, open_end, wall])
    np.testing.assert_array_equal(whole.values, open_end.values)
    np.testing.assert_array_equal(wall.values, 0)


def test_absorbed_power():
    # A sheet between two lossy plates: what does not leave is absorbed in them.
    conductivity = np.zeros(40)
    conductivity[[8, 9, 10, 28, 29]] = 0.3
    simulation = Simulation(40, 1.0, boundaries=Layer(20, r0=1e-9), conductivity=conductivity)
    field = Spectrum(FREQUENCIES)
    inner, outer = (Power(FREQUENCIES, slice(*ends)) for ends in ((15, 25), (3, 36)))
    simulation.run(4000, sources=[(20, pulse)], monitors=[field, inner, outer])
    absorbed = np.sum(conductivity * np.abs(field.values) ** 2, axis=1) / 2
    # In time, the conductivity acts on the mean of two steps.
    absorbed *= np.cos(np.pi * FREQUENCIES * simulation.dt)
    np.testing.assert_allclose(inner.values - outer.values, absorbed, rtol=1e-9)


def test_spectrum_is_the_transform_of_the_probes():
    simulation = Simulation((12, 12), 1.0, polarization="hz")
    electric = Spectrum(FREQUENCIES, (slice(3, 5), 4), "ey")
    magnetic = Spectrum(FREQUENCIES[0], (7, 8))
    probes = [((3, 4), "ey"), ((4, 4), "ey"), (7, 8)]
    record = simulation.run(
        200, sources=[((6, 6), pulse)], probes=probes, monitors=[electric, magnetic]
    )
    times = simulation.dt * np.arange(1, 201)
    kernel = np.exp(-2j * np.pi * np.outer(FREQUENCIES, times)) * simulation.dt
    np.testing.assert_allclose(electric.values, kernel @ record[:, :2], rtol=1e-10)
    half_step = np.exp(1j * np.pi * FREQUENCIES[0] * simulation.dt)
    np.testing.assert_allclose(magnetic.values, half_step * kernel[:1] @ record[:, 2], rtol=1e-10)


@pytest.mark.parametrize(
    ("region", "message"),
    [
        ((slice(None),), "region has 1 axes"),
        ((3, 4), "one integer at most"),
        ((slice(3, 4), 5), "two points or more"),
        ((slice(3, 9, 2), 5), "step of 1"),
    ],
)
def test_bad_regions_are_rejected(region, message):
    with pytest.raises(ValueError, match=message):
        Simulation((10, 10), 1.0).run(1, monitors=[Power(0.1, region)])


def test_a_monitor_follows_one_simulation():
    monitor = Power(0.1, slice(2, 6))
    Simulation(10, 1.0).run(1, monitors=[monitor])
    with pytest.raises(ValueError, match="only follow one simulation"):
        Simulation(10, 1.0).run(1, monitors=[monitor])
