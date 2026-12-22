import numpy as np
import pytest

from fdtdpml import Layer, Simulation, design, reflection


def spectrum(signal, dt, frequencies):
    times = dt * np.arange(1, len(signal) + 1)
    return np.exp(-2j * np.pi * np.outer(frequencies, times)) @ signal


def measured_reflection(layer, frequencies, steps, waveform, *, periodic=(), **options):
    """Reflection in a simulation, against another one where the layer is out of reach.

    The left end is also out of reach: nothing comes back from it in time.
    """
    points, line = steps + 50, tuple(slice(None) for _ in periodic)
    boundaries = [("conductor", layer), *["periodic"] * len(periodic)]
    options["spacing"] = 1.0
    near = Simulation((points, *periodic), boundaries=boundaries, **options)
    boundaries[0] = "conductor"
    far = Simulation((2 * points, *periodic), boundaries=boundaries, dt=near.dt, **options)
    # The electric field along the layer.
    component = "ey" if near.main == "hz" else "ez"
    arguments = {
        "sources": [((points - 30, *line), waveform)],
        "probes": [((points - 1, *(0 for _ in periodic)), component)],
    }
    total = near.run(steps, **arguments)[:, 0]
    incident = far.run(steps, **arguments)[:, 0]
    ratio = spectrum(total - incident, near.dt, frequencies) / spectrum(
        incident, near.dt, frequencies
    )
    return ratio, near.dt


@pytest.mark.parametrize(
    ("layer", "steps"),
    [
        (Layer(8, r0=1e-5), 700),
        (Layer(10, r0=1e-10, order=4), 700),
        (Layer(3, r0=1e-2, order=0, kappa=2), 700),
        # Slow waves stay longer in a layer with alpha.
        (Layer(6, r0=1e-4, order=1, kappa=3, alpha=0.1), 3500),
    ],
)
def test_the_simulation_gives_the_predicted_reflection(layer, steps):
    frequencies = np.array([0.02, 0.04, 0.06])

    def waveform(t):
        return np.exp(-(((t - 60) / 10) ** 2)) * np.sin(0.25 * (t - 60))

    measured, dt = measured_reflection(layer, frequencies, steps, waveform)
    predicted = reflection(layer, frequencies, spacing=1.0, dt=dt)
    np.testing.assert_allclose(measured, predicted, rtol=1e-6)


@pytest.mark.parametrize(("polarization", "permittivity"), [("ez", 1.0), ("ez", 1.7), ("hz", 1.4)])
def test_the_prediction_holds_at_oblique_incidence(polarization, permittivity):
    # One wavelength fits in the periodic axis, which fixes the angle.
    points, frequencies = 20, np.array([0.08, 0.09])
    layer = Layer(8, r0=1e-5, kappa=2)
    profile = np.cos(2 * np.pi * np.arange(points) / points)

    def waveform(t):
        return np.exp(-(((t - 160) / 40) ** 2)) * np.sin(2 * np.pi * 0.085 * t) * profile

    measured, dt = measured_reflection(
        layer,
        frequencies,
        1200,
        waveform,
        periodic=(points,),
        permittivity=permittivity,
        polarization=polarization,
    )
    transverse = 2 * np.sin(np.pi / points)
    total = 2 * np.sin(np.pi * frequencies * dt) / dt * np.sqrt(permittivity)
    angle = np.arcsin(transverse / total)
    assert np.degrees(angle).min() > 25
    predicted = reflection(layer, frequencies, angle, spacing=1.0, dt=dt, permittivity=permittivity)
    np.testing.assert_allclose(measured, predicted, rtol=1e-5)


def test_a_fine_grid_gives_the_reflection_of_the_continuous_layer():
    # Without the error of the grid, |R| = r0 ** cos(angle). The recursion of the
    # layer is of first order in the time step, and the extrapolation removes it.
    angle = np.radians([0, 30, 60])
    exact = 1e-3 ** np.cos(angle)
    coarse, fine = (
        np.abs(reflection(Layer(n, r0=1e-3), 0.5, angle, spacing=2 / n, dt=1 / n))
        for n in (1000, 2000)
    )
    np.testing.assert_allclose((coarse - exact) / (fine - exact), 2, rtol=0.01)
    np.testing.assert_allclose(2 * fine - coarse, exact, rtol=1e-4)


def test_an_empty_layer_is_a_conductor():
    # The wave goes to the conductor and back: two times 7 cells.
    result = reflection(Layer(7, r0=1.0), 0.05, spacing=1.0, dt=0.9)
    wavenumber = 2 * np.arcsin(np.sin(np.pi * 0.05 * 0.9) / 0.9)
    assert complex(result) == pytest.approx(-np.exp(-14j * wavenumber), rel=1e-12)


@pytest.mark.parametrize("cells", [5, 10, 20])
def test_the_designed_layer_beats_the_usual_rule(cells):
    band = {"frequencies": np.linspace(0.02, 0.1, 9), "angles": np.radians([0, 20, 40, 60])}
    frequency, angle = np.meshgrid(band["frequencies"], band["angles"])
    designed = design(cells, spacing=1.0, dt=0.67, **band)
    # The largest conductivity is usually 0.8 (order + 1) / spacing.
    usual = Layer(cells, r0=np.exp(-2 * 0.8 * cells))
    worst = [
        np.abs(reflection(layer, frequency, angle, spacing=1.0, dt=0.67)).max()
        for layer in (designed, usual)
    ]
    assert worst[0] < 0.8 * worst[1]
    if cells == 20:
        assert worst[0] < 1e-7


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"cells": 0}, "cells must be 1 or more"),
        ({"r0": 0.0}, "r0 must be between 0 and 1"),
        ({"order": -1.0}, "order must not be negative"),
        ({"kappa": 0.5}, "kappa must be 1 or more"),
        ({"alpha": -1.0}, "alpha must not be negative"),
    ],
)
def test_bad_layers_are_rejected(options, message):
    with pytest.raises(ValueError, match=message):
        Layer(**options)


@pytest.mark.parametrize(
    ("frequency", "angle", "message"),
    [
        (0.0, 0.0, "frequency must be positive"),
        (0.7, 0.0, "below 1 / "),
        (0.1, 2.0, "angle must be between"),
        (0.45, 0.0, "too coarse"),
    ],
)
def test_waves_out_of_range_are_rejected(frequency, angle, message):
    with pytest.raises(ValueError, match=message):
        reflection(Layer(), frequency, angle, spacing=1.1, dt=0.9)
