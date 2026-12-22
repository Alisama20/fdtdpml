# fdtdpml

[![CI](https://github.com/Alisama20/fdtdpml/actions/workflows/ci.yml/badge.svg)](https://github.com/Alisama20/fdtdpml/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/fdtdpml)](https://pypi.org/project/fdtdpml/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml)
[![License: GPL-2.0](https://img.shields.io/badge/license-GPL--2.0-green)](LICENSE)

<img align="right" width="380" alt="The wave of a wire crosses a Luneburg lens and leaves the grid as a beam" src="docs/images/lens.gif">

A small Python library for electromagnetic waves in one, two and three dimensions, with finite differences in the time domain (FDTD).

- **Absorbing layers.** Waves leave the grid through a convolutional perfectly matched layer (PML).
- **Known reflection.** One function gives the reflection of a layer at any frequency and angle, and the simulation agrees with it.
- **Layers designed for your problem.** Another one finds the best layer for a band of frequencies and angles.
- **Spectra and power** from one pulse, computed while the simulation runs.
- **Any permittivity and conductivity**, given as an array or as a function that is averaged in each cell. The ends can also be conductors or periodic.

It only needs NumPy and SciPy. The tests compare the solver with results known in closed form.

<br clear="right">

## Installation

```bash
pip install fdtdpml
```

## Quick start

A wire next to a dielectric plate. By default there is a layer of 10 cells at each end:

```python
import numpy as np
from fdtdpml import Simulation


def permittivity(x, y):
    return np.where((x > 4) & (x < 5), 4.0, 1.0)


def current(t):
    return np.exp(-(((t - 2) / 0.5) ** 2)) * np.sin(2 * np.pi * t)


simulation = Simulation((200, 120), spacing=0.05, permittivity=permittivity)
signal = simulation.run(500, sources=[((40, 60), current)], probes=[(150, 60)])

signal[:, 0]  # electric field at the probe after each step
simulation.ez  # electric field on the grid now
```

In two dimensions the electric field is along z, or in the plane with `polarization="hz"`. With three numbers in the shape, the simulation has the six components. This is the power of a short dipole at two frequencies:

```python
from fdtdpml import Power

frequencies = np.array([0.5, 1.0])
simulation = Simulation((30, 30, 30), spacing=0.05)
box = Power(frequencies, [slice(10, 21)] * 3)
simulation.run(400, sources=[((15, 15, 15), current, "ex")], monitors=[box])

amplitude = simulation.current_spectrum(current, frequencies, 400, "ex")
box.values / abs(amplitude) ** 2  # [0.262, 1.058]
(2 * np.pi * frequencies) ** 2 / (12 * np.pi)  # [0.262, 1.047], the exact power
```

The reflection of a layer, without a simulation:

```python
from fdtdpml import Layer, design, reflection

grid = {"spacing": 0.05, "dt": 0.033}
abs(reflection(Layer(10), 1.0, np.radians(45), **grid))  # 2.2e-05
abs(reflection(Layer(10), 1.0, np.radians(80), **grid))  # 8.7e-04
```

The best layer of 20 cells for these frequencies and angles:

```python
frequencies, angles = np.linspace(0.5, 2, 7), np.radians([0, 20, 40, 60, 80])
layer = design(20, frequencies=frequencies, angles=angles, **grid)
simulation = Simulation((200, 120), spacing=0.05, boundaries=layer)
```

Each axis can have its own ends, such as `boundaries=[(layer, "conductor"), "periodic"]`. The units are those of the length, with a speed of light of 1. With `spacing` in microns, the time is in microns over the speed of light, and a frequency is the inverse of the wavelength in microns.

## Examples

Each script in [`examples/`](examples) writes the figure shown here. They also need Matplotlib and Pillow.

**Luneburg lens** ([`lens.py`](examples/lens.py)). It turns the wave of a wire into a beam. The error of the layers is 1e-4 of the field of the beam. With conductors at the ends, the echoes hide the beam.

![Field of a wire next to a Luneburg lens, with layers and with conductors at the ends](docs/images/lens.png)

**Dipole in front of a mirror** ([`dipole_mirror.py`](examples/dipole_mirror.py)). In three dimensions. The wave that comes back from the mirror changes the power that the dipole radiates. One pulse gives all the heights in wavelengths, within 0.02 of the exact result.

![Field of a dipole normal to a mirror and along it, and radiated power against the height](docs/images/dipole_mirror.png)

**Brewster angle** ([`brewster.py`](examples/brewster.py)). Glass does not reflect a wave at 56 degrees if the electric field is in the plane of the figure. The reflected power agrees with the formulas of Fresnel within 0.01.

![Two beams that hit glass at the Brewster angle, and reflected power against the angle](docs/images/brewster.png)

**Reflection of a layer** ([`reflection.py`](examples/reflection.py)). The prediction agrees with the simulation to 0.03 %. A thicker layer only helps if its conductivity changes with it. Up to 80 degrees, the designed layer of 10 cells reflects 7e-5 at most, and the one of 20 cells 1e-7.

![Reflection against the angle, and largest reflection against the number of cells](docs/images/reflection.png)

**Bragg mirror** ([`bragg_mirror.py`](examples/bragg_mirror.py)). One pulse gives the reflection and the transmission at all frequencies. They agree with the exact result to 0.9 % of the power, with 87 cells per wavelength in the material of higher index.

![Refractive index of the mirror, and its reflection and transmission against frequency](docs/images/bragg_mirror.png)

## Validation

| Check | Reference | Agreement |
|---|---|---|
| Sheet of current in vacuum | closed form | measured order within 0.05 |
| Wire in vacuum | Hankel function | 0.5 %, second order |
| Dipole in vacuum | closed form | 1 %, second order |
| Power of a sheet, a wire and a dipole | closed form | 3.5 % |
| The same power through two boxes | equal | 1e-6 |
| Plate with losses | closed form | 1 %, second order |
| Plate at an angle, both polarisations | closed form | 4 %, second order |
| Wire next to a cylinder | exact series | 2 %, order 2 (`"ez"`) and 1.4 (`"hz"`) |
| Mode of a box in two and three dimensions | frequency of the grid | 1e-10 |
| Energy with a random permittivity | conserved | 1e-11 |
| Three dimensions with nothing along z | two dimensions | 1e-14 |
| Reflection of a layer, normal incidence | `reflection` | 1e-6 |
| Reflection of a layer at an angle, both polarisations | `reflection` | 1e-5 |
| `reflection` on a fine grid | closed form | 1e-4 |
| Source near a corner, with a dielectric that enters the layer | larger grid | 1e-5 of the field, 1e-4 in three dimensions |
| Field left after 12,000 steps | decays | below 1e-6 |

These are the tolerances of the test suite, which runs on Linux, macOS and Windows.

## How it works

Inside a layer, the derivatives normal to it are divided by a complex number,

```math
s = \kappa + \frac{\sigma}{\alpha + i\omega}.
```

A wave decays there without reflection at any frequency and angle, if the space is continuous. On a grid the layer does reflect, because $`\sigma`$ jumps from one point to the next. For one frequency, the equations of the layer are a recurrence with one unknown per point, and `reflection` solves it. The result includes all the errors of the grid, and it takes less than a millisecond.

[`docs/method.md`](docs/method.md) has the derivation, and how to choose the grid and the layer.

## Limitations

- Materials have no dispersion ([#9](https://github.com/Alisama20/fdtdpml/issues/9)), and the sources are currents at points, without plane waves ([#8](https://github.com/Alisama20/fdtdpml/issues/8)). [Meep](https://github.com/NanoComp/meep) has all of this today.
- If the electric field crosses a curved surface, the error falls with the power 1.4 of the spacing, and not with its square ([#10](https://github.com/Alisama20/fdtdpml/issues/10)).
- The default layer is not good for waves almost parallel to it. It reflects 2 % at 85 degrees. Use `design` with those angles, or put the ends further away.
- It uses one core. A step takes 0.3 ms with 200 × 200 points, 1.5 ms with 500 × 500 and 50 ms with 100 × 100 × 100 on a laptop.

The [milestones](https://github.com/Alisama20/fdtdpml/milestones) show what comes next.

## Contributing

Bug reports and pull requests are welcome. [CONTRIBUTING.md](CONTRIBUTING.md) explains how to set up the project and run the checks.

## Citation

See [CITATION.cff](CITATION.cff), or use "Cite this repository" on GitHub.

## Authors

**A. S. Amari Rabah** and **B. Gómez Peinado**

Project began as part of the coursework for *Computational Methods in Non-Linear Physics* — Master's Degree in Physics and Mathematics (Fisymat), University of Granada, Spain. The original notebooks, in Spanish and English, are in the tag [`coursework`](https://github.com/Alisama20/fdtdpml/tree/coursework).

## License

[GPL-2.0](LICENSE)
