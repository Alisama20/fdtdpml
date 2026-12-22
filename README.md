# fdtdpml

[![CI](https://github.com/Alisama20/fdtdpml/actions/workflows/ci.yml/badge.svg)](https://github.com/Alisama20/fdtdpml/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/fdtdpml)](https://pypi.org/project/fdtdpml/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml)
[![License: GPL-2.0](https://img.shields.io/badge/license-GPL--2.0-green)](LICENSE)

<img align="right" width="380" alt="The wave of a wire crosses a Luneburg lens and leaves the grid as a beam" src="docs/images/lens.gif">

A small Python library for electromagnetic waves in one and two dimensions, with finite differences in the time domain (FDTD).

- **Absorbing layers.** Waves leave the grid through a convolutional perfectly matched layer (PML).
- **Known reflection.** One function gives the reflection of a layer at any frequency and angle, and the simulation agrees with it.
- **Layers designed for your problem.** Another one finds the best layer for a band of frequencies and angles.
- **Any permittivity and conductivity**, with conductors or periodic ends where you need them.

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

permittivity = np.ones((200, 120))
permittivity[80:100] = 4.0


def current(t):
    return np.exp(-(((t - 2) / 0.5) ** 2)) * np.sin(2 * np.pi * t)


simulation = Simulation((200, 120), spacing=0.05, permittivity=permittivity)
signal = simulation.run(500, sources=[((40, 60), current)], probes=[(150, 60)])

signal[:, 0]  # electric field at the probe after each step
simulation.ez  # electric field on the grid now
```

The reflection of a layer, without a simulation:

```python
from fdtdpml import Layer, design, reflection

grid = {"spacing": 0.05, "dt": simulation.dt}
abs(reflection(Layer(10), 1.0, np.radians(45), **grid))  # 2.3e-05
abs(reflection(Layer(10), 1.0, np.radians(80), **grid))  # 7.7e-04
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

**Reflection of a layer** ([`reflection.py`](examples/reflection.py)). The prediction agrees with the simulation to 0.03 %. A thicker layer only helps if its conductivity changes with it. Up to 80 degrees, the designed layer of 10 cells reflects 7e-5 at most, and the one of 20 cells 1e-7.

![Reflection against the angle, and largest reflection against the number of cells](docs/images/reflection.png)

**Bragg mirror** ([`bragg_mirror.py`](examples/bragg_mirror.py)). One pulse gives the reflection and the transmission at all frequencies. They agree with the exact result to 0.9 % of the power, with 87 cells per wavelength in the material of higher index.

![Refractive index of the mirror, and its reflection and transmission against frequency](docs/images/bragg_mirror.png)

## Validation

| Check | Reference | Agreement |
|---|---|---|
| Sheet of current in vacuum | closed form | measured order within 0.05 |
| Wire in vacuum | Hankel function | 0.5 %, second order |
| Plate with losses | closed form | 1 %, second order |
| Mode of a box, 1,000 steps | frequency of the grid | 1e-11 |
| Energy with a random permittivity, 2,000 steps | conserved | 1e-11 |
| Reflection of a layer, normal incidence | `reflection` | 1e-6 |
| Reflection of a layer, 26 to 40 degrees | `reflection` | 1e-5 |
| `reflection` on a fine grid | closed form | 1e-4 |
| Wire near a corner, with a dielectric that enters the layer | larger grid | 1e-5 of the field |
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

- The electric field is along z. Three dimensions and the other polarisation are planned ([#3](https://github.com/Alisama20/fdtdpml/issues/3)).
- Materials have no dispersion ([#9](https://github.com/Alisama20/fdtdpml/issues/9)), and the sources are currents at points, without plane waves ([#8](https://github.com/Alisama20/fdtdpml/issues/8)). [Meep](https://github.com/NanoComp/meep) has all of this today.
- Curved surfaces follow the grid, unless you average the permittivity in each cell ([#7](https://github.com/Alisama20/fdtdpml/issues/7)).
- The default layer is not good for waves almost parallel to it. It reflects 2 % at 85 degrees. Use `design` with those angles, or put the ends further away.
- It uses one core. A step takes 0.3 ms with 200 × 200 points and 2 ms with 500 × 500 on a laptop.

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
