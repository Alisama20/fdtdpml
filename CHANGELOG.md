# Changelog

This project follows [Semantic Versioning](https://semver.org).

## [0.2.0] - 2026-12-22

### Added

- `Simulation` in three dimensions, with the six components of the field (#3).
- `polarization="hz"` in one and two dimensions, with the magnetic field along z (#3).
- Permittivity and conductivity as functions of the coordinates, which are averaged in each cell (#7).
- `Spectrum` and `Power`: the Fourier transform of the field and the power through a plane or out of a box, computed while the simulation runs (#6). `Simulation.current_spectrum` gives the transform of the current of a source.
- Sources and probes in any component of the field. A source in a magnetic component is a magnetic current.
- `design` accepts `kappa` and `alpha`.

## [0.1.0] - 2026-12-22

### Added

- `Simulation`: waves with the electric field along z, in one and two dimensions, with any permittivity and conductivity. Each end of the grid can be a layer, a conductor or periodic.
- `Layer`: a convolutional perfectly matched layer.
- `reflection`: the reflection of a layer for a frequency and an angle, without a simulation.
- `design`: the layer that reflects least for a band of frequencies and angles.

### Fixed

- The layers in two dimensions absorb waves that arrive at an angle (#1). The first version of the code reflected 15 % at 46 degrees.

### Removed

- The classes of the coursework, `FDTD1D` and `FDTD2D`, with the Mur and magnetic ends. They are in the tag [`coursework`](https://github.com/Alisama20/fdtdpml/tree/coursework), with the notebooks.

[0.2.0]: https://github.com/Alisama20/fdtdpml/releases/tag/v0.2.0
[0.1.0]: https://github.com/Alisama20/fdtdpml/releases/tag/v0.1.0
