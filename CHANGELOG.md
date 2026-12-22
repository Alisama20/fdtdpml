# Changelog

This project follows [Semantic Versioning](https://semver.org).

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

[0.1.0]: https://github.com/Alisama20/fdtdpml/releases/tag/v0.1.0
