# Method

## Equations

With $`c = \varepsilon_0 = \mu_0 = 1`$, Maxwell's equations are

```math
\varepsilon\,\frac{\partial \mathbf E}{\partial t} + \sigma_m \mathbf E = \nabla\times\mathbf H - \mathbf J,
\qquad
\frac{\partial \mathbf H}{\partial t} = -\nabla\times\mathbf E - \mathbf M.
```

$`\sigma_m`$ is the conductivity of the material, $`\mathbf J`$ the electric current of the sources and $`\mathbf M`$ the magnetic one.

If nothing depends on z, the components separate into two sets that do not see each other: $`E_z, H_x, H_y`$ and $`H_z, E_x, E_y`$. These are the two polarisations in two dimensions, `"ez"` and `"hz"`. In one dimension, $`H_x`$ or $`E_x`$ is zero too.

## Grid

In the Yee grid [1] each component of $`\mathbf E`$ is halfway between the points along its own axis. Each one of $`\mathbf H`$ is halfway along the other two axes, and half a time step behind. All the derivatives are then central differences, and the error is of second order in the spacing and in $`\Delta t`$. The divergence of the discrete curl is zero, so the charges are conserved.

A plane wave with a wavevector $`\mathbf k`$ follows the relation

```math
\varepsilon\,\Omega^2 = K_x^2 + K_y^2 + K_z^2, \qquad
\Omega = \frac{2}{\Delta t}\sin\frac{\omega\Delta t}{2}, \qquad
K_x = \frac{2}{\Delta x}\sin\frac{k_x\Delta x}{2}.
```

The scheme is stable if $`\Delta t \le \sqrt{\varepsilon}\,/\sqrt{1/\Delta x^2 + 1/\Delta y^2 + 1/\Delta z^2}`$ for the smallest $`\varepsilon`$. The library takes 0.95 times that.

Along an axis, a wave on the grid is slower than it should be by $`(\pi/N)^2/6`$ at most, with $`N`$ cells per wavelength in the material. That is 0.4 % for 20 cells and 1.6 % for 10. The phase error grows with the distance.

## Surfaces between materials

A component of $`\mathbf E`$ along a surface is continuous, and it needs the mean of $`\varepsilon`$ in its cell. Across the surface it is $`\varepsilon E`$ that is continuous, and the mean must be that of $`1/\varepsilon`$. The library takes

- the arithmetic mean around the point for a component that is at the points (`ez` in one and two dimensions), and
- for a component halfway between two points, the arithmetic mean across its axis, and then the harmonic mean along it from one point to the next.

This is right for surfaces normal to the axes, at any position in the cell, and the error is of second order. For it, the library needs to know where the surface is, so give the permittivity as a function of the coordinates. With an array, the surface is halfway between two points.

A curved surface is in between, and the result depends on the polarisation. These are the largest errors for a wire next to a cylinder of index 2, against the exact series:

| Cells per wavelength in the cylinder | 17 | 33 | 50 | 67 |
|---|---|---|---|---|
| `"ez"`, function | 2.8 % | 0.8 % | 0.5 % | 0.3 % |
| `"ez"`, array | 9.1 % | 3.3 % | 2.3 % | 1.3 % |
| `"hz"`, function | 4.0 % | 1.5 % | 0.9 % | 0.6 % |
| `"hz"`, array | 2.4 % | 1.1 % | 1.3 % | 1.2 % |

For `"ez"` the error is of second order. For `"hz"` the order is about 1.4. Three dimensions use the same means, so expect the same at a curved surface. Second order there needs a tensor in the cells of the surface [5], which the library does not have yet (#10).

For a metal, give its points a conductivity much larger than $`1/\Delta t`$, such as $`10^8`$, in an array. They act as a perfect conductor.

## Layers

Replace each derivative along x by $`s^{-1}\,\partial/\partial x`$ with

```math
s(x) = \kappa(x) + \frac{\sigma(x)}{\alpha(x) + i\omega}.
```

This is the same as a complex coordinate $`\tilde x = \int s\,dx`$ [2, 3]. A plane wave $`e^{-ik_x x}`$ becomes $`e^{-ik_x\tilde x}`$, so it decays without any reflection. For $`\alpha = 0`$ the decay is $`\exp(-\cos\theta\int\sigma\,dx)`$ in vacuum, the same for all frequencies. The wave crosses the layer twice, so a layer of thickness $`d`$ with $`\sigma = \sigma_{max}(x/d)^m`$ reflects

```math
|R| = R_0^{\cos\theta}, \qquad \sigma_{max} = -\frac{(m + 1)\ln R_0}{2d}.
```

In time, $`s^{-1}`$ is a convolution with an exponential. It needs one more variable $`\psi`$ per derivative [4]:

```math
\frac{1}{s}\frac{\partial f}{\partial x} \to \frac{1}{\kappa}\frac{\partial f}{\partial x} + \psi, \qquad
\psi^{n} = b\,\psi^{n-1} + a\left(\frac{\partial f}{\partial x}\right)^{n},
```

```math
b = e^{-(\sigma/\kappa + \alpha)\Delta t}, \qquad a = \frac{\sigma\,(b - 1)}{\kappa\,(\sigma + \kappa\alpha)}.
```

The coefficients are taken where each derivative is: at the points for $`E`$, and halfway for $`H`$.

A conductivity in the equations of $`E`$ and $`H`$ is not the same thing. If a layer normal to x has $`\sigma`$ in the equations of $`E`$ and $`H_y`$ only, it absorbs without reflection at normal incidence. At an angle, the term with $`H_x`$ also needs $`\sigma`$, and the layer reflects. This happened in the first version of the code: 5 % at 30 degrees and 25 % at 56, with 10 cells.

## Reflection on the grid

For one frequency, $`s^{-1}`$ on the grid is

```math
g = \frac{1}{\kappa} + \frac{a}{1 - b\,e^{-i\omega\Delta t}}.
```

Let $`E_j`$ be the electric field along the layer at depth $`j`$, in cells. Without the other components, the equations of both polarisations are

```math
g_j\left[g_{j+1/2}\,(E_{j+1} - E_j) - g_{j-1/2}\,(E_j - E_{j-1})\right] = -q^2E_j,
\qquad q^2 = \Delta x^2\left(\varepsilon\,\Omega^2 - K_y^2\right) = \Delta x^2\,\varepsilon\,\Omega^2\cos^2\theta.
```

The last equality defines the angle: $`\sin\theta = K_y/(\sqrt{\varepsilon}\,\Omega)`$. The conductor sets $`E_N = 0`$. Starting there with $`E_{N-1} = 1`$, the recurrence gives $`E_0`$ and $`E_{-1}`$. Before the layer $`E_j = e^{-ikj} + R\,e^{ikj}`$, with $`q = 2\sin(k/2)`$, and so

```math
R = \frac{E_0\,e^{ik} - E_{-1}}{E_{-1} - E_0\,e^{-ik}}.
```

There is no approximation here beyond those of the simulation, so both agree up to rounding.

## Choosing a layer

There are two contributions to $`R`$. What crosses the layer and comes back is $`R_0^{\cos\theta}`$, and it falls with $`\sigma`$. What reflects from the steps of $`\sigma`$ on the grid grows with $`\sigma`$ and falls with the number of cells. The best $`\sigma`$ is where they are similar, and it depends on the number of cells. `design` looks for it, and for the exponent $`m`$.

Some advice:

- Give `design` the frequencies that matter, and the largest angle that waves can have. A large angle costs little. With 10 cells and angles up to 60 degrees, the largest reflection is 3e-5. Up to 85 degrees it is 2e-4, and a layer designed for 60 reflects much more there.
- Up to 80 degrees, 10 cells are enough for 1e-4 and 20 for 2e-7.
- Leave `kappa` at 1 unless there are waves that decay next to the layer. With 12 cells, `kappa=5` made the error of the test near a corner 16 times larger.
- Leave `alpha` at 0 in one and two dimensions. Below a frequency of $`\alpha/2\pi`$ the layer absorbs little, and what the pulse has there takes long to leave.
- In three dimensions, use an `alpha` of 0.05 over the spacing, as the default layer does. The field next to a dipole decays without travelling, and with $`\alpha = 0`$ part of it stays in the grid: 0.3 % of the peak in one test, and 1e-7 with `alpha`.

## Sources

A source is a current at one component of the field, at the middle of the step. The library divides it by the volume of the cell. In vacuum, with $`I(t) = I\,e^{i\omega t}`$, the field and the power are

| Dimensions | Source | Field | Power |
|---|---|---|---|
| 1 | sheet with a current $`I`$ per unit of length | $`-\frac{1}{2}\,I\,e^{-i\omega\lvert x\rvert}`$ | $`\lvert I\rvert^2/4`$ per unit of area |
| 2 | wire with a current $`I`$ | $`-\frac{\omega}{4}\,I\,H_0^{(2)}(\omega r)`$ | $`\omega\lvert I\rvert^2/8`$ per unit of length |
| 3 | dipole of current times length $`I`$, in its normal plane | $`-\frac{i\omega I}{4\pi r}\,e^{-i\omega r}\left(1 - \frac{i}{\omega r} - \frac{1}{\omega^2r^2}\right)`$ | $`\omega^2\lvert I\rvert^2/12\pi`$ |

A magnetic current gives the same, with the magnetic field in place of the electric one.

The current of a dipole takes charge from one end to the other. If its integral over time is not zero, the charge stays there with its static field, and so it does if the current starts with a jump. A pulse such as a Gaussian times a sine around its centre avoids both. This applies to `"hz"` in two dimensions and to three.

## Spectra and power

A monitor adds up the transform while the simulation runs,

```math
\hat F(\omega) = \sum_n F(t_n)\,e^{-i\omega t_n}\,\Delta t,
```

with the times $`t_n`$ of each component. The field must have left the grid when the simulation ends, or the sum is cut. The power through a plane of points is

```math
P = \frac12\,\mathrm{Re}\int \left(\hat{\mathbf E}\times\hat{\mathbf H}^*\right)\cdot d\mathbf S,
```

with $`\hat{\mathbf H}`$ as the mean of its values at both sides of the plane, and half the weight for the points at the edges. With these choices, the balance of power in a box is exact on the grid. The power that leaves a box does not depend on its size, only on the sources and the losses inside.

## References

1. K. S. Yee, *IEEE Trans. Antennas Propag.* **14**, 302 (1966). [doi:10.1109/TAP.1966.1138693](https://doi.org/10.1109/TAP.1966.1138693)
2. J.-P. Berenger, *J. Comput. Phys.* **114**, 185 (1994). [doi:10.1006/jcph.1994.1159](https://doi.org/10.1006/jcph.1994.1159)
3. W. C. Chew and W. H. Weedon, *Microw. Opt. Technol. Lett.* **7**, 599 (1994). [doi:10.1002/mop.4650071304](https://doi.org/10.1002/mop.4650071304)
4. J. A. Roden and S. D. Gedney, *Microw. Opt. Technol. Lett.* **27**, 334 (2000). [doi:10.1002/1098-2760(20001205)27:5<334::AID-MOP14>3.0.CO;2-A](https://doi.org/10.1002/1098-2760%2820001205%2927:5%3C334::AID-MOP14%3E3.0.CO;2-A)
5. A. Farjadpour et al., *Opt. Lett.* **31**, 2972 (2006). [doi:10.1364/OL.31.002972](https://doi.org/10.1364/OL.31.002972)
