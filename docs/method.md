# Method

## Equations

With the electric field along z and $`c = \varepsilon_0 = \mu_0 = 1`$, Maxwell's equations are

```math
\varepsilon\,\frac{\partial E}{\partial t} + \sigma_m E = \frac{\partial H_y}{\partial x} - \frac{\partial H_x}{\partial y} - J,
\qquad
\frac{\partial H_x}{\partial t} = -\frac{\partial E}{\partial y},
\qquad
\frac{\partial H_y}{\partial t} = \frac{\partial E}{\partial x}.
```

$`\sigma_m`$ is the conductivity of the material. In one dimension, $`H_x`$ and the derivatives along y are not there.

## Grid

The Yee grid [1] has $`E`$ at the points, $`H_y`$ halfway between them along x and $`H_x`$ halfway along y. The magnetic field is also half a time step behind. All the derivatives are then central differences, and the error is of second order in $`\Delta x`$ and $`\Delta t`$.

A plane wave with wavenumbers $`k_x, k_y`$ follows the relation

```math
\varepsilon\,\Omega^2 = K_x^2 + K_y^2, \qquad
\Omega = \frac{2}{\Delta t}\sin\frac{\omega\Delta t}{2}, \qquad
K_x = \frac{2}{\Delta x}\sin\frac{k_x\Delta x}{2}.
```

The scheme is stable if $`\Delta t \le \sqrt{\varepsilon}\,/\sqrt{1/\Delta x^2 + 1/\Delta y^2}`$ for the smallest $`\varepsilon`$. The library takes 0.95 times that.

Along an axis, a wave on the grid is slower than it should be by $`(\pi/N)^2/6`$ at most, with $`N`$ cells per wavelength in the material. That is 0.4 % for 20 cells and 1.6 % for 10. The phase error grows with the distance.

At a surface between two materials, give the point the average permittivity of its cell. The error is then still of second order. For a metal, give its points a conductivity much larger than $`1/\Delta t`$, such as $`10^8`$. They act as a perfect conductor.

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

Let $`E_j`$ be the field at depth $`j`$ in the layer, in cells. Without the magnetic field, the equations are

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
- Use an `alpha` above 0 in long simulations. With $`\alpha = 0`$, what is left of the field at low frequency takes longer to disappear.

## Sources

The current $`I(t)`$ of a wire enters as $`J = I/(\Delta x\,\Delta y)`$ at one point, at the middle of the step. In vacuum its field is

```math
E = -\frac{\omega}{4}\,I\,H_0^{(2)}(\omega r).
```

In one dimension the source is a sheet with a current $`I`$ per unit of length, and $`E = -I(t - |x|)/2`$.

## References

1. K. S. Yee, *IEEE Trans. Antennas Propag.* **14**, 302 (1966). [doi:10.1109/TAP.1966.1138693](https://doi.org/10.1109/TAP.1966.1138693)
2. J.-P. Berenger, *J. Comput. Phys.* **114**, 185 (1994). [doi:10.1006/jcph.1994.1159](https://doi.org/10.1006/jcph.1994.1159)
3. W. C. Chew and W. H. Weedon, *Microw. Opt. Technol. Lett.* **7**, 599 (1994). [doi:10.1002/mop.4650071304](https://doi.org/10.1002/mop.4650071304)
4. J. A. Roden and S. D. Gedney, *Microw. Opt. Technol. Lett.* **27**, 334 (2000). [doi:10.1002/1098-2760(20001205)27:5<334::AID-MOP14>3.0.CO;2-A](https://doi.org/10.1002/1098-2760%2820001205%2927:5%3C334::AID-MOP14%3E3.0.CO;2-A)
