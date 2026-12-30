(physics-grain-hydrogen)=
# Hydrogen of a-C(:H) grains: tabulate or track?

Laboratory UV-dehydrogenation and H-atom re-hydrogenation laws for covalent amorphous
carbon (`a-C(:H)`) grains, equilibrium relaxation timescales, PDR advection tests,
sub-grid mixing biases, and CALIMA's tracked-hydrogen operator.

In CALIMA's tracked-hydrogen rung M1 ({doc}`/physics/gsd/growth-and-composition`), the
covalent carbon bins ($1.06\text{–}53.1\,\mathrm{nm}$, bins 4–7) carry the hydrogen mass
$M_{\rm H}$ alongside the carbon mass $M_{\rm C}$. Each grain's atomic $\mathrm{H/C}$
ratio sets its optical band gap $E_g$ and therefore its opacity and charging properties
({doc}`carbon-optics`, {doc}`charging-cm20`). This page evaluates when grain hydrogen
must be tracked dynamically versus when a local-equilibrium lookup table suffices,
covering the grain half of the P2 benchmark suite (tests T1 and T4–T6; the analogous
molecular PAH hydrogenation balance is treated on
{doc}`/physics/pah-photophysics/hydrogenation` and {doc}`/physics/gsd/pah-seam-and-kernels`,
where {cite:t}`mphyd-Montillaud2013` [Sect. 5.3] likewise found relaxation times of
$10^2\text{–}10^4\,\mathrm{yr}$ for large PAHs in NGC 7023).

## Laboratory rate laws

`pycalima.gsd.hydrogen` evolves a bin's carbon-weighted atomic hydrogen-to-carbon ratio
$x \equiv \mathrm{H/C}$ according to

$$
\frac{{\rm d}x}{{\rm d}t} = -k_{\rm UV}(x)\,(x - x_{\min}) + k_{\rm H}\,(x_{\max} - x) \qquad [\mathrm{s^{-1}}],
$$ (eq-mphyd-ode)

where $k_{\rm UV}(x)$ is the UV photodissociation rate of C–H bonds, $k_{\rm H}$ is the
atomic-hydrogen re-hydrogenation rate, $x_{\min}$ is the UV-processed aromatic floor,
and $x_{\max}$ is the H-atom saturation plateau. Every parameter in Eq. {eq}`eq-mphyd-ode`
is anchored to laboratory measurements ({numref}`tbl-mphyd-params`):

- **UV dehydrogenation.** Following {cite:t}`mphyd-Mennella2001`, UV C–H bond loss is
  first order in the remaining C–H bonds:

  $$
  k_{\rm UV}(x) = Y_{\rm CH}\,\Phi_{\rm abs}(x;\,6.8\text{–}13.6\,\mathrm{eV}) \qquad [\mathrm{s^{-1}}],
  $$ (eq-mphyd-kuv)

  where $\Phi_{\rm abs}$ [$\mathrm{photons\,s^{-1}\,C^{-1}}$] is the bin's own photon
  absorption rate per carbon atom evaluated at its instantaneous band gap $E_g(x)$
  ({doc}`carbon-optics`), and $Y_{\rm CH} = 0.02$ broken C–H bonds per absorbed photon
  ({cite:t}`mphyd-Alata2014`, {cite:t}`mphyd-Mate2014`; laboratory range $0.014\text{–}0.025$).
  Combined with CALIMA's UV cross sections, Eq. {eq}`eq-mphyd-kuv` yields an effective
  photodestruction cross section $\sigma_d \approx 1.4\times 10^{-19}\,\mathrm{cm^2}$,
  inside the measured $1\text{–}3\times 10^{-19}\,\mathrm{cm^2}$ range. Because $E_g$
  depends on $x$, $k_{\rm UV}$ is state-dependent.
- **UV-processing floor.** $x_{\min}$ corresponds to the laboratory UV-processing limit
  $X_{\rm H} \approx 0.05$ ($E_g = 0.215\,\mathrm{eV}$, {cite:t}`mphyd-Jones2012c`),
  including the particle's passivated surface hydrogen ({eq}`eq-mpcarb-hc` on
  {doc}`carbon-optics`).
- **Atomic-H re-hydrogenation.** Re-hydrogenation by gas-phase H atoms proceeds at

  $$
  k_{\rm H} = \frac{1}{4}\,\sigma_f(T)\,n(\mathrm{H\,I})\,v_{\rm H}(T) \qquad [\mathrm{s^{-1}}],
  $$ (eq-mphyd-kh)

  where $n(\mathrm{H\,I})$ [$\mathrm{cm^{-3}}$] is the atomic hydrogen number density,
  $v_{\rm H}(T)$ [$\mathrm{cm\,s^{-1}}$] is the mean thermal speed of H atoms at gas
  temperature $T$, and the factor $1/4$ converts $n v$ to the isotropic H flux per unit
  grain surface area. The formation cross section $\sigma_f(T)$ adopts
  $\sigma_f(300\,\mathrm{K}) = 1.9\times 10^{-18}\,\mathrm{cm^2}$
  ({cite:t}`mphyd-Mennella2002`) with the $E_a / k_{\rm B} = 70\,\mathrm{K}$ activation
  barrier of {cite:t}`mphyd-Mennella2006`, normalised at $300\,\mathrm{K}$, and saturates
  at {cite:t}`mphyd-Mennella2002`'s plateau of bulk $\mathrm{H/C} = 0.65$
  ($E_g = 1.69\,\mathrm{eV}$).

:::{table} Laboratory constants used by `pycalima.gsd.hydrogen` in Eqs. {eq}`eq-mphyd-ode`–{eq}`eq-mphyd-kh`.
:name: tbl-mphyd-params

| Parameter | Value | Physical meaning | Source |
|---|---|---|---|
| $Y_{\rm CH}$ | $0.02$ (range $0.014\text{–}0.025$) | C–H bonds broken per absorbed $6.8\text{–}13.6\,\mathrm{eV}$ photon | {cite:t}`mphyd-Alata2014`, {cite:t}`mphyd-Mate2014` |
| $\sigma_d$ (implied) | $\approx 1.4\times 10^{-19}\,\mathrm{cm^2}$ | Effective C–H photodestruction cross section (measured $1\text{–}3\times 10^{-19}$) | {cite:t}`mphyd-Mennella2001` |
| $x_{\min}$ (bulk floor) | $X_{\rm H} \approx 0.05$ ($E_g = 0.215\,\mathrm{eV}$) | Laboratory limit of UV dehydrogenation | {cite:t}`mphyd-Jones2012c` |
| $\sigma_f(300\,\mathrm{K})$ | $1.9\times 10^{-18}\,\mathrm{cm^2}$ | H-atom C–H formation cross section at $300\,\mathrm{K}$ | {cite:t}`mphyd-Mennella2002` |
| $E_a / k_{\rm B}$ | $70\,\mathrm{K}$ | Activation temperature for C–H bond formation | {cite:t}`mphyd-Mennella2006` |
| $x_{\max}$ (bulk plateau) | $\mathrm{H/C} = 0.65$ ($E_g = 1.69\,\mathrm{eV}$) | H-atom re-hydrogenation saturation plateau | {cite:t}`mphyd-Mennella2002` |

:::

:::{admonition} Choice: Isotropic surface flux $n v / 4$ and diffuse-ISM balance
:class: calima-choice

{cite:t}`mphyd-Mennella2002` estimated a diffuse-ISM balance of
$\Gamma = k_{\rm UV}/k_{\rm H} \approx 0.5$ using an H flux of
$8\times 10^6\,\mathrm{cm^{-2}\,s^{-1}}$, which corresponds to $n v$ rather than the
isotropic surface flux $n v / 4$. Including the geometric $1/4$ factor in
Eq. {eq}`eq-mphyd-kh` together with {cite:t}`mphyd-Mennella2006`'s $70\,\mathrm{K}$
activation barrier slows CNM re-hydrogenation by $\sim 10\times$, placing covalent grains
in diffuse gas near the dehydrogenated end (bulk $E_g \approx 0.3\text{–}0.65\,\mathrm{eV}$).
:::

## Relaxation timescales (T1)

Near local equilibrium $x_{\rm eq}$, perturbations in Eq. {eq}`eq-mphyd-ode` decay on the
relaxation timescale

$$
\tau_{\rm relax} = \frac{1}{k_{\rm UV}(x_{\rm eq}) + k_{\rm H}} \qquad [\mathrm{s}].
$$ (eq-mphyd-trelax)

{numref}`tbl-mphyd-trelax` tabulates $\tau_{\rm relax}$ (in years) at $T = 100\,\mathrm{K}$
for bin 4 ($1.06\text{–}2.82\,\mathrm{nm}$) across FUV intensity (in units of the
{cite:t}`mphyd-Mathis1983` field) and atomic hydrogen density $n(\mathrm{H\,I})$
(`diagnostics/gsd/check_hydrogen_tracking.py`).

:::{table} Equilibrium hydrogenation relaxation time $\tau_{\rm relax}$ [$\mathrm{yr}$] ({eq}`eq-mphyd-trelax`) for bin 4 ($1.06\text{–}2.82\,\mathrm{nm}$) at $T = 100\,\mathrm{K}$, as a function of FUV intensity (in {cite:t}`mphyd-Mathis1983` units) and $n(\mathrm{H\,I})$.
:name: tbl-mphyd-trelax

| FUV [{cite:t}`mphyd-Mathis1983`] $\backslash$ $n(\mathrm{H\,I})$ [$\mathrm{cm^{-3}}$] | $0.1$ | $3.2$ | $100$ | $3200$ | $10^5$ |
|---:|---:|---:|---:|---:|---:|
| $10^{-3}$ | $2\times 10^6$ | $2\times 10^5$ | $7\times 10^3$ | $230$ | $7$ |
| $10^{-1}$ | $3\times 10^4$ | $2.5\times 10^4$ | $6\times 10^3$ | $230$ | $7$ |
| $1$ | $2900$ | $2900$ | $2000$ | $210$ | $7$ |
| $10^2$ | $29$ | $29$ | $29$ | $25$ | $6$ |
| $10^4$ | $0.3$ | $0.3$ | $0.3$ | $0.3$ | $0.3$ |

:::

The equilibrium sits at the UV floor wherever $\mathrm{FUV}/n(\mathrm{H\,I}) \gtrsim 10^{-2}\,\mathrm{cm^3}$,
and at the H-atom plateau wherever $\mathrm{FUV}/n(\mathrm{H\,I}) \lesssim 10^{-4}\,\mathrm{cm^3}$.
Bins 5–7 behave similarly, with bin 7 ($20\text{–}53\,\mathrm{nm}$) relaxing $\sim 1.7\times$
more slowly because larger grains absorb fewer UV photons per carbon atom. By contrast,
grain charge relaxes in hours to weeks, so charging can remain tabulated conditional on
the instantaneous hydrogen state ({doc}`charging-cm20`,
{doc}`/physics/gsd/charging-and-disruption`).

## Advected parcels across PDRs and ISM phases (T4)

To test non-equilibrium lags in realistic astrophysical environments, gas parcels are
advected at $0.3, 1,$ and $3\,\mathrm{km\,s^{-1}}$ through the isobaric Orion Bar and
Horsehead Nebula PDR profiles of {cite:t}`mphyd-Murga2020` (Fig. 2 data, scaled with the
{cite:t}`mphyd-Mathis1983` FUV spectrum), both inward into the cloud and outward from
it (outward parcels start at the H-atom plateau $x_{\max}$ to represent hydrogenated
cloud material entering the PDR). A third benchmark cycles a parcel periodically between
CNM and WNM conditions. Comparing the full implicit ODE integration of
Eq. {eq}`eq-mphyd-ode` against the instantaneous equilibrium table yields:

- **Orion Bar:** Relaxation takes less than $1\,\mathrm{yr}$ out to $A_V \approx 4$, so
  grains track local equilibrium closely. The only large deviation occurs at the profile's
  final grid point ($A_V \approx 5$), where $n(\mathrm{H\,I})$ rises abruptly and the
  equilibrium jumps to the H plateau.
- **Horsehead, inward:** Equilibrium holds across the UV-lit surface layer
  ($A_V \lesssim 1.5$). Deeper into the cloud, $\tau_{\rm relax}$ exceeds the remaining
  crossing time and grains freeze in their dehydrogenated state ($E_g = 0.24\text{–}0.44\,\mathrm{eV}$
  against the $0.215\,\mathrm{eV}$ floor; $|\Delta E_g| = 0.03\text{–}0.48\,\mathrm{eV}$).
- **Horsehead, outward:** Hydrogenated cloud material persists out to $A_V \approx 2.5\text{–}3$
  and reaches equilibrium only by $A_V \approx 1.5\text{–}2$, leaving the equilibrium
  approximation in error by $0.5\text{–}1.4\,\mathrm{eV}$ across the transition layer.
- **CNM $\leftrightarrow$ WNM cycling:** For cycle periods of $10^4\text{–}10^5\,\mathrm{yr}$,
  local equilibrium errs by $0.14\text{–}0.28\,\mathrm{eV}$, falling to
  $0.04\text{–}0.09\,\mathrm{eV}$ at $10^6\,\mathrm{yr}$.

These band-gap errors translate into large opacity errors because the far-IR opacity of
a-C(:H) is exponentially sensitive to $E_g$ near the aromatic limit ({doc}`carbon-optics`):
a $0.1\,\mathrm{eV}$ shift changes $\kappa(100\,\mu\mathrm{m})$ by a factor of $2\text{–}3$,
and the largest Horsehead outward errors reach $\Delta \ln \kappa_{100} \approx 8\text{–}9$.
At $3.4\,\mu\mathrm{m}$ and in the visible, the logarithmic opacity errors are
$3\text{–}10\times$ smaller.

## Exact frozen-rate operator step for RAMSES (T6)

Over a hydrodynamical time step $\Delta t$, RAMSES advances each bin's $\mathrm{H/C}$
ratio via `BinHydrogen.step` using the exact analytical solution of Eq. {eq}`eq-mphyd-ode`
with the rates $k_{\rm UV}$ and $k_{\rm H}$ frozen at the start of the step:

$$
x(t + \Delta t) = x_{\rm eq} + \left[x(t) - x_{\rm eq}\right]\,\exp\!\left[-\left(k_{\rm UV} + k_{\rm H}\right)\Delta t\right], \qquad
x_{\rm eq} = \frac{k_{\rm UV} x_{\min} + k_{\rm H} x_{\max}}{k_{\rm UV} + k_{\rm H}}.
$$ (eq-mphyd-step)

Eq. {eq}`eq-mphyd-step` is unconditionally stable, bounded strictly inside
$[x_{\min}, x_{\max}]$, and requires no sub-cycling. Against the exact implicit ODE
under the same held environmental conditions, it agrees to within $0.05\,\mathrm{eV}$ at
every step end across all T4 trajectories for time steps $\Delta t = 10^2\text{–}10^4\,\mathrm{yr}$.
The remaining error (up to $\sim 1\,\mathrm{eV}$ for $10^3\text{–}10^4\,\mathrm{yr}$ steps
across the steep Orion Bar front) arises solely from holding the cell's environmental
state fixed while a parcel traverses the gradient—the standard spatial-resolution limit
shared by any cell-by-cell operator.

## Sub-grid mixing bias (T5)

When two gas parcels with different hydrogenation histories mix inside one grid cell, a
single tracked scalar $M_{\rm H}/M_{\rm C}$ records only the carbon-weighted mean $\mathrm{H/C}$.
Because the far-IR opacity is strongly nonlinear in $E_g$, the opacity evaluated at the
mean $\mathrm{H/C}$ underpredicts the true mixture opacity. {numref}`tbl-mphyd-mixing`
quantifies the relative bias $\kappa(\overline{\mathrm{H/C}}) / \overline{\kappa} - 1$
for 1:1 mixing at equal carbon mass.

:::{table} Relative opacity bias $\kappa(\overline{\mathrm{H/C}}) / \overline{\kappa} - 1$ from representing a 1:1 equal-carbon mixture of two grain populations by a single mean $\mathrm{H/C}$ scalar.
:name: tbl-mphyd-mixing

| Bin | Mixed populations (1:1 carbon) | $3.4\,\mu\mathrm{m}$ | $0.55\,\mu\mathrm{m}$ | $100\,\mu\mathrm{m}$ |
|---:|---|---:|---:|---:|
| 4 | CNM equilibrium $+$ WNM equilibrium | $-3\%$ | $0\%$ | $-24\%$ |
| 4 | CNM equilibrium $+$ H plateau (cloud material) | $-67\%$ | $-30\%$ | $-99.6\%$ |
| 7 | CNM equilibrium $+$ WNM equilibrium | $-14\%$ | $-3\%$ | $-55\%$ |
| 7 | CNM equilibrium $+$ H plateau (cloud material) | $-67\%$ | $-27\%$ | $-99\%$ |

:::

In UV-lit gas, any mixed population relaxes to local equilibrium within
$\lesssim 3\times 10^3\,\mathrm{yr}$ ({numref}`tbl-mphyd-trelax`), so the mixing bias
persists only where grains with contrasting histories meet inside UV-shielded gas.

## Treatment map for carbonaceous grains

Synthesising tests T1 and T4–T6 yields three operational regimes for covalent carbon
grains ({numref}`tbl-mphyd-regimes`): equilibrium (**E**), single-scalar tracked
hydrogen (**M**, rung M1), and multi-population tracking (**F**). Tracking $M_{\rm H}$
via Eq. {eq}`eq-mphyd-step` is inexpensive and exact, and is required whenever dust
evolves beyond UV-lit layers. Whether the shielded-mixing **F** regime affects synthetic
observables depends on the far-IR emission weight of $1\text{–}53\,\mathrm{nm}$ grains
inside shielded gas.

:::{table} Regime map for treating hydrogen in $1\text{–}53\,\mathrm{nm}$ covalent a-C(:H) grains.
:name: tbl-mphyd-regimes

| Astrophysical regime | Recommended treatment |
|---|---|
| UV-lit gas ($\mathrm{FUV} \gtrsim 1$ {cite:t}`mphyd-Mathis1983`, or dense atomic gas) varying on $\gtrsim 10^5\,\mathrm{yr}$ | **E**: local-equilibrium table suffices ($\tau_{\rm relax} \lesssim 3\times 10^3\,\mathrm{yr}$) |
| PDR transition layers ($A_V \approx 1.5\text{–}3$), cloud outflows, phase cycling faster than $10^5\,\mathrm{yr}$, shielded gas | **M**: single tracked $M_{\rm H}/M_{\rm C}$ advanced with Eq. {eq}`eq-mphyd-step` |
| Shielded gas where populations with contrasting histories mix (for far-IR observables) | **F**: a single scalar is insufficient (mixing bias up to $-99\%$ at $100\,\mu\mathrm{m}$) |

:::

:::{admonition} Open question: Laboratory extrapolations, thermal channels, and mantle accretion
:class: calima-open

Four physical idealisations remain open in the current grain-hydrogen model:
1. **UV lamp extrapolation:** Laboratory VUV lamps stop at $10.5\,\mathrm{eV}$
   ({cite:t}`mphyd-Mennella2001`, {cite:t}`mphyd-Alata2014`); CALIMA assumes the same
   yield $Y_{\rm CH}$ holds across $10.5\text{–}13.6\,\mathrm{eV}$ and scales from thin
   laboratory films to spherical nanoparticles.
2. **Nanoparticle thermal channels:** Multiphoton and single-photon thermal C–H loss in
   the smallest grains is omitted here and deferred to the molecular PAH and thermal-spike
   networks ({doc}`/physics/pah-photophysics/hydrogenation`,
   {doc}`/physics/gsd/ice-and-stochastic-heating`).
3. **Dense-gas C$+$H mantle accretion:** Accretion in dense clouds currently adds carbon
   only ({doc}`/physics/gsd/growth-and-composition`), with hydrogen supplied solely by
   atomic-H attachment; starting outward cloud parcels at the H plateau is therefore an
   assumption.
4. **PDR profile inputs:** The T4 advection benchmarks use the {cite:t}`mphyd-Murga2020`
   profiles as published with the {cite:t}`mphyd-Mathis1983` FUV spectral shape scaled by
   the profile's $\chi$.
:::

## Validation

The rate laws, equilibrium relaxation grid, PDR advection trajectories, frozen-rate
operator step, and mixing biases are verified by
`diagnostics/gsd/check_hydrogen_tracking.py` ({numref}`tbl-mphyd-validation`):

1. **Laboratory cross-section consistency:** Coupling $Y_{\rm CH} = 0.02$
   ({cite:t}`mphyd-Alata2014`, {cite:t}`mphyd-Mate2014`) with CALIMA's UV absorption
   cross sections ({doc}`carbon-optics`) reproduces an effective C–H photodestruction
   cross section $\sigma_d \approx 1.4\times 10^{-19}\,\mathrm{cm^2}$, squarely inside
   {cite:t}`mphyd-Mennella2001`'s measured $1\text{–}3\times 10^{-19}\,\mathrm{cm^2}$
   interval.
2. **Operator-step convergence against implicit ODE:** Across all Orion Bar, Horsehead,
   and CNM $\leftrightarrow$ WNM trajectories ({cite:t}`mphyd-Murga2020`) and time steps
   $\Delta t = 10^2\text{–}10^4\,\mathrm{yr}$, `BinHydrogen.step` ({eq}`eq-mphyd-step`)
   agrees with the implicit ODE integration of Eq. {eq}`eq-mphyd-ode` to within
   $0.05\,\mathrm{eV}$ under held conditions, with strict preservation of
   $x \in [x_{\min}, x_{\max}]$.

:::{table} Summary of laboratory and numerical verification checks for `pycalima.gsd.hydrogen`.
:name: tbl-mphyd-validation

| Check | Measured result | Reference / Scope |
|---|---|---|
| Effective UV C–H cross section $\sigma_d$ | $\approx 1.4\times 10^{-19}\,\mathrm{cm^2}$ (measured $1\text{–}3\times 10^{-19}$) | {cite:t}`mphyd-Mennella2001`, {cite:t}`mphyd-Alata2014`, {cite:t}`mphyd-Mate2014` |
| `BinHydrogen.step` vs. implicit ODE (held conditions) | $|\Delta E_g| \le 0.05\,\mathrm{eV}$, unconditionally stable | $\Delta t = 10^2\text{–}10^4\,\mathrm{yr}$, all T4 paths |
| Orion Bar PDR tracking ($A_V \le 4$) | $\tau_{\rm relax} < 1\,\mathrm{yr}$; tracks equilibrium | {cite:t}`mphyd-Murga2020` isobaric profile |
| Horsehead outward lag ($A_V \approx 1.5\text{–}3$) | Equilibrium error $0.5\text{–}1.4\,\mathrm{eV}$ ($\Delta\ln\kappa_{100} \approx 8\text{–}9$) | Confirms need for tracked $M_{\rm H}$ (rung M1) |
| 1:1 shielded mixing bias (CNM $+$ H plateau) | $-67\%$ ($3.4\,\mu\mathrm{m}$), $-99\%$ to $-99.6\%$ ($100\,\mu\mathrm{m}$) | Bins 4 and 7 ({numref}`tbl-mphyd-mixing`) |

:::

## References

```{bibliography}
:filter: docname in docnames
:keyprefix: mphyd-
:labelprefix: mphyd-
```
