(physics-carbon-optics)=
# Optics and heat capacity of the carbon carriers

The optical constants, coated-sphere Mie efficiencies, hydrogen bookkeeping, and
harmonic heat capacities of CALIMA's amorphous carbon (`a-C(:H)`) dust carriers.

In CALIMA's two-moment GSD solver ({doc}`/physics/gsd/materials-and-optics`),
carbonaceous dust lives on one grid in carbon mass (`pycalima.gsd.carbon.CarbonLayout`).
Two optical carriers share its smallest bins (`CARRIERS`, {numref}`tbl-mpcarb-carriers`),
feeding both the grain-size distribution tables ({doc}`/physics/gsd/growth-and-composition`,
{doc}`/physics/gsd/pah-seam-and-kernels`) and the charging and photoelectric-heating
models ({doc}`charging-cm20`, {doc}`charging-heating`). Below $N_{\rm C} \approx 400$
($a \approx 1.06\,\mathrm{nm}$), molecular PAH photophysics is handled separately by
`pycalima.pahchem` ({doc}`/physics/pah-photophysics/absorption`).

:::{table} Carbonaceous optical carriers available on CALIMA's carbon-mass grid (`pycalima.gsd.carbon.CARRIERS`).
:name: tbl-mpcarb-carriers

| Carrier | Material structure | Band gap $E_g$ [$\mathrm{eV}$] | Density $\rho$ [$\mathrm{g\,cm^{-3}}$] | Optical source |
|---|---|---:|---:|---|
| `aromatic` | THEMIS CM20: a-C below $20\,\mathrm{nm}$; a-C:H core in a $20\,\mathrm{nm}$ a-C mantle above | $0.1$ | $1.60$ | DustEM `Q_CM20` below $20\,\mathrm{nm}$; coated-sphere Mie with {cite:t}`mpcarb-Jones2012c` $n, k$ above (`themis_optics.mie_efficiencies`) |
| `aromatic_dustem` | Same CM20 core–mantle structure | $0.1$ | $1.60$ | DustEM v4.3 `Q_CM20`/`G_CM20` throughout (`themis_optics.efficiencies`; benchmark only) |
| `aliphatic` | Homogeneous a-C:H | $2.5$ | $1.33$ | {cite:t}`mpcarb-Jones2012c` optEC(s)(a) $n, k$ (`jones2012_optics`) |

:::

:::{admonition} Choice: Default CALIMA carrier vs. DustEM benchmark
:class: calima-choice

THEMIS ({cite:t}`mpcarb-Jones2013`) and DustEM guide CALIMA's carbon-carrier choices,
but do not fix them. Wherever a more physically or numerically well-founded prescription
is available—specifically coated-sphere Mie recursion above $20\,\mathrm{nm}$ and a
strictly harmonic heat capacity—CALIMA's default `aromatic` carrier adopts it. The
original DustEM tables remain available through `aromatic_dustem` (and the charging
material `cm20` on {doc}`charging-cm20`) for one-to-one benchmarks against DustEM.
:::

## Hydrogen bookkeeping

Every bin mass $M$ in CALIMA counts carbon only. Each carrier holds hydrogen at the fixed
bulk atomic fraction set by its optical band gap $E_g$ ({cite:t}`mpcarb-Jones2012a`,
Paper I):

$$
X_{\rm H} = \frac{E_g}{4.3\,\mathrm{eV}}.
$$ (eq-mpcarb-xh)

A grain of carbon mass $m$ therefore has total mass $m_{\rm tot}$ and hydrogen-to-carbon
mass ratio $f_{\rm H}$ given by

$$
m_{\rm tot} = m\,(1 + f_{\rm H}), \qquad
f_{\rm H} = \frac{X_{\rm H}\,m_{\rm H}}{(1 - X_{\rm H})\,m_{\rm C}},
$$ (eq-mpcarb-fh)

where $m_{\rm H}$ and $m_{\rm C}$ are the atomic masses of hydrogen and carbon.
Eq. {eq}`eq-mpcarb-fh` yields $f_{\rm H} = 0.12$ for aliphatic a-C:H ($E_g = 2.5\,\mathrm{eV}$)
and $f_{\rm H} = 0.002$ for aromatic a-C ($E_g = 0.1\,\mathrm{eV}$). Evaluated at each
carrier's bulk density $\rho$, an a-C:H grain has $1.10$ times the radius of an a-C grain
carrying the same carbon mass. CALIMA evaluates optical efficiencies at that physical
radius, and `per_gram_carbon` returns cross sections per gram of carbon—the native unit
of the GSD bin tables. For large CM20 grains ($a > 20\,\mathrm{nm}$), hydrogen in the
a-C:H core is not separated from the carbon mass bookkeeping, so their carbon mass is
overestimated by up to $\sim 10\%$.

## a-C:H optical constants

`pycalima.models.dust_radiation.jones2012_optics` reads the size- and band-gap-dependent
optEC(s)(a) tables of {cite:t}`mpcarb-Jones2012c` (Paper III, CDS catalogue
`J/A+A/542/A98`, registered as the `calima-fetch-data` dataset
`optical-jones-2012-size`). The dataset provides real and imaginary refractive indices
$n$ and $k$ for 14 band gaps from $E_g = -0.1$ to $2.67\,\mathrm{eV}$ and 7 grain radii
$a \in \{0.33, 0.5, 1, 3, 10, 30, 100\}\,\mathrm{nm}$ across 1000 wavelengths from
$0.02\,\mu\mathrm{m}$ to $1\,\mathrm{m}$.

CALIMA adopts the following rules when evaluating $m(\lambda, a, E_g) = n + i k$:

- **Column labels.** The CDS `ReadMe` swaps the labels of columns 7 and 8 as
  $E_g = 1.5$ and $1.15\,\mathrm{eV}$; the true values are $1.25$ and $1.5\,\mathrm{eV}$
  ({cite:t}`mpcarb-Jones2012b`, Paper II, Table 1). CALIMA reads them in the corrected
  order, and automated tests verify that $k$ decreases monotonically with $E_g$ in the
  visible for $a \ge 3\,\mathrm{nm}$ (at smaller radii, size-limited aromatic clusters
  suppress $k$ in the low-$E_g$ columns).
- **Bulk density.** Following {cite:t}`mpcarb-Jones2012b`, the material density varies
  with band gap as

  $$
  \rho(E_g) = 1.3 + 0.4\,\exp\!\left[-\left(\frac{E_g}{\mathrm{eV}} + 0.2\right)\right] \qquad [\mathrm{g\,cm^{-3}}],
  $$ (eq-mpcarb-rho)

  giving $\rho = 1.60\,\mathrm{g\,cm^{-3}}$ for a-C ($E_g = 0.1\,\mathrm{eV}$) and
  $1.33\,\mathrm{g\,cm^{-3}}$ for a-C:H ($E_g = 2.5\,\mathrm{eV}$).
- **Interpolation in $E_g$ and $a$.** Between tabulated band gaps, $n$ and $\ln k$ are
  interpolated linearly in $E_g$ over $[-0.1, 2.67]\,\mathrm{eV}$. Between tabulated
  radii, CALIMA uses the effective-gap decomposition below (clamping to the nearest table
  outside $0.33\text{–}100\,\mathrm{nm}$).
- **Extreme-UV and X-ray splice ($\lambda < 0.02\,\mu\mathrm{m}$).** Below
  $0.02\,\mu\mathrm{m}$, the refractive index is computed from the {cite:t}`mpcarb-Henke1993`
  atomic scattering factors at the same composition and density ({eq}`eq-mpcarb-rho`)
  without ad-hoc rescaling. At the $0.02\,\mu\mathrm{m}$ splice, this gives $Q_{\rm abs}$
  factors of $1.23\text{–}1.27$ relative to the optEC(s)(a) table for a-C and
  $0.53\text{–}0.70$ for a-C:H (`splice_ratio`).
- **Scattering geometry.** Homogeneous Mie spheres are used for all single-composition
  grains.

### Comparison against THEMIS

Below $20\,\mathrm{nm}$, THEMIS CM20 grains are pure a-C, so the $E_g = 0.1\,\mathrm{eV}$
column of {cite:t}`mpcarb-Jones2012c` describes the same material as DustEM's `Q_CM20`
except for the empirical revisions introduced in {cite:t}`mpcarb-Jones2013` (App. C:
band reassignments and widths, narrowing of the $2175\,\text{Å}$ UV bump below
$3\,\mathrm{nm}$, and shifting/strengthening of the $\sigma\text{–}\sigma^*$ band below
$10\,\mathrm{nm}$). {numref}`tbl-mpcarb-themis-ratio` reports the band-median ratio
$Q_{\rm abs}(\text{Jones 2012}) / Q_{\rm abs}(\text{CM20})$ from
`diagnostics/dust_radiation/check_jones2012_optics.py`.

:::{table} Band-median ratio $Q_{\rm abs}(\text{Jones 2012}) / Q_{\rm abs}(\text{CM20})$ for a-C ($E_g = 0.1\,\mathrm{eV}$) using CALIMA's default effective-gap radius interpolation, compared in the final column against plain $\ln a$ interpolation (`size_interp="lna"`).
:name: tbl-mpcarb-themis-ratio

| $a$ [$\mathrm{nm}$] | FUV | UV bump | Optical | NIR | MIR | FIR | FIR (plain $\ln a$) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| $0.35$ | $1.22$ | $1.08$ | $1.72$ | $1.37$ | $0.81$ | $0.71$ | $0.71$ |
| $1$ | $1.18$ | $1.13$ | $1.10$ | $1.10$ | $1.04$ | $1.00$ | $1.00$ |
| $1.5$ | $1.17$ | $1.17$ | $1.06$ | $1.05$ | $1.03$ | $0.98$ | $0.35$ |
| $2$ | $1.15$ | $1.16$ | $1.08$ | $1.08$ | $1.06$ | $1.04$ | $0.43$ |
| $3$ | $1.03$ | $1.09$ | $1.08$ | $1.08$ | $1.08$ | $1.09$ | $1.09$ |
| $5$ | $0.99$ | $1.09$ | $1.08$ | $1.07$ | $1.04$ | $0.96$ | $0.74$ |
| $7$ | $0.95$ | $1.10$ | $1.05$ | $1.04$ | $1.03$ | $1.01$ | $0.79$ |
| $10\text{–}20$ | $1.000$ | $1.000$ | $1.000$ | $1.000$ | $1.00$ | $1.003$ | $1.003$ |

:::

At $10\text{–}20\,\mathrm{nm}$, the {cite:t}`mpcarb-Jones2012c` tables reproduce THEMIS
to $0.3\%$ in the continuum ($\le 8\%$ in bands); THEMIS's empirical modifications act
exclusively below $10\,\mathrm{nm}$. Plain $\ln a$ interpolation across the 7 published
radii misses the far-IR between $1, 3,$ and $10\,\mathrm{nm}$ by factors up to $2.8$,
because the far-IR $Q_{\rm abs}/a$ of a-C rises 180-fold between $1$ and $3\,\mathrm{nm}$
along a strongly non-power-law trajectory.

### Size-limited band gap

That steep far-IR rise reflects the size-limited band gap of {cite:t}`mpcarb-Jones2012c`
(Sect. 2.3, App. B): a nanoparticle's aromatic clusters cannot exceed the particle
diameter, so its effective gap cannot fall below $E_{\rm lim}(a)$. Between $1$ and
$10\,\mathrm{nm}$, the low-$E_g$ columns match the bulk ($100\,\mathrm{nm}$) table at a
single effective gap to an RMS of $0.01\text{–}0.03$ in $\ln k$ in the far-IR at
$1\,\mathrm{nm}$ and $0.02$ at $3\,\mathrm{nm}$ (for example, an $E_g = 0.5\,\mathrm{eV}$
grain at $1\,\mathrm{nm}$ matches bulk at $0.76\,\mathrm{eV}$, close to the
$0.74\,\mathrm{eV}$ found for $E_g = 0.1\,\mathrm{eV}$). Below $\sim 0.5\,\mathrm{nm}$,
surface $\mathrm{CH}_n$ groups dominate and no bulk gap reproduces the tables.

Accordingly, `jones2012_optics.refractive_index` (default `size_interp="effective_gap"`)
decomposes the complex refractive index $m(a, E_g)$ into a bulk-gap baseline plus a
smooth remainder $R(a)$:

$$
E_{\rm eff}(a, E_g) = \max\!\left(E_g,\,E_{\rm lim}(a)\right), \qquad
m(a, E_g) = m_{\rm bulk}\!\left(E_{\rm eff}\right) + R(a),
$$ (eq-mpcarb-eeff)

where $R = m_{\rm table} - m_{\rm bulk}(E_{\rm eff})$ is evaluated at the tabulated radii
and interpolated linearly in $\ln a$ (for $n$ and $\ln k$). The decomposition reproduces
the tables identically at every tabulated radius, reduces to plain $\ln a$ interpolation
wherever $E_g > E_{\rm lim}(a)$ (including a-C:H at all radii), and falls back to plain
$\ln a$ interpolation below $1\,\mathrm{nm}$. CALIMA parameterises the limiting gap
(`size_limited_gap`) as

$$
E_{\rm lim}(a) = 0.75\,\mathrm{eV}\left(\frac{1\,\mathrm{nm}}{a}\right)^{1.06}.
$$ (eq-mpcarb-elim)

With Eqs. {eq}`eq-mpcarb-eeff`–{eq}`eq-mpcarb-elim`, a-C tracks THEMIS to within
$0.95\text{–}1.18$ in every band from $1$ to $7\,\mathrm{nm}$ ({numref}`tbl-mpcarb-themis-ratio`),
with the residual set by THEMIS's own band revisions. While the default `aromatic`
carrier continues to use `Q_CM20` below $20\,\mathrm{nm}$, Eq. {eq}`eq-mpcarb-elim` is
essential for intermediate band gaps ($0.1 < E_g < 2.5\,\mathrm{eV}$) that THEMIS does
not tabulate.

:::{admonition} Choice: Power-law $E_{\rm lim}(a)$ vs. Jones (2012) empirical formula
:class: calima-choice

Eq. {eq}`eq-mpcarb-elim` is fitted to the effective gaps that make the a-C far-IR match
DustEM's continuous-in-radius `Q_CM20` reference across $1\text{–}5\,\mathrm{nm}$
($\pm 7\%$ scatter), and simultaneously matches the table-derived best-fit gaps at
$1\,\mathrm{nm}$ ($0.74\,\mathrm{eV}$) and $3\,\mathrm{nm}$ ($0.24\,\mathrm{eV}$).
{cite:t}`mpcarb-Jones2012c`'s empirical expression $E_{\rm lim} = (1\,\mathrm{nm}/a) - 0.2\,\mathrm{eV}$
yields $0.80$ and $0.13\,\mathrm{eV}$ at those radii and overpredicts the $2\,\mathrm{nm}$
far-IR opacity by $1.8\times$ relative to `Q_CM20`.
:::

### Surface hydrogen of a finite particle

A finite nanoparticle's total hydrogen combines its bulk fraction $X_{\rm H}$ with the
H atoms passivating its surface carbon ({cite:t}`mpcarb-Jones2012c`, App. A, Eqs.
A.1–A.13). Taking a monatomic surface layer of mean atomic radius $r_{\rm atom}$ and mean
atomic weight $\bar{A}$, the surface atom fraction $F_s(a)$ is

$$
r_{\rm atom} = \left(\frac{3\bar{A}}{4\pi\rho N_A}\right)^{1/3}, \qquad
\bar{A} = 12 - 11 X_{\rm H}, \qquad
F_s(a) = 1 - \left(1 - \frac{2 r_{\rm atom}}{a}\right)^3,
$$ (eq-mpcarb-surface)

where $N_A$ is Avogadro's number. Each surface carbon carries $m_{\rm C,coord}/2$ extra
hydrogen atoms, with $m_{\rm C,coord}$ the mean carbon coordination of the defected-graphite
(DG) or extended random covalent network (eRCN) composition ({cite:t}`mpcarb-Jones2012a`).
The total atomic H/C ratio returned by `h_per_carbon(a, E_g)` is

$$
\frac{\mathrm{H}}{\mathrm{C}}(a, E_g) = \frac{X_{\rm H} + X_{{\rm H}s}(a)}{1 - X_{\rm H}},
$$ (eq-mpcarb-hc)

where $X_{{\rm H}s}(a)$ is the surface-passivating hydrogen fraction proportional to
$F_s(a)$. For $E_g = 0.1\,\mathrm{eV}$, Eq. {eq}`eq-mpcarb-hc` gives $\mathrm{H/C} = 1.5$
at $a = 0.4\,\mathrm{nm}$ and $0.86$ at $1.2\,\mathrm{nm}$ (matching $\approx 1.4$ and
$0.8$ quoted by {cite:t}`mpcarb-JonesYsard2025`); for H-rich grains, the surface share
drops to $3\text{–}6\%$ by $30\,\mathrm{nm}$.

`e_gap_of_h_per_carbon(a, h_per_c)` inverts Eq. {eq}`eq-mpcarb-hc` at fixed radius to map
a tracked grain H/C ratio ({doc}`grain-hydrogen`) onto its bulk band gap. Within each
network, $\mathrm{H/C}$ rises monotonically with $E_g$; below $\sim 1.5\,\mathrm{nm}$,
the eRCN branch starts up to $2\%$ below the upper end of the DG branch because the $sp^3$
fraction jumps across the network transition, so CALIMA follows the DG branch to its end.

### Per-bin tables for PAH-sized carriers

On the four PAH-size carbon bins ($N_{\rm C} = 20\text{–}400$),
`diagnostics/gsd/check_carbon_carriers.py` constructs per-bin opacity tables
$\kappa(\lambda, s)$ using `pycalima.gsd.optics` (128 radius nodes per bin, $s$-grids
adaptively refined to relative tolerance $3\times 10^{-3}$; see
{doc}`/physics/gsd/materials-and-optics`). Convergence requires $17\text{–}25$ $s$-points
per bin for the `aromatic` carrier and $11\text{–}12$ for `aliphatic`.
{numref}`tbl-mpcarb-pah-ratio` contrasts the two carriers at $s = 0.5$: aliphatic a-C:H
lacks the $2175\,\text{Å}$ UV bump and the $6.2/11.3\,\mu\mathrm{m}$ aromatic bands, has
weak visible absorption, and shows a strong $3.4\,\mu\mathrm{m}$ aliphatic C–H stretch
($10\times$ stronger per unit radius at $0.33\,\mathrm{nm}$ than at $3\,\mathrm{nm}$ due
to H-passivated surfaces).

:::{table} Opacity ratio $\kappa_{\rm aliphatic} / \kappa_{\rm aromatic}$ per gram of carbon at $s = 0.5$ on the lowest and highest PAH-size bins ($N_{\rm C} = 20\text{–}400$).
:name: tbl-mpcarb-pah-ratio

| Bin ($N_{\rm C}$) | $0.1\,\mu\mathrm{m}$ | $2175\,\text{Å}$ | $0.55\,\mu\mathrm{m}$ | $3.4\,\mu\mathrm{m}$ | $6.2\,\mu\mathrm{m}$ | $11.3\,\mu\mathrm{m}$ | $100\,\mu\mathrm{m}$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| $20\text{–}42$ | $1.68$ | $0.33$ | $0.50$ | $24$ | $0.16$ | $0.023$ | $0.41$ |
| $189\text{–}400$ | $1.69$ | $0.39$ | $0.053$ | $2.4$ | $0.064$ | $0.036$ | $0.060$ |

:::

### Tables for tracked hydrogen (rung M1)

In CALIMA's tracked-hydrogen rung M1 ({doc}`grain-hydrogen`,
{doc}`/physics/gsd/growth-and-composition`), the covalent carbon bins from
$N_{\rm C,max} = 400$ ($1.06\,\mathrm{nm}$) to $a_{\rm H,max} = 53\,\mathrm{nm}$ store
$M_{\rm H}$ alongside $M_{\rm C}$, making bin opacities functions of both the in-bin
mean-mass state $s$ and the hydrogenation state. `gsd.carbon.HydrogenatedCarbon`
evaluates each grain's optics at a bulk band gap $E_g$ using {cite:t}`mpcarb-Jones2012c`
constants and Eq. {eq}`eq-mpcarb-eeff` (with radius set by carbon, bulk H, and
Eq. {eq}`eq-mpcarb-rho`; surface H adds mass but no volume).
`gsd.optics.adaptive_kappa_tables_x` builds $\kappa(\lambda, s, E_g)$ per gram of carbon
by refining both axes until bilinear interpolation in $\ln \kappa$ meets the tolerance at
every wavelength (`diagnostics/gsd/check_hydrogenated_tables.py`).

**Tabulating in $E_g$ rather than $\mathrm{H/C}$.** RAMSES converts a bin's
$M_{\rm H}/M_{\rm C}$ into a shared bulk band gap $E_g$ using one monotonic 1-D lookup
table per bin (`bin_h_per_c`). Tabulating $\kappa$ directly against $\mathrm{H/C}$ is
inefficient: at a common $\mathrm{H/C}$, different in-bin radii reach their surface floor,
saturation limit, and tabulated $E_g$ knots at different $\mathrm{H/C}$ values, injecting
a kink per radius node and requiring $\sim 4\times$ more grid points on each axis
({numref}`tbl-mpcarb-axis-choice`).

:::{table} Adaptive grid sizes required to reach $3\times 10^{-3}$ relative tolerance on bin 5 ($2.8\text{–}7.5\,\mathrm{nm}$, 32 radius nodes) for three candidate composition axes.
:name: tbl-mpcarb-axis-choice

| Composition axis | $s$ points | Composition points |
|---|---:|---:|
| Tracked $\mathrm{H/C}$ | $76\text{–}80$ | $190\text{–}216$ |
| Hydrogenation fraction (floor to saturation per grain) | $37$ | $108\text{–}120$ |
| Bulk band gap $E_g$ (seeded from {cite:t}`mpcarb-Jones2012c` columns) | $37$ | $39$ |

:::

The tables retain all 241 wavelengths of the RAMSES optics grid so RAMSES can average
them over arbitrary photon-group layouts at start-up (refining on group and Planck means
alone via `--refine groups` requires no fewer $E_g$ points). {numref}`tbl-mpcarb-m1-tables`
summarises the production table sizes at 128 nodes per bin and $3\times 10^{-3}$ tolerance
($7.4\,\mathrm{min}$ on one CPU core). The double-precision per-wavelength tables can be
freed after start-up group averaging, leaving $1.4\,\mathrm{MB}$ in memory for the four
tracked-H bins.

:::{table} Production rung-M1 opacity table sizes (128 radius nodes per bin, relative tolerance $3\times 10^{-3}$, 241 wavelengths).
:name: tbl-mpcarb-m1-tables

| Bin | Radius range $a$ [$\mathrm{nm}$] | $s$ points | $E_g$ points | 8-group table | Per-wavelength table |
|---:|---|---:|---:|---:|---:|
| 4 | $1.06\text{–}2.82$ | $65$ | $47$ | $573\,\mathrm{kB}$ | $16.9\,\mathrm{MB}$ |
| 5 | $2.82\text{–}7.50$ | $38$ | $39$ | $278\,\mathrm{kB}$ | $8.2\,\mathrm{MB}$ |
| 6 | $7.50\text{–}20.0$ | $34$ | $41$ | $261\,\mathrm{kB}$ | $7.7\,\mathrm{MB}$ |
| 7 | $20.0\text{–}53.1$ | $36$ | $48$ | $324\,\mathrm{kB}$ | $9.5\,\mathrm{MB}$ |

:::

Hydrogenation strongly reshapes the bin opacities: moving from $E_g = 0.1$ to
$2.5\,\mathrm{eV}$ lowers the $100\,\mu\mathrm{m}$ far-IR opacity by $\sim 4000\times$,
lowers the visible opacity by $\sim 40\times$, and raises the $0.1\,\mu\mathrm{m}$ far-UV
opacity by $\sim 2\times$. At saturation ($E_g = 2.5\,\mathrm{eV}$), the rung-M1 tables
match `aliphatic` to $0.1\%$. At the a-C floor ($E_g = 0.1\,\mathrm{eV}$), they match
`aromatic` to $1\%$ in bin 6, differ by factors $0.83\text{–}1.49$ in bins 4–5 (from
THEMIS's band revisions in `Q_CM20`, strongest at $11.3\,\mu\mathrm{m}$), and differ by
$0.91\text{–}1.21$ in bin 7 (where `aromatic` is core–mantle while rung M1 is homogeneous).

## Coated-sphere Mie for large grains

Above $20\,\mathrm{nm}$, THEMIS CM20 grains consist of an a-C:H core ($E_g = 2.5\,\mathrm{eV}$)
inside a $20\,\mathrm{nm}$ a-C mantle ($E_g = 0.1\,\mathrm{eV}$; {cite:t}`mpcarb-Jones2013`).
`themis_optics.mie_efficiencies` computes their cross sections using a coated-sphere Mie
solver (`pycalima.models.tools.coated_mie`) fed with the {cite:t}`mpcarb-Jones2012c`
$100\,\mathrm{nm}$ (bulk) $n, k$ for both layers, and {cite:t}`mpcarb-Henke1993`
volume-weighted refractive indices below $0.02\,\mu\mathrm{m}$.

:::{admonition} Why CALIMA uses Yang (2003) instead of Bohren & Huffman's BHCOAT
:class: calima-extra

`pycalima.models.tools.coated_mie` implements {cite:t}`mpcarb-Yang2003`'s multilayer
recursion, formulated exclusively in terms of logarithmic derivatives and ratios of
Riccati–Bessel functions. {cite:t}`mpcarb-BohrenHuffman1983`'s `BHCOAT` recurs the
Riccati–Neumann functions upward, which overflows for $1\,\mu\mathrm{m}$ carbon grains in
the far-UV ($|\mathrm{Im}\,m|\,x \gtrsim 50$), returning `NaN` or unphysical $Q_{\rm sca}$
values many times the geometric limit—matching the corrupted region of DustEM's
`Q_CM20.DAT` table.
:::

Across $30\text{–}300\,\mathrm{nm}$, the recomputed coated spheres reproduce `Q_CM20` to
$0.1\%$ median accuracy in the continuum ($Q_{\rm sca}$ within $1.6\%$ everywhere); only
the $6.9$ and $7.7\,\mu\mathrm{m}$ C–H bending bands differ by $7\text{–}12\%$ due to
{cite:t}`mpcarb-Jones2013` (App. C) band adjustments. Above $\sim 0.5\,\mu\mathrm{m}$,
the recomputation repairs the numerical breakdown of `Q_CM20.DAT`: at $1\text{–}5\,\mu\mathrm{m}$,
near-IR $Q_{\rm abs}$ drops to $0.4\text{–}0.65$ of the table's clamped $0.840$, and far-UV
$Q_{\rm sca}$ settles to $\sim 1.2$ instead of $12\text{–}41$.

## Heat capacity

CALIMA's default carbon heat capacity (`carbon_heat_capacity`, used by
`CarbonCarrier.heat_capacity` and by stochastic thermal-spike calculations on
{doc}`/physics/gsd/ice-and-stochastic-heating`) follows THEMIS's atom-summed recipe
({cite:t}`mpcarb-Jones2013`, App. B), retaining strictly harmonic vibrational modes so
that no atom exceeds the Dulong–Petit limit of $3 k_{\rm B}$ ({numref}`tbl-mpcarb-heat-modes`).

:::{table} Vibrational mode decomposition in CALIMA's harmonic carbon heat capacity (`carbon_heat_capacity`).
:name: tbl-mpcarb-heat-modes

| Atomic species | Vibrational modes | Source |
|---|---|---|
| $sp^2$ C | Graphite 2-D Debye spectra: $\Theta = 863\,\mathrm{K}$ (1 mode) and $2504\,\mathrm{K}$ (2 modes) | {cite:t}`mpcarb-DraineLi2001` Eq. 9, with $f_n$ normalised by $n$ (the printed $1/n$ fails to reach $3 k_{\rm B}$) |
| $sp^3$ C | Polyethylene skeleton: 2 Tarasov modes ($\Theta_1 = 519\,\mathrm{K}$, $\Theta_3 = 158\,\mathrm{K}$) + C–C stretch | {cite:t}`mpcarb-Wunderlich1995`; ATHAS ({cite:t}`mpcarb-Wunderlich1990`, Fig. 9) |
| H (on $sp^3$ C) | Half of polyethylene's six $\mathrm{CH}_2$ group vibrations | ATHAS ({cite:t}`mpcarb-Wunderlich1990`) |
| H (aromatic, optional) | C–H modes at $886, 1161, 3030\,\mathrm{cm}^{-1}$ | {cite:t}`mpcarb-DraineLi2001` |

:::

The hybridisation fractions follow from $X_{\rm H}$ ({eq}`eq-mpcarb-xh`) via
{cite:t}`mpcarb-Jones2012a` (Paper I):

$$
X_{sp^3} = \frac{X_{\rm H}}{2} \quad (0 \le X_{\rm H} \le 0.35), \qquad
\frac{X_{sp^3}}{X_{sp^2}} = \frac{8 X_{\rm H} - 3}{8 - 13 X_{\rm H}} \quad (0.38 \le X_{\rm H} \le 0.62),
$$ (eq-mpcarb-sp3)

where the first branch is the defected-graphite (DG) network and the second is the
extended random covalent network (eRCN), with all hydrogen bonded to $sp^3$ C.
Eq. {eq}`eq-mpcarb-sp3` gives $X_{sp^3} = 0.012$ for a-C ($E_g = 0.1\,\mathrm{eV}$) and
$0.33$ for a-C:H ($E_g = 2.5\,\mathrm{eV}$); band gaps falling in the $0.35 < X_{\rm H} < 0.38$
transition gap raise an error. A grain of $N$ atoms carries $3N - 6$ modes, and the CM20
core–mantle geometry above $20\,\mathrm{nm}$ is summed layer by layer (`heat_capacity_cm20`).

:::{admonition} Choice: Strictly harmonic heat capacity vs. DustEM's `C_CM20.DAT`
:class: calima-choice

Per atom of a-C ($\rho = 1.60\,\mathrm{g\,cm^{-3}}$), DustEM's `C_CM20.DAT` exceeds
CALIMA's harmonic model by $1.08\text{–}1.20\times$ at $300\text{–}1000\,\mathrm{K}$ and
$1.50\text{–}1.74\times$ at $5000\,\mathrm{K}$. `C_CM20.DAT` is reproduced to $1\text{–}4\%$
across $27\text{–}5000\,\mathrm{K}$ if the $sp^3$ contribution is replaced by
{cite:t}`mpcarb-GaurWunderlich1981`'s linear liquid-polyethylene fit,
$C_p = 0.04325\,T + 17.919\,\mathrm{J\,mol^{-1}\,K^{-1}}$ per $\mathrm{CH}_2$,
extrapolated far past its $600\,\mathrm{K}$ data range with $X_{sp^3} \approx 0.06$. At
$5000\,\mathrm{K}$ that extrapolation reaches $28 R$ per $\mathrm{CH}_2$ against $9 R$
for 9 harmonic modes, violating Dulong–Petit. CALIMA therefore defaults to the harmonic
model, while keeping DustEM's table available (`themis_optics.heat_capacity`,
`aromatic_dustem`) for benchmark reproductions.
:::

:::{admonition} Open question: Low-temperature ($< 30\,\mathrm{K}$) amorphous heat-capacity excess
:class: calima-open

Below $30\,\mathrm{K}$, `C_CM20.DAT` is $1.6\text{–}4.7\times$ higher than CALIMA's
harmonic model, and CALIMA's polyethylene terms fall to $0.27\text{–}0.53$ of measured
amorphous polyethylene at $10\text{–}20\,\mathrm{K}$ ({cite:t}`mpcarb-GaurWunderlich1981`).
Amorphous solids exhibit a genuine low-$T$ excess from two-level tunneling states, which
affects the peak temperatures and photo-fragmentation rates
($\propto \exp[-6.4\,\mathrm{eV}/(k_{\rm B} T)]$, {cite:t}`mpcarb-JonesYsard2025`) of the
smallest nanoparticles. CALIMA omits this excess until direct low-$T$ calorimetric
measurements of interstellar-analogue a-C(:H) become available.
:::

## Validation

Optical constants, coated-sphere Mie efficiencies, rung-M1 opacity tables, and harmonic
heat capacities are verified continuously by `tests/test_carbon_heat_capacity.py`,
`diagnostics/dust_radiation/check_jones2012_optics.py`,
`diagnostics/dust_radiation/check_cm20_heat_capacity.py`,
`diagnostics/gsd/check_carbon_carriers.py`, and
`diagnostics/gsd/check_hydrogenated_tables.py` ({numref}`tbl-mpcarb-validation`):

1. **DustEM `Q_CM20` and `C_CM20` failure-mode audit:** Recomputing large CM20 grains
   with {cite:t}`mpcarb-Yang2003` confirms two numerical defects in DustEM v4.3's shipped
   `Q_CM20.DAT`: for $a \gtrsim 0.9\,\mu\mathrm{m}$ below $0.1\,\mu\mathrm{m}$, $Q_{\rm sca}$
   diverges to $15\text{–}670$, and for $a \ge 0.45\,\mu\mathrm{m}$ over
   $0.04\text{–}2.95\,\mu\mathrm{m}$, $Q_{\rm abs}$ is flat-clamped at $0.840$ (affecting
   only the top bin of grids reaching $1\,\mu\mathrm{m}$; see {doc}`charging-cm20`).
   Separately, `C_CM20.DAT` exceeds the Dulong–Petit limit at high $T$ due to the
   extrapolated liquid-polyethylene term documented above.
2. **Coated-sphere Mie limits:** `coated_mie` reproduces `miepython` homogeneous spheres
   to $< 10^{-5}$ when core and mantle indices match and in the zero-mantle limit, and
   matches `Q_CM20` to $0.1\%$ median continuum accuracy across $30\text{–}300\,\mathrm{nm}$.
3. **Calorimetric and asymptotic heat-capacity checks:** Every vibrational term approaches
   $3 k_{\rm B}$ per mode as $T \to \infty$; the graphite component matches DustEM's
   `C_Gra.DAT` ({cite:t}`mpcarb-DraineLi2001`) to $4\%$; and the polyethylene terms match
   measured amorphous polyethylene $C_p$ ({cite:t}`mpcarb-GaurWunderlich1981`) to $2\%$
   at $100\,\mathrm{K}$ ($0.87\text{–}0.90$ at $50$ and $150\,\mathrm{K}$, dropping to
   $0.80$ near the $237\,\mathrm{K}$ glass transition).

:::{table} Summary of automated optical and calorimetric verification checks for CALIMA's carbon carriers.
:name: tbl-mpcarb-validation

| Check | Measured accuracy / behaviour | Reference / Scope |
|---|---|---|
| optEC(s)(a) vs. `Q_CM20` ($10\text{–}20\,\mathrm{nm}$) | $0.3\%$ continuum ($\le 8\%$ in bands) | {cite:t}`mpcarb-Jones2012c`, {cite:t}`mpcarb-Jones2013` |
| Effective-gap interpolation vs. `Q_CM20` ($1\text{–}7\,\mathrm{nm}$) | $0.95\text{–}1.18\times$ across all bands (vs. $2.8\times$ FIR error in plain $\ln a$) | {numref}`tbl-mpcarb-themis-ratio` |
| Coated-sphere Mie vs. `miepython` (homogeneous / bare core) | Relative error $< 10^{-5}$ | {cite:t}`mpcarb-Yang2003` recursion |
| Coated-sphere Mie vs. `Q_CM20` ($30\text{–}300\,\mathrm{nm}$) | $0.1\%$ median continuum ($Q_{\rm sca} \le 1.6\%$; $7\text{–}12\%$ at $6.9/7.7\,\mu\mathrm{m}$) | {cite:t}`mpcarb-Jones2013` App. C |
| Rung-M1 tables at saturation ($E_g = 2.5\,\mathrm{eV}$) | $0.1\%$ vs. `aliphatic` carrier | Bins 4–7 ({numref}`tbl-mpcarb-m1-tables`) |
| Graphite heat capacity vs. `C_Gra.DAT` | Within $4\%$ | {cite:t}`mpcarb-DraineLi2001` |
| Polyethylene heat capacity vs. laboratory amorphous PE | $2\%$ at $100\,\mathrm{K}$; $0.87\text{–}0.90\times$ at $50, 150\,\mathrm{K}$ | {cite:t}`mpcarb-GaurWunderlich1981` |

:::

## References

```{bibliography}
:filter: docname in docnames
:keyprefix: mpcarb-
:labelprefix: mpcarb-
```
