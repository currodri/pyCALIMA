(physics-radiation)=
# Radiation: grain optics and radiation fields

How CALIMA constructs the offline optical properties of each dust and PAH bin,
defines interstellar and stellar radiation fields, evaluates equilibrium dust
temperatures and thermal sublimation kinetics, and normalises the far-UV
Habing field $G_0$.

None of these exporters run inside the time-integration solver directly: they
write tabulated cross sections, opacities, and sublimation rates to
`model_data/[<model_name>/]optical_properties/` (and `dust_sublimation/`),
which RAMSES-CALIMA and the charging/heating exporters ({doc}`charging-heating`,
{doc}`charging-cm20`) read from disk. For the multi-material optics and
pseudo-bin closures used in the two-moment grain-size distribution framework,
see {doc}`/physics/gsd/materials-and-optics`; for molecule-resolved PAH
radiation fields and TD-DFT UV–X-ray cross sections, see
{doc}`/physics/pah-photophysics/absorption`; for size- and band-gap-dependent
`a-C(:H)` optics, see {doc}`carbon-optics`. Units are cgs unless stated
otherwise; grain sizes in the JSON configuration are in $\mu\mathrm{m}$,
whereas the distribution classes take $\mathrm{cm}$.

## Bins and size distributions

`models/grain_size_distribution.json` defines the grain bins. Each bin carries
an `id`, a `composition` (`graphite` or `silicate`), an `is_pah` flag, and an
integer `bin_rank` (`models/grain_size_config.py:171-184`). Two parameter sets,
`basic` and `shattering`, each hold one array per key indexed by bin: `a0`,
`amin`, `amax`, `sigma`, and `s` (`models/grain_size_config.py:207-218`).
Every exporter on this page reads `basic`, where $a_0$ (`a0`) is the
representative grain radius and $[a_{\rm min}, a_{\rm max}]$ (`[amin, amax]`)
is the bin radius range in $\mu\mathrm{m}$, $\sigma$ (`sigma`) is the
distribution width, and $s$ (`s`) is the bulk material density in
$\mathrm{g\,cm^{-3}}$ passed to `build_lognormal_distribution` as
`grain_density` (`models/grain_size_config.py:298-305`). The default
configuration defines two PAH bins, two graphite bins, and two silicate bins,
with $s = 2.0$, $2.2$, and $3.3\,\mathrm{g\,cm^{-3}}$, respectively.

The default bin size distribution is `LogNormal_Distribution`. For a bin of
dust mass density $\rho_d$ [$\mathrm{g\,cm^{-3}}$], the differential number
density per unit radius $a$ is

$$
\frac{\mathrm{d}n}{\mathrm{d}a} = \frac{C}{a^{4}}\exp\!\left[-\frac{\ln^{2}(a/a_0)}{2\sigma^{2}}\right],
\qquad a_{\rm min} \le a \le a_{\rm max},
$$ (eq-mprad-lognormal)

and zero outside $[a_{\rm min}, a_{\rm max}]$ (`models/grain_distributions.py:35-40`).
The normalisation constant is $C = \rho_d / S$, with

$$
S = \frac{4\pi s}{3}\int a^{-1}\exp\!\left[-\frac{\ln^{2}(a/a_0)}{2\sigma^{2}}\right]\,\mathrm{d}a,
$$ (eq-mprad-lognormal-norm)

evaluated with the trapezoidal rule on a 1000-point grid
(`models/grain_distributions.py:26`, `31-33`). By construction,
Eqs. {eq}`eq-mprad-lognormal`–{eq}`eq-mprad-lognormal-norm` satisfy
$\int m(a)\,(\mathrm{d}n/\mathrm{d}a)\,\mathrm{d}a = \rho_d$, where
$m(a) = \tfrac{4}{3}\pi s a^{3}$ is the mass of a spherical grain of radius $a$
and the representative grain mass is $m_0 = \tfrac{4}{3}\pi s a_0^{3}$
(`models/grain_distributions.py:29`).

The same module provides drop-in alternatives with the same five-argument
signature (where `sigma` changes meaning): `Flat_Distribution`,
`PowerLaw_Distribution` ($\mathrm{d}n/\mathrm{d}a \propto a^{-\alpha}$ with
$\alpha = \sigma$), power-law classes with dual, lower, or upper exponential
cutoffs, `Exponential_Distribution`, and `PowerLaw_ExpCutoff_Distribution`
(`models/grain_distributions.py:117-466`). These can be passed to the dust
optical exporter via `distribution_class` or `distribution_class_map`
(`models/dust_radiation/export_dust_optical_properties.py:54`).

:::{admonition} Caveat: Numerical quirks in `LogNormal_Distribution`
:class: calima-open

Three implementation quirks in `models/grain_distributions.py` affect
normalisations and legacy helper averages:

- **Grid lower edge:** The normalisation integral {eq}`eq-mprad-lognormal-norm`
  uses `np.logspace(np.log(amin), np.log10(amax), 1000)` (line 26), taking the
  natural logarithm on the lower bound rather than $\log_{10}$. Consequently,
  $S$ is integrated from $\sim 10^{-17}\,\mathrm{cm}$ instead of $a_{\rm min}$,
  while `n_density` truncates at $a_{\rm min}$. For the default bins, the mass
  actually inside $[a_{\rm min}, a_{\rm max}]$ is $0.9552\,\rho_d$ for
  `PAHBin_01` and within $0.5\%$ of $\rho_d$ for all other bins.
- **Logarithm base in helper averages:** `averaged_over`, `averaged_over_mass`,
  `averaged_over_column`, and `averaged_over_number` (lines 42–82) use
  $\log_{10}$ in the Gaussian exponent, whereas {eq}`eq-mprad-lognormal` uses
  $\ln$. None of these helper methods are called by the optical exporters on
  this page.
- **Exponent sign in `PowerLaw_ExpCutoff_Distribution.averaged_over_number`:**
  This helper weights by $X\,a^{+\alpha}$ instead of $X\,a^{-\alpha}$
  (line 463), tracked as a strict `xfail` in the test suite.
:::

## Dust bins: optical properties

### Two methods for $Q$

The dust exporter `export_dust_optical_properties` obtains the absorption
efficiency $Q_{\rm abs}(a,\lambda)$, scattering efficiency
$Q_{\rm sca}(a,\lambda)$, and scattering asymmetry parameter
$g(a,\lambda) = \langle\cos\theta\rangle$ by one of two methods:

- **`precomputed`** is the function default
  (`models/dust_radiation/export_dust_optical_properties.py:54`) and the path
  invoked by `calima-export` (`models/export_all_grain_data.py:655`). It reads
  the pre-tabulated efficiencies of {cite:t}`mprad-DraineLee1984` and
  {cite:t}`mprad-LaorDraine1993`: `Gra_81` for graphite and `suvSil_81` for
  smoothed-UV astronomical silicate
  (`models/dust_radiation/dust_oppacity.py:1780-1785`). Each table spans 81
  radii from $10^{-3}$ to $10\,\mu\mathrm{m}$ and 241 wavelengths from
  $10^{-3}$ to $10^{3}\,\mu\mathrm{m}$. The code interpolates $\log Q$ linearly
  in $\log\lambda$ (`dust_oppacity.py:1696-1699`), then linearly in $\log a$
  (`dust_oppacity.py:1740-1743`), while $g$ is interpolated linearly in
  $\lambda$ and $a$ with `np.interp` clamping outside the table bounds. Because
  the default silicate bin `DustBin_03` starts at
  $a_{\rm min} = 5\times 10^{-4}\,\mu\mathrm{m}$ (below the table floor of
  $10^{-3}\,\mu\mathrm{m}$), its smallest grains clamp to the
  $a = 10^{-3}\,\mu\mathrm{m}$ efficiencies.
- **`mie`** is the default when executing the exporter module directly
  (`export_dust_optical_properties.py:239`). It computes Mie efficiencies with
  `miepython` from the optical constants in `draine_lee_1984/eps_suvSil`,
  `callindex.out_CpaD03_0.01`, and `callindex.out_CpeD03_0.01`
  (`dust_oppacity.py:1858-1860`), using complex refractive index $m = n - ik$
  interpolated linearly in $\lambda$ (`models/tools/mie_theory.py:128-130`) and
  $Q_{\rm abs} = Q_{\rm ext} - Q_{\rm sca}$ (`mie_theory.py:185-186`).

For anisotropic graphite, the Mie path applies the standard $1/3\text{–}2/3$
orientation average ({eq}`eq-mprad-graphite-avg`,
`models/tools/mie_theory.py:201-203`):

$$
Q = \frac{1}{3} Q_{\parallel} + \frac{2}{3} Q_{\perp}, \qquad
g = \frac{\tfrac{1}{3} g_{\parallel} Q_{\mathrm{sca},\parallel} + \tfrac{2}{3} g_{\perp} Q_{\mathrm{sca},\perp}}{Q_{\rm sca}},
$$ (eq-mprad-graphite-avg)

where subscripts $\parallel$ and $\perp$ denote electric fields parallel and
perpendicular to the graphite $c$-axis. When $|m|x > 1000$, with size parameter
$x = 2\pi a / \lambda$, a large-grain approximation replaces the full Mie
series (`mie_theory.py:136-182`). Although a {cite:t}`mprad-Henke1993` X-ray
extension exists in `mie_theory.py`, it is never triggered in this exporter
because `suvSil` and `graphite` are absent from `DUST_METADATA`
(`mie_theory.py:119-126`) and the tabulated constants already reach the
$10^{-3}\,\mu\mathrm{m}$ lower edge of the output grid.

### Averaging over a bin

Both methods integrate over each bin's size distribution on 30 log-spaced radii
between $a_{\rm min}$ and $a_{\rm max}$ (`dust_oppacity.py:1812`), weighted by
{eq}`eq-mprad-lognormal` evaluated at $\rho_d = 1\,\mathrm{g\,cm^{-3}}$
(`dust_oppacity.py:1814-1816`). This yields the bin-averaged mass opacity in
$\mathrm{cm^{2}\,g^{-1}}$:

$$
\mathcal{C}_x(\lambda) = \int_{a_{\rm min}}^{a_{\rm max}}
\left.\frac{\mathrm{d}n}{\mathrm{d}a}\right|_{\rho_d=1}\pi a^{2}\,Q_x(a,\lambda)\,\mathrm{d}a,
\qquad
Q_{\rm rp} = Q_{\rm abs} + (1 - g)\,Q_{\rm sca},
$$ (eq-mprad-bin-opacity)

where $x \in \{\mathrm{abs}, \mathrm{sca}, \mathrm{rp}\}$ denotes absorption,
scattering, or radiation pressure (`dust_oppacity.py:1746-1754` for
`precomputed`, and `1929-1937` for `mie`).

### Average over the Mathis ISRF

Each optical table also stores a single-number average of $\mathcal{C}_x$ over
the {cite:t}`mprad-Mathis1983` interstellar radiation field (ISRF) across
$0.1 \le E \le 13.6\,\mathrm{eV}$:

$$
\langle \mathcal{C}_x \rangle = \frac{\int_{0.1\,\mathrm{eV}}^{13.6\,\mathrm{eV}} \mathcal{C}_x(E)\,u_E\,\mathrm{d}E}{\int_{0.1\,\mathrm{eV}}^{13.6\,\mathrm{eV}} u_E\,\mathrm{d}E},
\qquad E\,[\mathrm{eV}] = \frac{1.239841984 \times 10^{-4}}{\lambda\,[\mathrm{cm}]},
$$ (eq-mprad-isrf-avg)

where $u_E$ [$\mathrm{erg\,cm^{-3}\,eV^{-1}}$] is the radiation energy density
per unit photon energy returned by `Mathis83_radiation_field`
(`dust_oppacity.py:344`, `361-369`).

### Output files

{numref}`tbl-mprad-dust-outputs` summarises the files generated by the dust
optical exporter.

:::{table} Output files written by `export_dust_optical_properties` to `model_data/[<model_name>/]optical_properties/`.
:name: tbl-mprad-dust-outputs

| File | Content | Code reference |
|---|---|---|
| `averaged_cross_section_<bin_id>.txt` | Header; `NWAV = 241`; one line of ISRF averages ({eq}`eq-mprad-isrf-avg`); 241 rows of `lambda[Å] C_abs C_sca C_rp` log-spaced over $10^{-3}\text{–}10^{3}\,\mu\mathrm{m}$ in $\mathrm{cm^2\,g^{-1}}$ | `export_dust_optical_properties.py:123`, `:159`, `:174-196` |
| `averaged_cross_section_<bin_id>_quicklook.png` | Diagnostic plot of $\mathcal{C}_{\rm abs}$, $\mathcal{C}_{\rm sca}$, and $\mathcal{C}_{\rm ext}$ | `export_dust_optical_properties.py:198` |
| `Im_n_<bin_id>` (silicate); `Im_n_<bin_id>_pe`, `Im_n_<bin_id>_pa` (graphite) | $\mathrm{Im}(n)$ versus $\lambda$ [$\text{Å}$], resampled log-uniformly onto the source's own range and point count from `eps_suvSil` and `callindex.out_Cp{e,a}D03_0.10` | `dust_oppacity.py:149-208` |

:::

:::{admonition} Choice: Optical-constant radii and header labels in dust opacity tables
:class: calima-choice

The ISRF-average header line is labelled `ISRF_AVG_CROSS_SECTIONS_CM2`
(`export_dust_optical_properties.py:187`), although for dust bins both the
spectral columns and the ISRF averages are mass opacities in
$\mathrm{cm^2\,g^{-1}}$ ({eq}`eq-mprad-bin-opacity`–{eq}`eq-mprad-isrf-avg`).
In addition, the `mie` path reads the $a = 0.01\,\mu\mathrm{m}$ graphite
optical constants (`_0.01`), whereas the $\mathrm{Im}(n)$ tables used for
photoemission attenuation lengths ({doc}`charging-heating`) are built from the
$a = 0.10\,\mu\mathrm{m}$ files (`_0.10`).
:::

## PAH bins: optical properties

The legacy PAH optical exporter `export_pah_optical_properties` reads the
{cite:t}`mprad-LiDraine2001` efficiency tables `PAHneu_30` (neutral) and
`PAHion_30` (ionised) (`models/PAH_radiation/pah_oppacity.py:176-180`), each
tabulated at 30 radii ($3.548\times 10^{-4}\text{–}10^{-2}\,\mu\mathrm{m}$) and
1201 wavelengths. $Q_{\rm abs}$ and $Q_{\rm sca}$ are interpolated log–log in
$\lambda$ and then in $a$, falling back to linear interpolation wherever a
column contains non-positive values (`pah_oppacity.py:233-272`). For
molecule-resolved TD-DFT PAH photoabsorption cross sections in
`pycalima.pahchem`, see {doc}`/physics/pah-photophysics/absorption`.

Unlike the dust bins, a PAH bin is evaluated at its single representative
radius $a_0$ with no size average, giving a per-grain cross section in
$\mathrm{cm^2}$ (`pah_oppacity.py:275-290`):

$$
C_x(\lambda) = \pi a_0^{2}\,Q_x(a_0,\lambda), \qquad
Q_{\rm rp} = Q_{\rm abs} + (1 - g)\,Q_{\rm sca}.
$$ (eq-mprad-pah-csec)

The output shares the filename stem `averaged_cross_section_<bin_id>.txt` and
uses 300 log-spaced wavelengths over $3\times 10^{-3}\text{–}10^{3}\,\mu\mathrm{m}$
(`pah_oppacity.py:352`). Each row stores
`lambda C_abs C_sca C_rp | lambda C_abs C_sca C_rp` (neutral on the left,
ionised on the right), preceded by two header lines holding the
{cite:t}`mprad-Mathis1983` ISRF averages for neutral and ionised PAHs
(`pah_oppacity.py:383-425`).

:::{admonition} Choice: Per-grain vs. per-gram cross-section normalisation
:class: calima-choice

PAH and dust optical tables share the `averaged_cross_section_<bin_id>.txt`
filename stem and header prefix, but carry different normalisations: PAH tables
store $\mathrm{cm^2}$ per grain evaluated at $a_0$ ({eq}`eq-mprad-pah-csec`),
whereas dust tables store $\mathrm{cm^2\,g^{-1}}$ averaged over the bin size
distribution ({eq}`eq-mprad-bin-opacity`).
:::

## Radiation fields

### Analytic fields

`models/tools/radiation_fields.py` implements two analytic ISRF prescriptions.

The {cite:t}`mprad-Draine1978` far-UV field returns photon flux per unit
wavelength $I_\lambda$ [$\mathrm{photons\,cm^{-2}\,s^{-1}\,nm^{-1}}$] as a
function of wavelength $\lambda$ in $\mathrm{nm}$ (`radiation_fields.py:12`):

$$
I_\lambda = 3.2028\times 10^{13}\,\lambda^{-3} - 5.1542\times 10^{15}\,\lambda^{-4} + 2.0546\times 10^{17}\,\lambda^{-5}.
$$ (eq-mprad-draine78)

The {cite:t}`mprad-Mathis1983` solar-neighbourhood ISRF returns the radiation
energy density $u_E$ [$\mathrm{erg\,cm^{-3}\,eV^{-1}}$] as a function of photon
energy $E$ in $\mathrm{eV}$ and frequency $\nu = E / h$ (`radiation_fields.py:64-83`):

$$
u_E = \frac{\mathrm{d}\nu}{\mathrm{d}E} \times
\begin{cases}
3.328\times 10^{-9}\,E^{-4.4172}/\nu, & 11.2 < E \le 13.6\,\mathrm{eV}, \\
8.463\times 10^{-13}\,E^{-1}/\nu, & 9.26 < E \le 11.2\,\mathrm{eV}, \\
2.055\times 10^{-14}\,E^{0.6678}/\nu, & 5.04 < E \le 9.26\,\mathrm{eV}, \\
\dfrac{4\pi}{c}\left[10^{-14}B_\nu(7500\,\mathrm{K}) + 1.65\times 10^{-13}B_\nu(4000\,\mathrm{K}) + 4\times 10^{-13}B_\nu(3000\,\mathrm{K})\right], & E \le 5.04\,\mathrm{eV},
\end{cases}
$$ (eq-mprad-mathis83)

with $u_E = 0$ for $E > 13.6\,\mathrm{eV}$, where $B_\nu(T)$ is the Planck
specific intensity and $c$ is the speed of light. Notice that the $4000\,\mathrm{K}$
dilution factor in {eq}`eq-mprad-mathis83` is $1.65\times 10^{-13}$ (Paper I
value), whereas `pycalima.pahchem.fields` and DustEM use $1.00\times 10^{-13}$
(see {doc}`/physics/pah-photophysics/absorption` and {doc}`charging-cm20`).

### Named fields

The grain-charging and photoelectric-heating exporters ({doc}`charging-heating`)
select a radiation field by name through `get_radiation_field`
(`models/dust_charge/dust_photoelectric_heating.py:1575`), truncating every
spectrum to $0.1 \le E \le 13.6\,\mathrm{eV}$ (`1751-1760`).
{numref}`tbl-mprad-named-fields` lists all supported field names.

:::{table} Named radiation fields supported by `get_radiation_field` in `models/dust_charge/dust_photoelectric_heating.py`.
:name: tbl-mprad-named-fields

| Name | Definition | Code reference |
|---|---|---|
| `Draine` | {cite:t}`mprad-Draine1978` formula ({eq}`eq-mprad-draine78`) on the `draine1978.dat` wavelengths; returns `[E, λ, I_E]` | `dust_photoelectric_heating.py:1595-1604` |
| `Habing` | The `Draine` field divided by $1.7$, corresponding to {cite:t}`mprad-Habing1968` | `dust_photoelectric_heating.py:1605-1614` |
| `Mathis` | `Mathis83_radiation_field` ({eq}`eq-mprad-mathis83`) converted to $I_\lambda$ [$\mathrm{erg\,cm^{-2}\,s^{-1}\,nm^{-1}\,sr^{-1}}$] via $I_\nu = c\,u_\nu / (4\pi)$; returns `[λ, I_λ]` | `dust_photoelectric_heating.py:1615-1650` |
| `BB<T>`, `O6V`, `B0V`, `A0`, `HD200775` | Stellar blackbody/template spectra diluted by $(r_\star/d)^2$ | `dust_photoelectric_heating.py:1656-1708` |
| `BPASS_veryyoung_lowz`, `BPASS_young_midz`, `BPASS_old_highz` | BPASS v2.2.1 SEDs read from `$CALIMA_SED_DIR` at $(10\,\mathrm{Myr}, Z=0.0002)$, $(0.1\,\mathrm{Gyr}, Z=0.01)$, or $(1\,\mathrm{Gyr}, Z=0.02)$ | `dust_photoelectric_heating.py:1709-1747`, `:47-71` |

:::

For BPASS SEDs, `$CALIMA_SED_DIR` must point to a valid directory (raising
`RuntimeError` if unset and `FileNotFoundError` if missing,
`dust_photoelectric_heating.py:57-70`). The default `export_parameters` select
`Mathis` for the legacy PAH photoelectric export
(`models/grain_size_distribution.json:154`).

### What $G_0$ means

Across the offline modules in `pycalima.models`, $G_0$ is not normalised to a
single universal convention ({numref}`tbl-mprad-g0-defs`). By contrast,
`pycalima.pahchem` enforces a single $6\text{–}13.6\,\mathrm{eV}$ Habing
normalisation everywhere ({doc}`/physics/pah-photophysics/absorption`).

:::{table} Definitions of the far-UV field strength parameter $G_0$ across `pycalima.models` modules.
:name: tbl-mprad-g0-defs

| Module / table | Definition of $G_0$ | Code reference |
|---|---|---|
| Full-spectrum dust charging (`dust_charging`) | Pure multiplier of the chosen base spectrum, $J_\nu = G_0\,J_\nu^{\rm base}$ (no renormalisation) | `dust_photoelectric_heating.py:2294` |
| Uniform-ISRF charging tables (`WDB06isrf`) | Habing: {cite:t}`mprad-Mathis1983` field scaled to $1.6\times 10^{-3}\,\mathrm{erg\,cm^{-2}\,s^{-1}}$ in $6\text{–}13.6\,\mathrm{eV}$, times $G_0$ | `models/dust_charge/rt_group_charging.py:221-226` |
| `compute_G0_from_rad_field` | $\int_{6}^{13.6\,\mathrm{eV}} 4\pi I_E\,\mathrm{d}E \,/\, (1.68\times 10^{-3}\,\mathrm{erg\,cm^{-2}\,s^{-1}})$ | `models/dust_charge/dust_charging.py:1542`, `:1593`, `:1604` |
| Legacy PAH photoelectric heating | $\int_{5.17}^{13.6\,\mathrm{eV}} 2\pi I_E\,\mathrm{d}E \,/\, (1.68\times 10^{-6}\,\mathrm{W\,m^{-2}})$ | `models/PAH_charge/PAH_photoelectric_heating.py:881-882` |
| PAH temperature (`compute_base_g0`) | $c\int_{6}^{13.6\,\mathrm{eV}} u_E\,\mathrm{d}E \,/\, (1.6\times 10^{-3}\,\mathrm{erg\,cm^{-2}\,s^{-1}})$ | `models/PAH_photophysics/pah_temperature.py:103-111` |
| Dust sublimation | Pure multiplier of the full {cite:t}`mprad-Mathis1983` field | `models/dust_radiation/dust_sublimation.py:573-579` |

:::

Except in the uniform-ISRF charging tables, a table entry labelled "$G_0 = 1$"
therefore refers to the unscaled base spectrum rather than a fixed
$6\text{–}13.6\,\mathrm{eV}$ flux. Numerically, `compute_G0_from_rad_field`
yields $1.07$ for `Mathis`, while `compute_base_g0` yields $1.13$ for
`Mathis83_radiation_field`.

:::{admonition} Caveat: Known inconsistencies in `compute_G0_from_rad_field`
:class: calima-open

Two bugs exist in `compute_G0_from_rad_field`
(`models/dust_charge/dust_charging.py:1542-1607`):

- **Solid angle:** The comment at line 1592 refers to a hemisphere
  ($2\pi\,\mathrm{sr}$), whereas line 1593 multiplies by $4\pi$.
- **Energy-first fields:** For three-column fields, lines 1567–1573 integrate
  $I_E$ in file order without sorting and without a solid-angle factor. Because
  `Draine` and `Habing` store energy in descending order, their evaluated $G_0$
  values are negative ($-1.59$ and $-0.94$).

In addition, the docstring of `get_radiation_field` states that all fields
return three columns, whereas `Mathis`, the stellar spectra, and BPASS return
two columns.
:::

## Emission, temperature, and sublimation

For equilibrium dust temperatures $T_d$, `models/dust_radiation/dust_emission.py`
balances radiative absorption from an incident flux $F_\lambda$
[$\mathrm{erg\,s^{-1}\,cm^{-2}\,cm^{-1}}$] against thermal emission
(`dust_emission.py:646`, `675`):

$$
\int F_\lambda\,C_{\rm abs}(\lambda)\,\mathrm{d}\lambda = 4\pi \int C_{\rm abs}(\lambda)\,B_\lambda(T_d)\,\mathrm{d}\lambda,
$$ (eq-mprad-eqtemp)

where $B_\lambda(T_d)$ [$\mathrm{erg\,s^{-1}\,cm^{-2}\,cm^{-1}\,sr^{-1}}$] is
the Planck function (`dust_emission.py:600-612`). Equation {eq}`eq-mprad-eqtemp`
is solved by root bracketing on $T_d \in [2.7, 800]\,\mathrm{K}$
(`dust_emission.py:695-696`). For the coupled CMB + RT-group dust temperature
solver used in the two-moment GSD, see {doc}`/physics/gsd/materials-and-optics`.

The `dust_band_luminosities` export stage reads $\mathcal{C}_{\rm abs}$ from
`averaged_cross_section_<bin_id>.txt` and evaluates, for each of nine
Spitzer/MIPS and Herschel PACS/SPIRE passbands with filter response
$R(\lambda)$ (`models/dust_radiation/export_dust_band_luminosities.py:62-72`),
the filter-weighted mean (`dust_emission.py:2283-2288`):

$$
L_{\rm band}(T_d) = \frac{\int 4\pi\,\mathcal{C}_{\rm abs}(\lambda)\,B_\lambda(T_d)\,R(\lambda)\,\mathrm{d}\lambda}{\int R(\lambda)\,\mathrm{d}\lambda}.
$$ (eq-mprad-lband)

The exporter then divides {eq}`eq-mprad-lband` by $m_0 = \tfrac{4}{3}\pi s a_0^3$
(`export_dust_band_luminosities.py:105`, `134`) and writes
`band_luminosity_<bin_id>.txt` to `optical_properties/` on a 500-point
log-spaced grid of $T_d \in [1, 5000]\,\mathrm{K}$ (`81`, `124-141`), storing
$\log_{10} T_d$ and nine $\log_{10} L$ columns per row.

:::{admonition} Caveat: Band-luminosity normalisation and unit mismatch
:class: calima-open

The exported `band_luminosity_<bin_id>.txt` tables do not match the
$\mathrm{erg\,s^{-1}\,g^{-1}}$ units declared in their file header: because
$\mathcal{C}_{\rm abs}$ in {eq}`eq-mprad-lband` is already per gram of dust,
dividing by $m_0$ normalises by mass a second time, and dividing by
$\int R(\lambda)\,\mathrm{d}\lambda$ produces a mean spectral luminosity density
$L_\lambda$ (per unit wavelength) rather than a band-integrated power.
:::

The `dust_sublimation` export stage writes
`model_data/[<model_name>/]dust_sublimation/sublimation_rate_<bin_id>.dat`
following {cite:t}`mprad-GuhathakurtaDraine1989`, tabulating $T_d$ [$\mathrm{K}$]
and $\log_{10}(|\dot{a}|/a\,[\mathrm{s^{-1}}])$ on a $200\text{–}4000\,\mathrm{K}$
grid (`models/dust_radiation/dust_sublimation.py:1408-1519`). The exported
table depends on $T_d$ alone; the radiation field (`Mathis` scaled by $G_0$, or
`O6V`) enters only diagnostic plots. `dust_ratd.py` (radiative torque
disruption) is not wired into any export stage.

## Hot dust around an AGN

`models/dust_radiation/agn_hot_dust.py` provides the optically thin heating and
sublimation components for dust irradiated by a quasar accretion disk:

- **`skirtor_sed(lam_cm, L_bol)`** (`agn_hot_dust.py:57`): the SKIRTOR disk SED
  of {cite:t}`mprad-Stalevski2012` ($\lambda L_\lambda \propto \lambda^{1.2}$
  over $1\text{–}10\,\mathrm{nm}$, flat over $10\text{–}100\,\mathrm{nm}$,
  $\lambda^{-0.5}$ over $0.1\text{–}5\,\mu\mathrm{m}$, and $\lambda^{-3}$
  beyond), normalised to $L_{\rm bol}$ over $1\,\mathrm{nm}\text{–}1\,\mathrm{mm}$.
- **`disk_anisotropy(cos_theta, law)`** (`agn_hot_dust.py:69`): angular
  radiation pattern $f(\theta)$ with spherical mean $1$: `isotropic` ($1$),
  `cos` ($2|\cos\theta|$), or `skirtor`
  ($\tfrac{6}{7}|\cos\theta|(1 + 2|\cos\theta|)$).
- **`HotGrain(material, a_um)`** (`agn_hot_dust.py:90`): stores the
  {cite:t}`mprad-DraineLee1984` / {cite:t}`mprad-LaorDraine1993` absorption
  cross section of a single grain and tabulates its emitted power
  $4\pi\int C_{\rm abs} B_\lambda(T)\,\mathrm{d}\lambda$ over
  $3\text{–}5000\,\mathrm{K}$, turning {eq}`eq-mprad-eqtemp` into a fast table
  lookup that bypasses the $800\,\mathrm{K}$ bracket of `dust_emission.py`.
  `luminosity_density` returns the grain's emission
  $4\pi C_{\rm abs} B_\lambda(T)$.
- **`AGNIllumination(L_bol, law)`** (`agn_hot_dust.py:145`): computes the
  equilibrium grain temperature at $(r, \theta)$ and its inverse
  `radius_at_temperature`; without attenuation, absorbed power scales as
  $f(\theta)/r^2$, giving $R(T) \propto [f(\theta) L_{\rm bol}]^{1/2}$.

### Sublimation kinetics and SPHEREx photometry

Sublimation kinetics for 28 dust materials (graphite, amorphous carbon,
astronomical silicate, forsterite, enstatite, fayalite, ferrosilite, silica,
SiO, Fe, Si, Cr, FeS, Al$_2$O$_3$, spinel, perovskite, TiO$_2$, MgO, FeO,
Fe$_3$O$_4$, Fe$_2$O$_3$, SiC, TiC, NaCl, KCl, MnS, Na$_2$S, and water ice)
live in `models/dust_radiation/sublimation_kinetics.py`, loaded from
`data/external_data/sublimation_kinetics/sublimation_models.toml` (generated by
`make_sublimation_models.py` from `compilation.csv`, 107 literature rows, and
`COMPILATION_NOTES.md`). Each material specifies vapour-pressure fits,
evaporation coefficients $\alpha_c$ (temperature-dependent where measured, e.g.
Fe), vapour channels $c$ (e.g. C$_1$, C$_2$, C$_3$ for graphite), surface
energies $\sigma_{\rm surf}$, and congruency flags.
`get_sublimation_model(material, dataset)` returns the bulk Hertz–Knudsen
evaporation flux

$$
J(T) = \sum_c \frac{n_c\,\alpha_c\,P_c(T)}{\sqrt{2\pi m_c k_{\rm B} T}},
$$ (eq-mprad-subl-flux)

(or the {cite:t}`mprad-GuhathakurtaDraine1989` form), the condensation
coefficient, and the Kelvin small-grain curvature parameter
$\theta_{\rm K} = (32\pi/3)^{1/3}(m/\rho)^{2/3}\sigma_{\rm surf}/k_{\rm B}$,
where $n_c$, $P_c(T)$, and $m_c$ are the stoichiometric count, equilibrium
vapour pressure, and molecular mass of vapour channel $c$, and $k_{\rm B}$ is
Boltzmann's constant. The `fiducial` dataset is the default while `GD89` is
retained for graphite and silicate; incongruent materials (FeS, enstatite, SiC,
Fe oxides) carry a formal congruent row and a congruency flag.

Including gas-phase recondensation (`dust_sublimation.py:331-380`),
`saturated_key_density` computes the key-species density (C for graphite, Si
for silicate) where kinetic condensation balances {eq}`eq-mprad-subl-flux`—the
same flux balance used in the GSD accretion/sublimation exchange kernels
({doc}`/physics/gsd/growth-and-composition`,
{doc}`/physics/gsd/sputtering-and-sublimation`). `net_sublimation_timescale`
divides the vacuum lifetime by the undersaturation $1 - n_X / n_{\rm sat}$,
`sublimation_temperature(material, a_cm, t_exp_s, n_key, T_gas)` solves for the
survival temperature over exposure time $t_{\rm exp}$, and
`write_sublimation_rate_table` (`dust_sublimation.py:1465`) writes a
single-grain solver table without requiring a full grain-size configuration.

Finally, `models/tools/spherex.py` models the 102 SPHEREx photometric channels
(six bands of 17 channels spanning $0.75\text{–}5.0\,\mu\mathrm{m}$, with
resolving power $R = 35\text{–}41$ below $3.82\,\mu\mathrm{m}$ and
$110\text{–}130$ above) as log-spaced top-hats, with `spherex_photometry`
returning the photon-weighted mean $F_\lambda$ per channel. This approximates
the flight linear-variable-filter responses and is intended to be replaced once
the calibrated filter curves are released.

## Validation

Cross-checks of the offline optics, radiation fields, and equilibrium
temperature solvers verify numerical consistency across modules:

- **Equilibrium temperature agreement:** `HotGrain` in `agn_hot_dust.py` agrees
  with `dust_sublimation.compute_bin_temperature` to within $0.2\%$ across
  $3\text{–}5000\,\mathrm{K}$ while avoiding the $800\,\mathrm{K}$ bracket of
  `dust_emission.py`.
- **Bin mass closure:** Numerical integration of {eq}`eq-mprad-lognormal` over
  $[a_{\rm min}, a_{\rm max}]$ recovers $\rho_d$ to within $0.5\%$ for all dust
  bins and $0.9552\,\rho_d$ for `PAHBin_01` (due to the lower-bound log quirk
  noted above).
- **ISRF normalisation benchmarks:** Numerical evaluation of
  {eq}`eq-mprad-mathis83` gives $G_0 = 1.13$ in `compute_base_g0` and $1.07$ in
  `compute_G0_from_rad_field` (matching the $1.60$ vs.
  $1.68\times 10^{-3}\,\mathrm{erg\,cm^{-2}\,s^{-1}}$ denominator ratio).
- **Cross-pillar verification:** Full Mie/Maxwell–Garnett optics validation and
  $T_d$ convergence in the two-moment GSD are documented on
  {doc}`/physics/gsd/materials-and-optics`, while quadrature and $G_0$
  normalisation gates for `pycalima.pahchem.fields` are documented on
  {doc}`/physics/pah-photophysics/absorption` and
  {doc}`/physics/pah-photophysics/emission`.

## References

```{bibliography}
:filter: docname in docnames
:keyprefix: mprad-
:labelprefix: mprad-
```
