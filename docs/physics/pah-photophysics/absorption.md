(pah-photophysics-absorption)=
# Radiation fields and photoabsorption

The radiation fields CALIMA accepts (stellar templates, the interstellar radiation field,
power laws, arbitrary sums, and directional fields) and the UV–to–X-ray absorption cross
sections of each PAH size and charge state.

Every photon-driven rate in CALIMA is an integral of the local radiation field's
angle-integrated photon flux and the molecule's photoabsorption cross section. This page
defines the field normalisation, spectral shapes, directional-field invariance, the
default Octopus TD-DFT cross-section library (whose full reproducible settings and
model comparisons appear in {doc}`octopus-library`), the empirical neutral band-shift
calibration, sub-1 eV ion absorption, and extraction of recurrent-fluorescence levels.
What happens once a photon is absorbed (photoionisation versus vibrational heating) is
defined on {doc}`photoionisation`.

## Radiation fields

CALIMA represents every radiation field (`pycalima.pahchem.fields.RadiationField`) by
its **angle-integrated photon flux per unit photon energy**,
$F(E_{\rm ph})$ [$\mathrm{photons\,cm^{-2}\,s^{-1}\,eV^{-1}}$]. Every photophysical
interaction rate $r_{\rm proc}$ follows the integral:

$$
r_{\rm proc} = \int \sigma_{\rm proc}(E_{\rm ph})\,F(E_{\rm ph})\,{\rm d}E_{\rm ph} \qquad [\mathrm{s^{-1}}],
$$ (eq-abs-rate)

where $\sigma_{\rm proc}(E_{\rm ph})$ [$\mathrm{cm^2}$] is the process cross section (in
particular total photoabsorption $\sigma$ and photoionisation $Y_{\rm ion}\sigma$, with
dimensionless photoionisation yield $Y_{\rm ion}(E_{\rm ph})$ defined on
{doc}`photoionisation`). Combined with the non-ionising branching factor, the radiative
heating spectrum per unit photon energy is

$$
h_E(E_{\rm ph}) = \sigma(E_{\rm ph})\,\left[1 - Y_{\rm ion}(E_{\rm ph})\right]\,F(E_{\rm ph}) \qquad [\mathrm{s^{-1}\,eV^{-1}}],
$$ (eq-abs-heating)

which equals the per-wavenumber kernel $h(\tilde\nu) = h_{\rm P} c_0\,h_E(E_{\rm ph})$
[$\mathrm{s^{-1}\,cm}$] entering {eq}`eq-mc-master` on {doc}`molecules-cascade` via
$h_E\,{\rm d}E_{\rm ph} = h\,{\rm d}\tilde\nu$ (here $h_{\rm P}$ is Planck's constant and
$c_0$ is the speed of light).

### Directional and anisotropic fields ($< 4\pi\,\mathrm{sr}$)

With $e_{\rm erg} = 1.602176634\times 10^{-12}\,\mathrm{erg\,eV^{-1}}$ converting photon
energy $E_{\rm ph}$ from $\mathrm{eV}$ to $\mathrm{erg}$, `RadiationField` stores the
solid-angle integral over the illuminated field geometry $\Omega_{\rm field}$:

$$
F(E_{\rm ph}) = \int_{\Omega_{\rm field}} \frac{I_E(E_{\rm ph}, \hat{\boldsymbol{\Omega}})}{e_{\rm erg}\,E_{\rm ph}}\,{\rm d}\Omega = \frac{4\pi\,J_E(E_{\rm ph})}{e_{\rm erg}\,E_{\rm ph}} \qquad [\mathrm{photons\,cm^{-2}\,s^{-1}\,eV^{-1}}],
$$ (eq-abs-flux-angle)

where $I_E(E_{\rm ph}, \hat{\boldsymbol{\Omega}})$
[$\mathrm{erg\,cm^{-2}\,s^{-1}\,eV^{-1}\,sr^{-1}}$] is the specific intensity along
direction $\hat{\boldsymbol{\Omega}}$ and
$J_E = (4\pi)^{-1}\int_{4\pi} I_E\,{\rm d}\Omega$ is the mean intensity. Any beam or
one-sided field occupying $< 4\pi\,\mathrm{sr}$ enters CALIMA identically to an isotropic
field once its solid-angle-integrated flux $F(E_{\rm ph})$ is supplied—whether from a point
star at distance $d$, a one-sided PDR illuminated over $2\pi\,\mathrm{sr}$, or multigroup
radiative-transfer fluxes.

:::{admonition} Why directional $< 4\pi$ fields give exact photoabsorption rates
:class: calima-extra

Interstellar PAHs tumble rapidly relative to photon arrival times, so each molecule samples
an isotropic orientation distribution. Evaluating Eq. {eq}`eq-abs-rate` with the
orientation-averaged scalar cross section
$\sigma(E_{\rm ph}) = \frac{1}{3}\,\mathrm{Tr}\,\boldsymbol{\sigma}(E_{\rm ph})$
(computed in {doc}`octopus-library` from three orthogonal electric-field kicks) is
mathematically exact for any angular distribution of incident rays: every scalar
absorption, photoionisation, photoelectric heating, and photodissociation rate depends
strictly on $\int I_E\,{\rm d}\Omega$. Two inherently directional effects are **not**
modeled by `pycalima.pahchem`: polarized absorption of magnetically or radiatively aligned
PAHs (which depends on the full tensor $\boldsymbol{\sigma}$) and net photon momentum
transfer (radiation pressure $\propto \int \hat{\boldsymbol{\Omega}}\,I_E\,{\rm d}\Omega$).
:::

### The Habing $G_0$ normalisation

Unless unscaled, CALIMA normalises every field shape so that its far-UV energy flux
equals a specified Habing strength $G_0$:

$$
G_0 = \frac{e_{\rm erg}}{1.6\times 10^{-3}\,\mathrm{erg\,cm^{-2}\,s^{-1}}}\int_{6\,\mathrm{eV}}^{13.6\,\mathrm{eV}} E_{\rm ph}\,F(E_{\rm ph})\,{\rm d}E_{\rm ph}.
$$ (eq-abs-g0)

Fields with zero flux inside $6\text{–}13.6\,\mathrm{eV}$ (pure X-ray or extreme-UV
power laws with `field_e_min_ev > 13.6`) are normalised by their full-band energy flux in
the same $1.6\times 10^{-3}\,\mathrm{erg\,cm^{-2}\,s^{-1}}$ unit (`RadiationField.intensity`).

:::{admonition} Choice: Single $6\text{–}13.6\,\mathrm{eV}$ $G_0$ convention and MMP83 old-star dilution factors
:class: calima-choice

{cite:t}`abs-Habing1968`'s original integral ran from $5.17$ to $13.6\,\mathrm{eV}$
($912\text{–}2400\,\text{Å}$); CALIMA adopts the modern $6\text{–}13.6\,\mathrm{eV}$
band consistently across all PAH physics (while {cite:t}`abs-Peeters2024` quote an
equivalent monochromatic normalization at $1027/1040\,\text{Å}$, converted by
`fields.fnu_g0_ratio`). On this $6\text{–}13.6\,\mathrm{eV}$ convention, the unscaled
{cite:t}`abs-Draine1978` field has $G_0 = 1.675$ (vs. $1.62$ on $6.2\text{–}13.6\,\mathrm{eV}$
and $1.89$ on $5.17\text{–}13.6\,\mathrm{eV}$), and {cite:t}`abs-Mathis1983` has $G_0 = 1.13$.
Because photons in $5\text{–}6\,\mathrm{eV}$ drive $15\text{–}39\%$ of total
$>5\,\mathrm{eV}$ absorptions depending on spectral slope yet are excluded from Eq.
{eq}`eq-abs-g0`, total absorption at fixed $G_0$ varies by up to $1.4\times$ across
field shapes.

For the unscaled optical/NIR old-star component (added strictly below $5.0\,\mathrm{eV}$
in `fields.draine1978`, whereas `fields.mathis1983` and `fields.old_stars_flux` break at
$5.04\,\mathrm{eV}$), CALIMA uses {cite:t}`abs-Mathis1983` (§2.1) dilution factors
$W = (1.0\times 10^{-14},\ 1.00\times 10^{-13},\ 4.0\times 10^{-13})$ (matching
{cite:t}`abs-LiDraine2001`), whereas some older pyCALIMA utilities carry Paper I's
$W_2 = 1.65\times 10^{-13}$ (see {numref}`tbl-abs-old-stars`).
:::

### Spectral shapes and the photon grid

{numref}`tbl-abs-shapes` and {numref}`fig-abs-fields` summarise the spectral shapes
exposed by `pycalima.pahchem.fields`. Because {cite:t}`abs-Draine1978`'s analytic fit
covers only the far-UV (stated for $91.2\text{–}200\,\mathrm{nm}$, evaluated in CALIMA
down to $5.0\,\mathrm{eV}$), CALIMA appends the unscaled solar-circle old-star
field of {cite:t}`abs-Mathis1983` below $5.0\,\mathrm{eV}$ (when `Environment.teff_k` is
`None` and $G_0 > 0$; a zero-$G_0$ Draine cell drops old stars with a warning):

$$
u_E(E_{\rm ph}) = \frac{4\pi}{c_0}\sum_{m=1}^{3} W_m\,B_E(E_{\rm ph}, T_m) \qquad [\mathrm{erg\,cm^{-3}\,eV^{-1}}],
$$ (eq-abs-old-stars)

where $u_E = e_{\rm erg}\,E_{\rm ph}\,F / c_0$ is the radiation energy density, $B_E$ is
the Planck intensity per unit energy, and $(T_m, W_m)$ take the values in
{numref}`tbl-abs-old-stars` scaled by `Environment.optical_isrf` (default `1.0`).

:::{table} Radiation field shapes supported by `pycalima.pahchem.fields` and `Population`.
:name: tbl-abs-shapes

| Shape | Energy range | Definition | Typical role |
|---|---|---|---|
| Draine ({cite:t}`abs-Draine1978`) | $5.0\text{–}13.6\,\mathrm{eV}$ | Analytic far-UV fit (extended below $6.2$ to $5.0\,\mathrm{eV}$) | Pure far-UV ISRF shape |
| Draine $+$ old stars | $0.5\text{–}13.6\,\mathrm{eV}$ | Draine scaled to $G_0$ ($\ge 5\,\mathrm{eV}$) $+$ Eq. {eq}`eq-abs-old-stars` ($< 5.0\,\mathrm{eV}$) scaled by `optical_isrf` | Default ISRF when `Environment.teff_k` is `None` |
| Kurucz atmosphere | `field_e_min_ev` to `field_e_max_ev` | Bundled `kp00_<teff>` templates ($T_{\rm eff} = 10{,}000\text{–}40{,}000\,\mathrm{K}$) | Stellar / PDR fields (`15,000 K` default) |
| Power law | `field_e_min_ev` to `field_e_max_ev` | Specific flux $S_\nu \propto \nu^{-\alpha_{\rm PL}}$ ($F \propto E_{\rm ph}^{-(\alpha_{\rm PL}+1)}$) | AGN / hard EUV & X-ray spectra |
| Sum (`parts`) | Any union | Weighted linear superposition $\sum_k w_k F_k(E_{\rm ph})$ | Mixed far-UV $+$ X-ray fields |
| Cosmic-ray-induced UV | H$_2$ Werner/Lyman bands | Line spectrum generated by secondary electrons ({doc}`energetic-particles`) | Dense dark clouds |
| Mathis ({cite:t}`abs-Mathis1983`) | $0.5\text{–}13.6\,\mathrm{eV}$ | Solar-circle ISRF (`fields.mathis1983`, breaking at $5.04\,\mathrm{eV}$) | Literature benchmark reproductions |
| Blackbody | Any | Planck spectrum scaled to $G_0$ (`fields.blackbody`) | Cool-star & convergence tests |

:::

:::{table} Solar-circle old-star blackbody components of {cite:t}`abs-Mathis1983` (§2.1) evaluated below $5.0\,\mathrm{eV}$ in `fields.draine1978` and below $5.04\,\mathrm{eV}$ in `fields.mathis1983` (`MMP83_OLD_STARS`). Notice {cite:t}`abs-BrandtDraine2012` use $(7000, 4000, 3000\,\mathrm{K})$ with $W = (10^{-14}, 1.65\times 10^{-13}, 5\times 10^{-13})$.
:name: tbl-abs-old-stars

| Component $m$ | Temperature $T_m$ ($\mathrm{K}$) | Dilution factor $W_m$ |
|---:|---:|---:|
| 1 | 7,500 | $1.00 \times 10^{-14}$ |
| 2 | 4,000 | $1.00 \times 10^{-13}$ |
| 3 | 3,000 | $4.00 \times 10^{-13}$ |

:::

:::{figure} ../../_static/pah_photophysics/02-fields-absorption/fields.png
:name: fig-abs-fields
:width: 80%
:alt: Energy flux of the radiation field shapes against photon energy at G0 = 1.

Radiation field shapes normalised to $G_0 = 1$ ({eq}`eq-abs-g0`), shown as energy flux per
logarithmic photon-energy interval $e_{\rm erg}\,E_{\rm ph}^2 F(E_{\rm ph})$. The shaded
band marks the $6\text{–}13.6\,\mathrm{eV}$ Habing integration window; the Kurucz
$40{,}000\,\mathrm{K}$ spectrum is cut at $100\,\mathrm{eV}$, and the $\alpha_{\rm PL}=1.2$
power law starts at $1\,\mathrm{eV}$.
:::

**The photon grid and edge-cut rule.** The population model integrates Eq. {eq}`eq-abs-rate`
on a unified photon-energy grid from `0.5 eV` to `500 eV` (fine spacing across valence
energies up to $13.6\,\mathrm{eV}$, geometric spacing into EUV and soft X-rays; carbon
$1s$ K-shell absorption to $10\,\mathrm{keV}$ is integrated on its own dedicated grid
under `Params.kshell = "auger"`). To avoid spurious half-cell trapezoid leakage at
sharp band edges or between multigroup RT bins while keeping `0` interior flux between
discrete cosmic-ray H$_2$ lines exact, `RadiationField.flux_on` adjusts boundary weights
to match the exact sub-cell trapezoid integral (so rate integrals vary by $< 5\times 10^{-4}$
upon grid halving).

## The default photoabsorption cross section

CALIMA's default cross section (`Params.uv_cross_section = "octopus_library"`) interpolates
the 92-spectrum real-time TD-DFT library assembled with Octopus 16.4 (`pycalima.pahchem.uvlib`;
full inputs, molecule roster, and validation in {doc}`octopus-library`).

**The size and charge scaling rule.** For any PAH with $N_{\rm C}$ carbon atoms and
net charge $Z$, the total photoabsorption cross section $\sigma$ factorises into $N_{\rm C}$
times a per-carbon spectrum $\tilde{\sigma}$:

$$
\sigma(E_{\rm ph}, N_{\rm C}, Z) = N_{\rm C}\,\tilde{\sigma}(E_{\rm ph}; N_{\rm C}, Z) \qquad [\mathrm{cm^2}],
$$ (eq-abs-size-rule)

where $\tilde{\sigma}$ is interpolated linearly in $\ln N_{\rm C}$ between the two
bracketing anchor sizes $N_{\rm C} \in \{16, 24, 32, 42, 54, 96, 150, 216\}$ and clamped
to the nearest anchor outside $[16, 216]$ (the `"compact"` subset omits $\mathrm{C_{42}}$ and
interpolates it across $\mathrm{C_{32}}$ and $\mathrm{C_{54}}$). Charge states
$-1 \le Z \le +2$ use their own calculated spectra; states with $Z \ge +3$ inherit the
dication ($Z=+2$) cross section, whereas `uvlib.per_carbon` rejects dianions ($Z \le -2$)
with `ValueError`. For anions ($Z = -1$), total absorption above threshold never falls
below the prompt photodetachment cross section ({doc}`photoionisation`).

**Structure mixing (`mixed` vs. `compact`).** At each anchor size, the default `"mixed"`
averages all calculated isomers with equal weight (combining compact circumcoronene-type
flakes and irregular structures), whereas `"compact"` (`octopus_library_compact`)
averages only the symmetric circumcoronene family (`pyrene`, `coronene`, `ovalene`,
$\mathrm{C_{54}H_{18}}$–$\mathrm{C_{216}H_{36}}$). Structure shifts photoabsorption
rates at a single size by $5\text{–}47\%$ ({numref}`fig-abs-sigma`).

:::{figure} ../../_static/pah_photophysics/02-fields-absorption/sigma.png
:name: fig-abs-sigma
:width: 100%
:alt: Cross section per carbon atom of C54 at charges -1 to +2, from 0.5 to 30 eV and from 10 eV to 10 keV.

Default CALIMA photoabsorption cross section per carbon atom ($\tilde{\sigma} = \sigma / N_{\rm C}$)
for $\mathrm{C_{54}}$ (`octopus_library`, mixed structure) across charges $-1 \le Z \le +2$:
(a) the valence region ($0.5\text{–}30\,\mathrm{eV}$), where charge states diverge strongly below
$10\,\mathrm{eV}$ before converging into the universal C–C sigma-plasmon peak near $17\,\mathrm{eV}$;
(b) the EUV and X-ray extension to $10\,\mathrm{keV}$, showing the measured pyrene C $1s$
K-edge near $284\text{–}296\,\mathrm{eV}$ joining scaled atomic Verner cross sections.
:::

**Why the hydrogen count $N_{\rm H}$ does not enter $\sigma(E_{\rm ph}, N_{\rm C}, Z)$.**
Across the optical and UV range ($E_{\rm ph} \lesssim 15\,\mathrm{eV}$) that governs
astrophysical photon absorption, electronic oscillator strength is carried overwhelmingly
by the delocalised $\pi \to \pi^*$ transitions and skeletal C–C single-bond excitations
of the $sp^2$ carbon network. Each carbon contributes 4 valence electrons versus 1 per
hydrogen locked in deep peripheral $\mathrm{C}\text{–}\mathrm{H}$ covalent bonds (whose
excitations lie above $\sim 12\text{–}15\,\mathrm{eV}$), and compact/astronomical PAHs
have low H/C ratios ($\sim 0.25\text{–}0.5$). Consequently:
- Every anchor's valence oscillator strength scales cleanly per carbon atom; the `"mixed"`
  isomer averages at fixed $N_{\rm C}$ already encompass H/C variations across PAHdb
  isomers (e.g. $N_{\rm H} = 18\text{–}30$ at $N_{\rm C} = 54$).
- Above $80\,\mathrm{eV}$, where H $1s$ photoionisation adds directly to the atomic sum
  ({eq}`eq-oct-join` in {doc}`octopus-library`), H contributes only $\sim 1\text{–}2\%$ of
  total cross section via the library's mean $N_{\rm H}/N_{\rm C}$.

:::{admonition} Open question: Cross sections of heavily dehydrogenated and bare carbon species
:class: calima-open

While neglecting explicit $N_{\rm H}$ dependence is accurate across normally hydrogenated
and moderately dehydrogenated PAHs, stripping most or all hydrogens alters peripheral
$\pi$-bonding and introduces low-lying radical/bare-flake electronic states not captured
by intact-PAH TD-DFT anchors. Charge-and-$N_{\rm H}$-resolved TD-DFT calculations for
deeply dehydrogenated ladders remain needed ({doc}`destruction`, {doc}`open-questions`).
:::

## Band positions of neutral PAHs

Real-time TD-LDA systematically underestimates vertical excitation energies of strong
$\pi \to \pi^*$ valence bands in neutral PAHs ({cite:t}`abs-Malloci2007`; because
diffuse stellar and Draine fields decline steeply toward higher $E_{\rm ph}$, a $0.4\,\mathrm{eV}$
band placement error significantly alters heating and ionisation rates). By default,
CALIMA applies a uniform $f$-conserving upward calibration of $+0.4\,\mathrm{eV}$ to all
neutral ($Z = 0$) features below $6\,\mathrm{eV}$, tapering smoothly to zero by
$10\,\mathrm{eV}$ ({eq}`eq-oct-shift` on {doc}`octopus-library`). Ion cross sections
($Z \ne 0$) are left unshifted.

As summarised in {numref}`tbl-abs-neutral-bands` and {numref}`fig-abs-band-positions`,
this single $+0.4\,\mathrm{eV}$ calibration reduces the neutral error against seven
measured UV/optical transitions across pyrene ({cite:t}`abs-Thony1997`), ovalene
({cite:t}`abs-Ruiterkamp2002`, {cite:t}`abs-Weber2026`), and hexabenzocoronene (HBC,
{cite:t}`abs-Kokkin2008`) from $-0.43\,\mathrm{eV}$ mean ($0.46\,\mathrm{eV}$ RMS) in
raw TD-LDA to $-0.03\,\mathrm{eV}$ mean ($0.18\,\mathrm{eV}$ RMS).

:::{table} Neutral calibration benchmark: seven measured electronic transitions compared against unshifted TD-LDA and CALIMA's default $+0.4\,\mathrm{eV}$ shift (energies in $\mathrm{eV}$).
:name: tbl-abs-neutral-bands

| Molecule & transition | Measured | TD-LDA | Default ($+0.4\,\mathrm{eV}$) | Provenance |
|---|---:|---:|---:|---|
| Pyrene $S_2$ | 3.98 | 3.38 | 3.78 | $423\,\mathrm{K}$ gas vapour ({cite:t}`abs-Thony1997`) |
| Pyrene $S_3$ | 4.81 | 4.15 | 4.55 | $423\,\mathrm{K}$ gas vapour ({cite:t}`abs-Thony1997`) |
| Pyrene $5.3\,\mathrm{eV}$ band | 5.48 | 5.03 | 5.43 | $423\,\mathrm{K}$ gas vapour ({cite:t}`abs-Thony1997`) |
| Ovalene $S_1$ ($B_{2u}$) | 2.51 | 2.40 | 2.80 | Para-H$_2$ origin $2.405\,\mathrm{eV}$ ({cite:t}`abs-Weber2026`) $+0.1\,\mathrm{eV}$ vertical |
| Ovalene $327\,\mathrm{nm}$ band | 3.80 | 3.29 | 3.69 | Ne matrix ({cite:t}`abs-Ruiterkamp2002`), $+0.25\%$ gas shift |
| Ovalene $216\,\mathrm{nm}$ band | 5.75 | 5.50 | 5.90 | Ne matrix ({cite:t}`abs-Ruiterkamp2002`), $+0.25\%$ gas shift |
| HBC $S_1$ | 2.86 | 2.46 | 2.86 | Gas phase ({cite:t}`abs-Kokkin2008`); TD-LDA onset |

:::

:::{figure} ../../_static/pah_photophysics/02-fields-absorption/band_positions.png
:name: fig-abs-band-positions
:width: 100%
:alt: Calculated minus measured band positions for TD-LDA and the default, and the neutral C54H18 spectrum before and after the shift.

(a) Calculated minus measured transition energies across the seven calibration bands of
{numref}`tbl-abs-neutral-bands` for unshifted TD-LDA (open circles) and CALIMA's $+0.4\,\mathrm{eV}$
calibration (filled squares; shaded band shows $\pm 0.2\,\mathrm{eV}$). (b) Resulting shift
on the neutral $\mathrm{C_{54}H_{18}}$ cross section (compact), moving the bright
$\pi\to\pi^*$ bump upward across the steeply falling starlight continuum.
:::

:::{admonition} Choice: Uniform $+0.4\,\mathrm{eV}$ neutral calibration vs. literature shifts and hybrid TD-DFT
:class: calima-choice

The $+0.4\,\mathrm{eV}$ neutral shift is explicitly an **empirical calibration**, not a
derived quantum-chemical correction:
- Literature TD-DFT studies vary widely: {cite:t}`abs-Lin2023` applied an ad-hoc
  $+0.3\,\mathrm{eV}$ shift to their $0.30\,\text{Å}$ Octopus spectra citing
  {cite:t}`abs-Hirata1999`'s BLYP cation uncertainty (not neutral errors), while
  {cite:t}`abs-Lin2025` retained unshifted TD-DFT positions; {cite:t}`abs-Steglich2010`,
  {cite:t}`abs-Steglich2011` noted analogous UV bump shifts in ZINDO and Octopus runs.
  Moreover, TD-DFT error is both state-dependent—weak $S_1$ transitions sit low by only
  $0.1\text{–}0.4\,\mathrm{eV}$ whereas bright plasmonic bands sit low by
  $0.25\text{–}0.65\,\mathrm{eV}$—and size-dependent for oligoacene $p$-bands
  ({cite:t}`abs-Malloci2007c`, {cite:t}`abs-PengChai2014`), though no published size
  law exists for compact PAHs.
- CALIMA tested replacing the uniform shift with a **per-molecule hybrid calibration**
  derived from PySCF B3LYP/def2-SVP sTD-DFT spectra (`derive_neutral_shift.py`), but
  failed validation gate `G-B`: automated window centroids proved unstable for symmetric
  neutrals (coronene, ovalene, $\mathrm{C_{42}H_{16}}$ shifted negative by
  $-1.2\text{ to }-1.6\,\mathrm{eV}$), worsening the 7-band residual to
  $-1.04\,\mathrm{eV}$ mean ($1.23\,\mathrm{eV}$ RMS). Unshifted TD-LDA remains
  available via `uv_cross_section = "octopus_library_tdlda"`.
:::

:::{note}
In `build_library.py:shift_bands`, `np.interp` currently omits `left=0.0` (deferred to the
next library rebuild so the shipped `.npz` remains byte-identical), leaving grid nodes below
$0.4\,\mathrm{eV}$ nonzero but below CALIMA's active `0.5 eV` photon grid floor.
:::

:::{admonition} Open question: Empirical neutral shift above $\mathrm{C_{32}}$
:class: calima-open

Only three compact neutral PAHs up to $N_{\rm C} = 32$ constrain the $+0.4\,\mathrm{eV}$
calibration; gas-phase electronic spectra of compact neutrals with $N_{\rm C} \ge 42\text{–}100$
are missing to test whether the TD-LDA bias stays constant or grows with size.
:::

(pah-photophysics-absorption-sub1ev)=
## Absorption below $1\,\mathrm{eV}$

PAH cations and anions possess low-lying open-shell $\pi \to \pi^*$ transitions in the
near-infrared ($< 1\text{–}1.5\,\mathrm{eV}$), where neutral PAHs have nearly zero
electronic absorption ({numref}`fig-abs-sub1ev`). Laboratory matrix-isolation and NIR
surveys by {cite:t}`abs-Mattioda2005b` (27 PAH ions) confirm broad NIR absorption down to
$\sim 0.52\,\mathrm{eV}$ ($2.4\,\mu\mathrm{m}$) in larger cations ($\mathrm{C_{34}}\text{–}\mathrm{C_{50}}$),
which {cite:t}`abs-Mattioda2005a` and {cite:t}`abs-DraineLi2007` parameterised with
empirical Gaussians and an exponential NIR continuum. For smaller cations, experimental
coverage stops in the near-IR (coronene⁺ spectroscopy in {cite:t}`abs-Mattioda2005b`
terminates at $1.1\,\mu\mathrm{m} \approx 1.13\,\mathrm{eV}$), though hybrid DFT predicts
weak $D_1$ states below $0.6\,\mathrm{eV}$ in large ions such as $\mathrm{HBC^+}$
({cite:t}`abs-Steglich2011`) and in acene anions ({cite:t}`abs-Malloci2007c`, $0.83\text{–}1.56\,\mathrm{eV}$).

In CALIMA's TD-DFT library, cations and anions absorb at $\tilde{\sigma} \sim 5\times 10^{-19}\,\mathrm{cm^2\,C^{-1}}$
around $1\,\mathrm{eV}$ ($\sim 50\times$ above neutrals), contributing significantly in
cool stellar and old-star fields ({numref}`tbl-abs-sub1ev`). Because these sub-1 eV ion
bands carry up to $9.5\%$ ($13.6\%$ at $10\times$ old-star intensity) of total ion energy
absorption in `Draine + old stars` and up to $19\%$ of prompt $\mathrm{C_{24}H_{12}^-}$
photodetachment, CALIMA sets the standalone population photon grid floor to `0.5 eV`
(`Environment.field_e_min_ev`). Coupled RAMSES-RTZ runs carry photons only above $1\,\mathrm{eV}$,
so sub-1 eV absorption acts only under standalone ISRF or stellar SED inputs.

Just above, over $1.12\text{–}1.80\,\mathrm{eV}$, the laboratory constrains the ions'
integrated oscillator strength $f$ per ion ({numref}`tbl-abs-nir-ions`). For coronene⁺ the
neon-matrix {cite:p}`abs-Ehrenfreund1992` and argon-matrix {cite:p}`abs-Mattioda2005b`
values agree ($5\text{–}6\times 10^{-3}$ for the $1.31\text{–}1.56\,\mathrm{eV}$
progression), and the library is $2\text{–}10\times$ high; the {cite:t}`abs-DraineLi2007`
law (`Params.nir_ions = "dl07"`) lies inside the range. For pyrene⁺ the library sits at the
top of the range and `"dl07"` inside it. For $\mathrm{C_{40}}\text{–}\mathrm{C_{50}}$ ions
the measurements cover $0.50\text{–}1.80\,\mathrm{eV}$ only {cite:p}`abs-Mattioda2005b`; over
that window the library lies inside their range, and `"dl07"` is $1.1\text{–}2.5\times$
below the $\mathrm{C_{40}}\text{–}\mathrm{C_{44}}$ values ($0.028\text{–}0.063$). Neither
law fits every size, so the library stays the default and `"dl07"` and `"cut_1p1"` are
brackets.

:::{table} Integrated oscillator strength per ion over $1.12\text{–}1.80\,\mathrm{eV}$ ($0.50\text{–}1.80\,\mathrm{eV}$ in the last row, the window of the measurements): laboratory ranges against CALIMA's library (`Params.nir_ions = "octopus"`) and the `"dl07"` bracket.
:name: tbl-abs-nir-ions

| Ion | Laboratory $f$ | Library | `"dl07"` |
|---|---|---|---|
| coronene⁺ ($\mathrm{C_{24}H_{12}^+}$) | $\sim 10^{-2}$ ($6\times 10^{-3}\text{–}3\times 10^{-2}$; {cite:t}`abs-Ehrenfreund1992` Table 3, {cite:t}`abs-Mattioda2005b`) | $0.061$ | $0.012$ |
| pyrene⁺ ($\mathrm{C_{16}H_{10}^+}$) | $\sim 8\times 10^{-3}$ ($4\times 10^{-3}\text{–}1.5\times 10^{-2}$) | $0.014$ | $0.0082$ |
| $\mathrm{C_{40}}\text{–}\mathrm{C_{50}}$ ions, $0.50\text{–}1.80\,\mathrm{eV}$ | $0.03\text{–}0.26$ (lower limits; {cite:t}`abs-Mattioda2005b`) | $0.23$ ($\mathrm{C_{42}^+}$; $0.17$ over $1.12\text{–}1.80\,\mathrm{eV}$) | $0.026$ ($0.022$ over $1.12\text{–}1.80\,\mathrm{eV}$) |

:::

:::{table} Fraction of absorbed energy (or prompt anion photodetachment) arising from photons below $1\,\mathrm{eV}$ in CALIMA's default cross-section library (comparing integration over $0.5\text{–}13.6\,\mathrm{eV}$, or from electron-detachment threshold to $13.6\,\mathrm{eV}$, against $1\text{–}13.6\,\mathrm{eV}$).
:name: tbl-abs-sub1ev

| Field & species | Maximum $< 1\,\mathrm{eV}$ share |
|---|---:|
| Draine $+$ old stars (`optical_isrf = 1`), ions ($\mathrm{C_{54}^+}$ peak) | 9.5 % |
| Draine $+$ $10\times$ old stars (`optical_isrf = 10`), ions ($\mathrm{C_{54}^+}$) | 13.6 % |
| Neutrals in `Draine + old stars` | $\le 0.1\%$ |
| $\mathrm{C_{24}H_{12}^-}$ prompt photodetachment (`EA = 0.47 eV`, Draine $+$ old stars) | 19.1 % ($19.5\%$ at $10\times$) |

:::

:::{figure} ../../_static/pah_photophysics/02-fields-absorption/sub1ev.png
:name: fig-abs-sub1ev
:width: 100%
:alt: Cross section per carbon of C54 below 5 eV by charge, and the share of absorbed energy below 1 eV against blackbody temperature.

(a) Default per-carbon cross section $\tilde{\sigma}$ of $\mathrm{C_{54}}$ below $5\,\mathrm{eV}$
at charges $-1, 0, +1$ (vertical line marks $1\,\mathrm{eV}$). (b) Fraction of total
absorbed energy falling below $1\,\mathrm{eV}$ in blackbodies of $2500\text{–}6000\,\mathrm{K}$,
rising from $\sim 5\%$ for ions at $6000\,\mathrm{K}$ to $> 50\%$ at $2500\,\mathrm{K}$.
:::

:::{admonition} Open question: Untested sub-1 eV ion cross sections
:class: calima-open

While {cite:t}`abs-Mattioda2005b` reach $\sim 0.5\,\mathrm{eV}$ for $\mathrm{C_{34}}\text{–}\mathrm{C_{50}}$
cations, no laboratory absorption measurement exists below $\sim 0.5\,\mathrm{eV}$ for
large PAHs or below electron affinity for free PAH anions. Sub-1 eV TD-LDA strengths
(especially $<0.5\,\mathrm{eV}$ and in anions) therefore remain unvalidated against data;
empirically, sub-1 eV states should be regarded as unconstrained with $f \lesssim 10^{-3}$.
:::

## Recurrent-fluorescence levels from absorption spectra

Microcanonical recurrent fluorescence ({eq}`eq-mc-krf` on {doc}`molecules-cascade`) requires
the discrete excitation energies and absorption oscillator strengths $(E_p, f_{0p})$ of
each cation's low-lying electronic states between $0.5$ and $3.1\,\mathrm{eV}$. CALIMA
extracts them via `photo.rf_levels_from_cross_section`: each distinct absorption band
(split at minima with a relative depth of $\ge 3\times 10^{-3}$ [$0.3\%$] below the lower
neighbouring peak, with `shoulders=True` invoking `photo._shoulder_split` inside
`build_library.py` when building `pah_uv_rf_levels.npz` so weak low-energy shoulders retain
their true energy) gives one level at its peak with oscillator strength

$$
f_{0p} = \frac{m_e c_0}{\pi e^2 h_{\rm P}}\int_{\rm band}\sigma(E_{\rm ph})\,e_{\rm erg}\,{\rm d}E_{\rm ph} = 9.1107\times 10^{15}\int_{\rm band}\sigma(E_{\rm ph})\,{\rm d}E_{\rm ph},
$$ (eq-abs-fosc)

retained whenever $f_{0p} \ge 10^{-4}$ (in the numerical right-hand form, $\sigma$ is in
$\mathrm{cm^2}$ and $E_{\rm ph}$ in $\mathrm{eV}$, matching `photo.F_PER_CM2_EV`).

Comparing our Octopus compact spectra against {cite:t}`abs-Malloci2007` and cryogenic
action/matrix spectroscopy ({numref}`tbl-abs-rf-levels`, {numref}`fig-abs-rf-levels`):
- Our lowest strong bands sit close to laboratory measurements: $1.30\,\mathrm{eV}$ for
  compact $\mathrm{C_{24}^+}$ (vs. gas-phase $A\,^2E_{1g}$ coronene⁺ at $1.314\,\mathrm{eV}$
  and $D_3$ at $2.713\,\mathrm{eV}$ in {cite:t}`abs-Hardy2017`) and $1.26\,\mathrm{eV}$ for
  $\mathrm{C_{32}^+}$ (vs. $1.10$ and $1.27\,\mathrm{eV}$ for ovalene⁺ in
  {cite:t}`abs-Ruiterkamp2002`; HBC⁺ lies near $1.49\,\mathrm{eV}$ in
  {cite:t}`abs-Steglich2011`).
- For $\mathrm{C_{54}H_{18}^+}$, the compact library agrees closely with
  {cite:t}`abs-Malloci2007` ($k_{\rm RF}$ within $0.95\text{–}1.05\times$ across
  $4\text{–}10\,\mathrm{eV}$).

:::{table} Extracted cation RF levels ($0.5\text{–}3.1\,\mathrm{eV}$, $f_{0p} \ge 10^{-4}$) from {cite:t}`abs-Malloci2007` vs. CALIMA's compact Octopus library (`uvlib.rf_levels`, with shoulder splitting) and laboratory lowest strong bands.
:name: tbl-abs-rf-levels

| Cation | {cite:t}`abs-Malloci2007` levels ($\mathrm{eV}$) | Compact Octopus levels ($\mathrm{eV}$) | Laboratory lowest strong band ($\mathrm{eV}$) |
|---|---|---|---|
| $\mathrm{C_{24}H_{12}^+}$ | $0.60,\ 1.70,\ 2.10,\ 2.85$ | $1.30,\ 1.74,\ 2.86$ | $1.314$ gas ({cite:t}`abs-Hardy2017`) |
| $\mathrm{C_{32}H_{14}^+}$ | $1.30,\ 1.50,\ 2.15$ | $1.26,\ 2.16$ | $1.10,\ 1.27$ Ne ({cite:t}`abs-Ruiterkamp2002`) |
| $\mathrm{C_{54}H_{18}^+}$ | $1.05,\ 2.40$ | $1.06,\ 2.44$ | — |

:::

:::{figure} ../../_static/pah_photophysics/02-fields-absorption/rf_levels.png
:name: fig-abs-rf-levels
:width: 100%
:alt: Cross section per carbon of C24H12+ and C54H18+ below 3.5 eV from the library and from Malloci et al., with the levels read off each.

Per-carbon absorption cross sections below $3.5\,\mathrm{eV}$ for $\mathrm{C_{24}H_{12}^+}$
and $\mathrm{C_{54}H_{18}^+}$ comparing compact Octopus TD-LDA (blue) and
{cite:t}`abs-Malloci2007` (grey), with extracted RF level positions marked along the top axis.
:::

**Why coronene⁺ differs at $0.6\,\mathrm{eV}$ and $2.86\,\mathrm{eV}$.**
Neutral coronene belongs to $D_{6h}$ symmetry (`UID 18` in PAHdb v4.00, C–C bond span
$1.37229\text{–}1.42743\,\text{Å}$), whereas removing one electron from its doubly
degenerate HOMO leaves a $^2E_{2u}$ radical cation susceptible to **Jahn–Teller
symmetry breaking** to $D_{2h}$ ($^2A_u$ ground state, `UID 19` in PAHdb v4.00, where
C–C bond-length spread widens to $1.36399\text{–}1.43831\,\text{Å}$,
$\max|\Delta d_{\rm CC}| = 0.0178\,\text{Å}$). Unlike the dications, our `coronene_1_h0.25`
Octopus run **did** use a $D_{2h}$-distorted {cite:t}`abs-Malloci2007` cation geometry
(nine inequivalent C–C bond lengths spanning $1.3650\text{–}1.4382\,\text{Å}$, converging
with integer spin-polarised occupations to $|m_z| = 1$ and $0.132\,\mathrm{eV}$ HOMO
splitting), yet its weak $0.58\,\mathrm{eV}$ feature remains $\sim 27\times$ weaker than
{cite:t}`abs-Malloci2007`'s $0.60\,\mathrm{eV}$ ($f = 4.8\times 10^{-4}$) band and its
$2.86\,\mathrm{eV}$ level strength differs. Missing Jahn–Teller relaxation alone
therefore does not explain the discrepancy; remaining causes include the B3LYP/4-31G vs.
PAHdb B3LYP/6-31G\* (`UID 19`) geometry difference, Octopus 16.4's finer $0.25\,\text{Å}$
grid and `standard` pseudopotentials vs. Malloci's $0.30\,\text{Å}$ setup, integer vs.
fractional (`--shared-hole`) occupation of the split frontier pair, and Lorentzian vs.
Gaussian time-window wings at $t_{\rm prop} = 20\,\hbar\,\mathrm{eV^{-1}}$ (note also that
{cite:t}`abs-Hardy2017` report $1.314\,\mathrm{eV}$ as the lowest observed coronene⁺
band and {cite:t}`abs-Mattioda2005b` did not scan below $1.13\,\mathrm{eV}$). Without the
$0.6\,\mathrm{eV}$ level, compact $\mathrm{C_{24}^+}$ yields $2.2\text{–}32\times$
higher $k_{\rm RF}$ when gated above $1\,\mathrm{eV}$, or $0.008\text{–}0.76\times$ with
all Malloci levels included (`G-RF` criterion 1).

**Why population RF remains off by default (`G-RF` failure & literature outlook).**
Even after extracting molecule-by-molecule levels interpolated in $\ln N_{\rm C}$
(`uvlib.rf_levels`), gate `G-RF` fails on step smoothness (`criterion 4`): whenever a
subset of library isomers carries a weak sub-1 eV transition, switching between adjacent
anchor sizes produces abrupt jumps in $k_{\rm RF}$ of up to $7\times$ across normal sizes
and nearly $5\times 10^4\times$ between $\mathrm{C_{210}^+}$ and $\mathrm{C_{216}^+}$
(where a $0.76\,\mathrm{eV}$ isomer band enters/leaves). Meanwhile, recent storage-ring and
quantum-chemical work ({cite:t}`abs-Stockett2023`, {cite:t}`abs-Subramani2025`,
{cite:t}`abs-Bull2025`, {cite:t}`abs-Borja2026`) demonstrates that static equilibrium TD-DFT
misses **Herzberg–Teller vibronic coupling** and dynamical geometry sampling, which can
boost weak low-lying cation RF rates by orders of magnitude while smoothing isomer sensitivity.

:::{admonition} Choice: Gating out `rf_levels="uvlib"` as the Population default
:class: calima-choice

Unlike models that extrapolate static TD-DFT oscillator strengths blindly across sizes,
CALIMA keeps `rf_levels="malloci07"` (turning RF off across the 1,417-molecule
population, {doc}`molecules-cascade`) until a smooth vibronically calibrated RF law passes
gate `G-RF`. `rf_levels="uvlib"` remains selectable for controlled sensitivity runs.
:::

:::{admonition} Open question: Controlled Jahn–Teller coronene⁺ check and smooth RF level rule
:class: calima-open

Two concrete steps remain to settle population RF:
1. Complete the prepared four-way Octopus 16.4 diagnostic contrasting coronene⁺ on
   `UID 18` ($D_{6h}$) vs. `UID 19` ($D_{2h}$ Jahn–Teller, with both integer and
   `--shared-hole` frontier occupations) to isolate how much of the $0.6/2.86\,\mathrm{eV}$
   difference vs. {cite:t}`abs-Malloci2007` stems from Jahn–Teller geometry, basis set, and
   electronic occupation versus time-window broadening.
2. Construct a smooth empirical RF level law anchored to measured lowest strong cation
   bands ($1.1\text{–}1.5\,\mathrm{eV}$, {cite:t}`abs-Hardy2017`, {cite:t}`abs-Ruiterkamp2002`,
   {cite:t}`abs-Steglich2011`), total NIR oscillator strengths ($f_{\rm NIR} \sim 3\times 10^{-3}\text{–}3\times 10^{-2}$,
   {cite:t}`abs-Mattioda2005b`), and vibronic Herzberg–Teller enhancement
   ({cite:t}`abs-Stockett2023`, {cite:t}`abs-Subramani2025`, {cite:t}`abs-Borja2026`).
:::

## Cross-section variants and parameters

Alternative cross-section prescriptions selectable via `Params.uv_cross_section` are listed
in {numref}`tbl-abs-sigma-options`, and all field/absorption runtime parameters are collected
in {numref}`tbl-abs-params`. The legacy options `malloci_average` (used e.g. by
{cite:t}`abs-Berne2022`, {cite:t}`abs-Montillaud2013`, {cite:t}`abs-Andrews2016` at
$5\text{–}30\,\mathrm{eV}$, which exhibits $+37\text{–}54\%$ discontinuities at $5\,\mathrm{eV}$
and $-31\%$ drops at $30\,\mathrm{eV}$ when stitched to Li & Draine) and `li_draine` raise
a `DeprecationWarning` on `Params` construction and are retained solely for benchmark
reproductions (`photo.sigma_malloci_average`, `photo.sigma_li_draine`, `photo.sigma_amespahdb`).

:::{table} Cross-section options accepted by `Params.uv_cross_section`.
:name: tbl-abs-sigma-options

| Option | Prescription | Status / Use |
|---|---|---|
| `octopus_library` | Mixed-isomer Octopus 16.4 TD-LDA ($-1\text{ to }+2$), neutrals shifted $+0.4\,\mathrm{eV}$, scaled atomic UV $+$ pyrene C $1s$ ({doc}`octopus-library`) | **Default** |
| `octopus_library_compact` | Same calibration using compact circumcoronene family only | Structure comparison |
| `octopus_library_tdlda` | Mixed-isomer library with unshifted TD-LDA neutral band positions | Shift sensitivity |
| `octopus_library_tdlda_compact` | Compact family with unshifted TD-LDA neutral band positions | Combined comparison |
| `malloci_average` | Mean of 9 compact {cite:t}`abs-Malloci2007` spectra ($5\text{–}30\,\mathrm{eV}$), Li & Draine outside | **Deprecated** (reproductions only) |
| `li_draine` | {cite:t}`abs-LiDraine2001` & {cite:t}`abs-DraineLi2007` analytic tables (anions take neutral table) | **Deprecated** (reproductions only) |

:::

:::{table} Radiation-field and photoabsorption parameters in `Params` and `Environment`.
:name: tbl-abs-params

| Parameter | Default | Function |
|---|---|---|
| `Params.uv_cross_section` | `"octopus_library"` | Photoabsorption cross section ({numref}`tbl-abs-sigma-options`) |
| `Params.sigma_scale` | `1.0` | Uniform scalar multiplier across all energies (sensitivity tests) |
| `Params.nir_ions` | `"octopus"` | Ion absorption below $1.8\,\mathrm{eV}$: the library's own; brackets `"dl07"` ({cite:t}`abs-DraineLi2007` ion law: their Eq. 2 continuum plus the Eq. 1 Drude terms that reach below $1.8\,\mathrm{eV}$) and `"cut_1p1"` (none below $1.12\,\mathrm{eV}$); laboratory ranges in {numref}`tbl-abs-nir-ions` |
| `Params.kshell` | `"auger"` | `"auger"` tracks C $1s$ photoelectrons & Auger cascades to $10\,\mathrm{keV}$; `"single"` treats $<500\,\mathrm{eV}$ as valence only |
| `Params.rf_levels` | `"malloci07"` | RF electronic level source (`"malloci07"` inactive in `Population`; `"uvlib"` opt-in; `"none"`) |
| `Environment.teff_k` | `15000` | Kurucz stellar effective temperature [K]; `None` selects `Draine + old stars` |
| `Environment.field_e_min_ev` | `0.5` | Lower photon-energy bound [eV] for population field integration |
| `Environment.field_e_max_ev` | `13.6` | Upper photon-energy cutoff [eV] of stellar field |
| `Environment.optical_isrf` | `1.0` | Unscaled solar-circle old-star weight (`<5.0 eV` in Draine ISRF when $G_0 > 0$) |

:::

## Validation

Field normalisation, numerical integration, size interpolation, and empirical calibrations
are verified continuously by `tests/test_pahchem_fields_absorption.py`,
`tests/test_pahchem_uvlib.py`, `tests/test_pahchem_uv_sigma.py`, and Topic 2 audit
diagnostics `c01`–`c05` ({numref}`tbl-abs-validation`):

1. **Field $G_0$ normalisation and quadrature convergence:** Every field shape reproduces
   `g0() == 1.0` to $< 10^{-9}$ continuously and to within $0.6\%$ on the population's
   discrete `E_PH` grid (`0.9947` for sharp-lined Kurucz $15{,}000\,\mathrm{K}$). Halving all
   photon-grid steps changes integrated rates across every tested field (including
   Draine$+$old stars, $3000\,\mathrm{K}$ blackbody, $40{,}000\,\mathrm{K}$ Kurucz EUV, and
   $\alpha_{\rm PL}=1.2$ power law to $500\,\mathrm{eV}$) by at most $5\times 10^{-4}$ (`c05`).
2. **Leave-one-out size interpolation accuracy:** Evaluated on the photon grid from
   $1\,\mathrm{eV}$ (`uvlib.py`), holding out any intermediate anchor ($\mathrm{C_{24}},
   \mathrm{C_{32}}, \mathrm{C_{42}}, \mathrm{C_{54}}, \mathrm{C_{96}}, \mathrm{C_{150}}$)
   and predicting it across doubled log-spacing reproduces far-UV Kurucz $40{,}000\,\mathrm{K}$
   rates to $\le 3\%$ ($\le 4\%$ on the $5\text{–}13.6\,\mathrm{eV}$ integrated oscillator
   strength), `Draine + old stars` to $\le 15\%$ (compact) and $\le 18\%$ (mixed), and
   degrades (to factors of $3\text{–}4$) only for neutrals in very cool $3000\,\mathrm{K}$
   blackbodies where interpolating across two distinct gap edges forms a two-step threshold.
3. **Experimental benchmarks:** Neutral $+0.4\,\mathrm{eV}$ shifts match seven gas/matrix
   bands within $-0.03\,\mathrm{eV}$ mean ($0.18\,\mathrm{eV}$ RMS), and lowest strong cation
   bands align with cryogenic spectroscopy for coronene⁺ ($1.30$ vs. $1.314\,\mathrm{eV}$)
   and ovalene⁺ ($1.26$ vs. $1.10\text{–}1.27\,\mathrm{eV}$).

:::{table} Summary of automated Topic R2 numerical and physical verification gates (`c01`–`c05` and {doc}`octopus-library`), where $N_{\rm val} = 4 N_{\rm C} + N_{\rm H} - Z$.
:name: tbl-abs-validation

| Check | Measured accuracy | Scope / Limit |
|---|---|---|
| Thomas–Reiche–Kuhn $f$-sum | $0.978\text{–}0.980 \times N_{\rm val}$ ($130\,\mathrm{eV}$); $0.988\text{–}1.015 \times N_{\rm val}$ ($150\,\mathrm{eV}$ anchors); $0.990\text{–}0.991 \times (N_{\rm val}+2N_{\rm C})$ ($10\,\mathrm{keV}$) | All 23 library molecules (8 anchor sizes $\times$ 4 charges; {doc}`octopus-library`) |
| Energy-join continuity ($5, 13.6, 30, 80\text{–}130\,\mathrm{eV}$) | Jump $< 10^{-6}$ (vs. $+54\%/-31\%$ `malloci_average`) | All `octopus_library*` variants |
| Photon-grid halving invariance | $|\Delta r / r| \le 5\times 10^{-4}$ | `Draine+old`, `Mathis`, `BB 3000 K`, `Kurucz 40 kK`, `PL 1.2` |
| Leave-one-out size interpolation (far-UV $40\,\mathrm{kK}$) | $\le 3\%$ in rate ($\le 4\%$ in $5\text{–}13.6\,\mathrm{eV}$ $f$-sum) | Doubled anchor spacing above $1\,\mathrm{eV}$ (upper bound) |
| Leave-one-out size interpolation (`Draine + old stars`) | $\le 15\%$ (`compact`), $\le 18\%$ (`mixed`) | Above $1\,\mathrm{eV}$; driven by visible/NIR band-edge differences |
| Leave-one-out neutrals in $3000\,\mathrm{K}$ blackbody | Up to $3\text{–}4\times$ error | Worst-case cool SED dominated by lowest edge |
| Neutral 7-band UV/optical calibration | Mean $-0.03\,\mathrm{eV}$, RMS $0.18\,\mathrm{eV}$ | Pyrene, ovalene, HBC ($N_{\rm C} \le 32$; {numref}`tbl-abs-neutral-bands`) |

:::

## References

:::{bibliography}
:filter: docname in docnames
:keyprefix: abs-
:labelprefix: abs-
:::
