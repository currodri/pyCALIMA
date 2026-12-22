(pah-photophysics-absorption)=
# Radiation fields and photoabsorption

The radiation fields pahchem accepts (stellar templates, the ISRF, power laws, sums of fields) and the UV and X-ray absorption cross sections of each state.

Every photon rate in pahchem is the product of two things: the photon flux of the radiation field, and the
cross section of the molecule. This page defines both. The field decides how many photons arrive at each
energy, the cross section decides which of them a PAH of a given size and charge absorbs, and the
{doc}`photoionisation` page decides what an absorbed photon does.

## Radiation fields

A field is the photon flux $F(E)$ per unit energy, integrated over all directions
(photons cm$^{-2}$ s$^{-1}$ eV$^{-1}$). Each rate is an integral over it,

$$
k = \int \sigma(E)\,F(E)\,{\rm d}E .
$$

A field is always given with its strength $G_0$, and pahchem scales the shape so that this strength is
exactly what was asked for.

### G0

$G_0$ is the strength of the far-UV field in Habing units,

$$
G_0 = \frac{1}{1.6\times10^{-3}\ \mathrm{erg\,cm^{-2}\,s^{-1}}}\int_{6\,\mathrm{eV}}^{13.6\,\mathrm{eV}} E\,F(E)\,{\rm d}E .
$$

One convention is used everywhere in pahchem. Habing's own band was 5.17 to 13.6 eV (912 to 2400 Å); the
6 to 13.6 eV band is the later convention, and it is the one used here. The value of $G_0$ of a given
spectrum depends on the band: Draine's (1978) field has $G_0 = 1.675$ on 6 to 13.6 eV, 1.62 on
6.2 to 13.6 eV and 1.89 on 5.17 to 13.6 eV; the Mathis et al. (1983) field has 1.13.

Photons between 5 and 6 eV are absorbed by PAHs but are not counted in $G_0$. They are 15 to 39 % of the
absorptions above 5 eV, depending on the shape, so at the same $G_0$ the absorption differs by up to a
factor 1.4 between fields.

### The field shapes

| Shape | Range | What it is | Used for |
|---|---|---|---|
| Draine (1978) | 5 to 13.6 eV | the standard interstellar far-UV field, from its polynomial fit; the fit is stated for 6.2 to 13.6 eV and is extended down to 5 eV | default ISRF shape |
| Draine + old stars | 0.5 to 13.6 eV | the same, plus the old-star light below 5 eV (next paragraph) | default ISRF shape when `Environment.teff_k` is `None` |
| Kurucz atmosphere | 0.5 eV to a cut (13.6 eV, or higher to let EUV in) | a stellar spectrum of $T_{\rm eff}$ = 10 000 to 40 000 K, bundled | stars, the default (15 000 K) |
| Power law | `field_e_min_ev` to `field_e_max_ev` | $F_\nu \propto \nu^{-\alpha}$; above 13.6 eV it is X-rays only and $G_0$ is their energy flux in Habing units | AGN-like fields |
| Sum | any | a weighted sum of the shapes above | a far-UV field plus X-rays |
| Cosmic-ray-induced UV | H$_2$ bands | the field excited by cosmic rays in molecular gas | dark clouds |
| Mathis et al. (1983) | 0.5 to 13.6 eV | the Mathis, Mezger & Panagia field | reproductions of other models |
| Blackbody | any | a Planck spectrum, scaled to $G_0$ | tests and reproductions |

The last two are available as functions in `pycalima.pahchem.fields`; the others are the shapes the
population model accepts.

**Old stars.** The Draine fit stops at 5 eV, but the interstellar field continues below it as the light of
old stars, which does not scale with the far-UV field. pahchem adds it, unscaled, as the sum of three diluted
blackbodies (Mathis, Mezger & Panagia 1983, their section 2.1),

$$
u_E = \frac{4\pi}{c}\sum_i W_i\,B_E(T_i),
$$

below their 5.04 eV break, with

| $T$ (K) | 7500 | 4000 | 3000 |
|---|---|---|---|
| $W$ | $1.0\times10^{-14}$ | $1.00\times10^{-13}$ | $4.0\times10^{-13}$ |

The strength is set per cell by `Environment.optical_isrf`, in units of the solar circle's (default 1). A cell
with $G_0 = 0$ has no far-UV field to scale, so its old stars are dropped, with a warning.

```{figure} ../../_static/pah_photophysics/02-fields-absorption/fields.png
:width: 80%
:alt: Energy flux of the radiation field shapes against photon energy at G0 = 1.

The field shapes at $G_0$ = 1, as energy flux per logarithmic energy interval. The shaded band is the
$G_0$ band (6 to 13.6 eV). The Kurucz 40 000 K field is shown cut at 100 eV and the power law starts at 1 eV.
Below 5 eV the Draine field has only the old stars.
```

### The photon grid

The population model integrates every rate on one photon grid, from 0.5 eV to 500 eV (valence energies to
13.6 eV, then a coarser grid in the EUV and X-rays). The floor of 0.5 eV is there because the low-lying bands
of ions absorb below 1 eV ({ref}`pah-photophysics-absorption-sub1ev`), and the grid is fine enough that
halving every step changes the photon rates by less than $5\times10^{-4}$. Carbon 1s absorption above the grid
is handled on its own grid, to 10 keV (see the `kshell` option below). `Environment.field_e_min_ev` raises the floor
and `Environment.field_e_max_ev` sets the cut of a stellar field.

## The default cross section

The cross section of a molecule depends on its size, its charge and (a little) its structure. The default
comes from a library of real-time time-dependent density functional theory (TD-DFT) calculations made for
pahchem.

### The Octopus library

The library has 92 calculations with the Octopus code (real-time TD-DFT in the local-density approximation,
TD-LDA, kicked by an electric field and Fourier transformed), at charges $-1$ to $+2$:

- pyrene, coronene and ovalene (C$_{16}$, C$_{24}$, C$_{32}$);
- eight non-compact isomers of C$_{24}$ to C$_{42}$;
- the circumcoronene family (C$_{54}$, C$_{96}$, C$_{150}$, C$_{216}$) with non-compact isomers.

The spectra are broadened with a window of 0.15 eV below 7.5 eV, widened to 0.8 eV by 14 eV against the
artefacts of the discretised continuum, and any negative ringing is set to zero. The valence part is
TD-LDA to 80 eV and is handed over to atomic photoionisation cross sections (Verner et al.) between 80
and 130 eV; above 130 eV and up to 10 keV the cross section is the atomic one, scaled to meet TD-LDA.

**The size rule.** For a molecule of $N_{\rm C}$ carbon atoms and charge $Z$,

$$
\sigma(E, N_{\rm C}, Z) = N_{\rm C}\; s(E; N_{\rm C}, Z),
$$

where the per-carbon spectrum $s$ is interpolated linearly in $\ln N_{\rm C}$ between the two library sizes
that bracket $N_{\rm C}$, and held at the nearest size outside C$_{16}$ to C$_{216}$. The hydrogen count does
not enter. Charge $Z$ takes its own spectrum for $-1 \le Z \le +2$; $Z \ge +3$ takes the dication's. An anion
absorbs at least as much as the photodetachment cross section of Weingartner & Draine (2001) says.

**Structure.** At each size the default (`octopus_library`, "mixed") averages every library molecule with equal
weight, so it includes the non-compact isomers. The "compact" option (`octopus_library_compact`) uses only the
compact molecules (pyrene, coronene, ovalene and the circumcoronene family, C$_{54}$H$_{18}$ and up). The two differ in the rates by 5 to
47 % at one size.

**EUV and X-rays.** Above the valence region the spectrum follows the atoms: valence ionisation of carbon and
hydrogen, and the carbon 1s edge. Between 284 and 296 eV the 1s edge carries the measured oscillator strength
of gas-phase pyrene (Gordon et al. 2003), which includes the 1s to $\pi^*$ resonances; it hands over to the
atomic 1s cross section by 310 eV.

```{figure} ../../_static/pah_photophysics/02-fields-absorption/sigma.png
:width: 100%
:alt: Cross section per carbon atom of C54 at charges -1 to +2, from 0.5 to 30 eV and from 10 eV to 10 keV.

The default cross section per carbon atom of C$_{54}$, mixed structure, at each charge. (a) The valence
region: the charges differ below 10 eV, and the broad maximum near 17 eV is the same for all. (b) The EUV
and X-ray region on a logarithmic scale, with the carbon 1s edge near 284 eV.
```

**Checks.** The library is tested against sum rules and its own interpolation:

| Check | Result |
|---|---|
| Oscillator strength per carbon, to 150 eV, over the number of valence electrons (Thomas-Reiche-Kuhn sum) | 0.99 to 1.01 |
| Join between the TD-DFT valence part and the atoms, at 13.6 and 80 to 130 eV | continuous |
| Photon rates, halving every grid step | change $\le 5\times10^{-4}$ |
| Leave-one-out prediction of a library size from its neighbours, far-UV fields (Kurucz 40 000 K) | $\le 4$ % |
| Same, fields with light below 5 eV (Draine + old stars, Mathis et al.) | up to 15 to 18 % |
| Same, neutrals in a 3000 K blackbody | up to 4 times |

The last two rows have a reason. Interpolating two spectra whose first bands sit at different energies
gives a spectrum with two steps, not one band at an intermediate energy, so the rule is least reliable
where the field is dominated by the first absorption edge, in the visible and near infrared.

## Band positions of the neutrals

TD-LDA puts the strong bands of neutral PAHs too low, and the field falls steeply across them, so their
position matters. The default moves the neutrals' bands below 6 eV up by 0.4 eV, with the shift fading to
zero by 10 eV, and with the oscillator strength unchanged. The ions are not shifted.

The 0.4 eV is a calibration, not a derived correction. It was chosen against the measured band positions of
three molecules:

| Molecule, band | Measured (eV) | TD-LDA (eV) | Default (eV) |
|---|---|---|---|
| pyrene S$_2$ | 3.98 | 3.38 | 3.78 |
| pyrene S$_3$ | 4.81 | 4.15 | 4.55 |
| pyrene, 5.3 eV band | 5.48 | 5.03 | 5.43 |
| ovalene S$_1$ | 2.51 | 2.40 | 2.80 |
| ovalene, 327 nm band | 3.80 | 3.29 | 3.69 |
| ovalene, 216 nm band | 5.76 | 5.50 | 5.90 |
| HBC S$_1$ | 2.86 | 2.46 | 2.86 |

Pyrene is its vapour spectrum. Ovalene's S$_1$ is the 2.405 eV origin in para-hydrogen (Weber et al. 2026)
plus about 0.1 eV to the vertical energy, and its two other bands are neon-matrix values (Ruiterkamp et al.
2002), raised by 0.25 % to the gas phase. HBC's S$_1$ is the gas-phase origin (Kokkin et al. 2008); TD-LDA
gives only an onset.

Against these seven bands, calculated minus measured, TD-LDA has a mean of $-0.43$ eV and an rms of 0.46 eV, and
the default a mean of $-0.03$ eV and an rms of 0.18 eV. The error depends on the band: weak, low bands are low by
0.1 to 0.4 eV, strong bands by 0.25 to 0.65 eV, so no single shift fits all. A per-molecule shift derived
from hybrid-functional spectra did not reproduce the measurements and is not used. The option
`octopus_library_tdlda` keeps TD-LDA's positions.

```{figure} ../../_static/pah_photophysics/02-fields-absorption/band_positions.png
:width: 100%
:alt: Calculated minus measured band positions for TD-LDA and the default, and the neutral C54H18 spectrum before and after the shift.

(a) Calculated minus measured position of the seven bands, for TD-LDA and the default (+0.4 eV). The grey
band is $\pm0.2$ eV. (b) The cross section of neutral C$_{54}$H$_{18}$ (compact) in TD-LDA and in the default.
The shift moves the visible bands out of the part of the field where it falls fastest.
```

Only three molecules, none larger than C$_{32}$, anchor this calibration, and no gas-phase spectra of compact
neutrals above C$_{42}$ exist to test it for larger ones ({doc}`open-questions`).

(pah-photophysics-absorption-sub1ev)=
## Absorption below 1 eV

Ions have low-lying electronic bands at energies where neutrals hardly absorb, and they matter whenever the
field has red or infrared light. This section says how much they matter and how well they are known.

In the library, the cations and anions (the $Z = +1$ and $-1$ curves in the figure) absorb below 1 eV
at about $5\times10^{-19}$ cm$^2$ per carbon around 1 eV, while the neutral absorbs there about 50 times less and
nothing below. The bands are
TD-LDA's. Measurements of cations stop near 0.5 eV (an infrared study covering 27 ions reaches 2.4 $\mu$m only for
C$_{34}$ to C$_{50}$), and for anions no measurement below the electron affinity exists, so nothing
checks these bands below about 0.5 eV.

| Field | Share of absorbed energy below 1 eV |
|---|---|
| Draine + old stars, ions, at most | 9.5 % |
| Draine + old stars with 10 times the old stars, ions, at most | 13.6 % |
| Neutrals, same fields | 0.1 % or less |
| Anion detachment (coronene$^-$) by photons between the electron affinity and 1 eV | up to 19 % |

```{figure} ../../_static/pah_photophysics/02-fields-absorption/sub1ev.png
:width: 100%
:alt: Cross section per carbon of C54 below 5 eV by charge, and the share of absorbed energy below 1 eV against blackbody temperature.

(a) The cross section of C$_{54}$ below 5 eV at three charges; the line marks 1 eV. (b) The share of the
absorbed energy that lies below 1 eV, for blackbodies of 2500 to 6000 K. It is about 5 % for ions in a
6000 K star and rises above 50 % for a 2500 K one.
```

This is why the photon grid starts at 0.5 eV. The coupled RAMSES-RTZ radiation transport carries no
photons below 1 eV, so a run coupled to it provides no field there, and the sub-1 eV absorption is
reached only when the field comes from a stellar template or the ISRF.

## Recurrent-fluorescence levels from the absorption spectra

Recurrent fluorescence (RF; {doc}`molecules-cascade`) needs the cation's electronic levels $(E_n, f_{0n})$. Each
level is read off an absorption spectrum between 0.5 and 3.1 eV: one level per band between two minima, at its
peak, with a shoulder of a band counted as a level of its own, and with the strength

$$
f_{0n} = 9.11\times10^{15}\int_{\rm band}\sigma(E)\,{\rm d}E
\qquad(\sigma\ \text{in cm}^2,\ E\ \text{in eV}),
$$

kept if $f_{0n} \ge 10^{-4}$. The library has such levels for every cation, molecule by molecule
(`rf_levels="uvlib"`), so that bands of different isomers are not blended.

They can be compared with Malloci et al. (2007), whose spectra give the levels of the baseline's named parents,
and with the measured lowest bands of cations: coronene$^+$ 1.31 eV (gas phase; Hardy et al. 2017), ovalene$^+$
1.10 and 1.27 eV and HBC$^+$ 1.49 eV (neon matrix; Ruiterkamp et al. 2002, Steglich et al. 2011).

| Ion | Malloci et al. (2007), levels (eV) | Library, compact, levels (eV) |
|---|---|---|
| C$_{24}$H$_{12}^+$ | 0.60, 1.70, 2.10, 2.85 | 1.30, 1.74, 2.86 |
| C$_{54}$H$_{18}^+$ | 1.05, 2.40 | 1.06, 2.44 |

For C$_{54}$H$_{18}^+$ the library's RF rate matches Malloci's within 5 % at energies of 4 to 10 eV. For
C$_{24}$H$_{12}^+$ it does not (the library's weak 0.58 eV band is about 27 times weaker than Malloci's 0.60 eV
one, perhaps because the calculation used the neutral's geometry with no Jahn-Teller distortion, and its
2.86 eV level has a different strength). The lowest strong level of the library is at 1.30 eV
for C$_{24}$ and 1.26 eV for C$_{32}$, close to the measured 1.31 and 1.1 to 1.27 eV.

```{figure} ../../_static/pah_photophysics/02-fields-absorption/rf_levels.png
:width: 100%
:alt: Cross section per carbon of C24H12+ and C54H18+ below 3.5 eV from the library and from Malloci et al., with the levels read off each.

The cross section per carbon below 3.5 eV for the library (compact) and Malloci et al. (2007), and the levels read
off each (marks at the top: blue for the library, grey for Malloci et al.).
```

The check that decides whether the levels can drive RF in the population fails, however, because the rate
changes abruptly between neighbouring sizes. Where RF matters, the RF rate steps by up to a factor 7
between neighbouring library sizes: a band that sits below 1 eV in some isomers dominates the rate even when its
weight is small. **The population's RF therefore stays off**, and `rf_levels="uvlib"` is an opt-in. What
would settle it is in {doc}`open-questions`.

## Other cross sections

The default is one of several, selected by `Params.uv_cross_section`:

| Option | What it is | Use |
|---|---|---|
| `octopus_library` | the default: mixed structure, neutrals shifted by 0.4 eV | everything |
| `octopus_library_compact` | the same with the compact molecules only | comparison |
| `octopus_library_tdlda` | TD-LDA band positions, mixed structure | comparison |
| `octopus_library_tdlda_compact` | TD-LDA positions, compact family | comparison |
| `malloci_average` | the average per carbon of a set of Malloci et al. (2007) molecules between 5 and 30 eV, and Li & Draine's cross section outside (the choice of Berné et al. 2022) | deprecated; reproduction |
| `li_draine` | Li & Draine (2001) and Draine & Li (2007): a size-dependent graphite-like continuum plus bands, anions with the neutral's table | deprecated; reproduction |

The two deprecated values raise a `DeprecationWarning` when a `Params` is built with them and are to be
removed. The functions behind them stay, because the reproductions of published models call them directly:
`photo.sigma_li_draine` and `photo.sigma_malloci_average` (which jumps by 37 to 54 % at 5 eV and by $-31$ % at
30 eV where it hands over to Li & Draine), `photo.sigma_malloci_molecule` for one Malloci et al. molecule at its
own size, and `photo.sigma_amespahdb`, the AmesPAHdb suite's form (the near-infrared Gaussians of Mattioda et
al. 2005 on a Li & Draine continuum), which is slightly negative for ions at 0.64 to 0.65 eV, as in that suite.

## Parameters

| Parameter | Default | What it does |
|---|---|---|
| `Params.uv_cross_section` | `"octopus_library"` | the cross section, from the table above |
| `Params.sigma_scale` | 1.0 | a factor on every cross section (a sensitivity test) |
| `Params.nir_ions` | `"octopus"` | the ions' absorption below 1.8 eV: the library's own; `"dl07"` takes Draine & Li (2007)'s near-infrared law for ions instead (their eq. 2 continuum and the Drude terms of their eq. 1 that reach there), `"cut_1p1"` none below 1.12 eV. Both are brackets. Over 1.12 to 1.80 eV the laboratory gives coronene⁺ an oscillator strength of about $10^{-2}$ (range $6\times10^{-3}$ to $3\times10^{-2}$: neon and argon matrices, Ehrenfreund et al. 1992 Table 3 and Mattioda et al. 2005, agree, and the gas phase of Bréchignac & Pino 1999 is within 1.5×), so the library (0.061) is 2 to 10× high there; pyrene⁺ about $8\times10^{-3}$ ($4\times10^{-3}$ to $1.5\times10^{-2}$), the library's 0.014 at the top; C₄₀ to C₅₀ ions 0.03 to 0.26 (Mattioda et al. 2005, lower limits), between the library (C₄₂⁺ 0.23) and `"dl07"` (2 to 4× low). Neither law fits every size |
| `Params.kshell` | `"auger"` | carbon 1s absorption: `"auger"` gives each absorption its photoelectron and Auger electrons, to 10 keV; `"single"` treats it like valence absorption, to 500 eV |
| `Params.rf_levels` | `"malloci07"` | source of the RF levels: `"malloci07"` (the baseline's named parents only, so no RF in the population), `"uvlib"` (the library, opt-in) or `"none"` |
| `Environment.teff_k` | 15 000 | Kurucz temperature; `None` selects the Draine field |
| `Environment.field_e_min_ev` | 0.5 | lowest photon energy the field reaches (population) |
| `Environment.field_e_max_ev` | 13.6 | cut of a stellar field; raise it to let EUV in |
| `Environment.optical_isrf` | 1.0 | old-star light of the Draine field, in solar-circle units, not scaled by $G_0$ |
