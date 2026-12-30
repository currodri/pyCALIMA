(physics-charging-cm20)=
# Charging of THEMIS amorphous carbon (`cm20`, `ac`, `ach`, `acx`)

Charging, photoemission, and photoelectric heating of H-poor (`cm20`, `ac`),
H-rich (`ach`), and tracked-hydrogen (`acx<E_g>`) amorphous carbon grains in
CALIMA, together with the DustEM v4.3 benchmark and the PAH–grain seam.

The {cite:t}`mpcm20-WeingartnerDraine2006` (WDB06) charging pipeline
(`models/dust_charge/wdb06_yields.py`, `rt_group_charging.py`,
`charging_isrf_tables.py`; see {doc}`charging-heating`) supports amorphous
carbon materials in addition to `graphite` and `silicate`:

- **`cm20`**: H-poor amorphous carbon (`a-C`, $E_g \simeq 0.1\,\mathrm{eV}$) of
  the THEMIS CM20 grains {cite:p}`mpcm20-Jones2013`, charged exactly as DustEM
  v4.3 charges it (`CHRG_CM20.DAT`; `PE_CURRENT` and `GAS_CURRENTS` in
  `DM_zdist.f90`; DustEM user guide, App. B). Kept as the DustEM benchmark.
- **`ac`**: CALIMA's default aromatic amorphous carbon carrier (`themis_ac` in
  the two-moment GSD; {doc}`/physics/gsd/charging-and-disruption`), which
  departs from DustEM where laboratory measurements require it.
- **`ach`** and **`acx<E_g>`**: H-rich aliphatic `a-C:H` ($E_g = 2.5\,\mathrm{eV}$)
  and intermediate band-gap carriers for tracked grain hydrogen
  ({doc}`carbon-optics`, {doc}`grain-hydrogen`).

Every WDB06 product available for graphite and silicate—RT-group tables
(`charging_model='WDB06rt'`), uniform-ISRF tables
(`charging_model='WDB06isrf'`), photoelectric heating, recombination cooling,
Coulomb focusing factors, and grain-assisted ion recombination—exists for all
four amorphous carbon materials. The `cm20` benchmark constants require the
DustEM release (`$CALIMA_DUSTEM_DIR`, dataset `dustem-themis-cm20` in
`data/registry.toml`), as do the THEMIS optics ({doc}`carbon-optics`).

## The DustEM benchmark material (`cm20`)

Only the ingredients below differ from WDB06 graphite ({doc}`charging-heating`).

### Thresholds

With bulk work function $W = 4.75\,\mathrm{eV}$, the ionisation potential and
electron affinity of a spherical grain of radius $a$ and charge $Z$ are
(`ionisation_potential`, `cm20_electron_affinity`):

$$
{\rm IP}(Z) = W + \left(Z + \frac{1}{2}\right)\frac{e^2}{a} + A_C, \qquad
{\rm EA}(Z) = W - E_{\rm bg}(a) + \left(Z - \frac{1}{2}\right)\frac{e^2}{a} - A_C,
$$ (eq-mpcm20-ip)

where the aromatic correction (`aromatic_correction`, DustEM's `p_6`) is

$$
A_C = \frac{e^2}{2a}\left(\frac{\pi a}{2 a_R} - 1\right), \qquad a_R = \frac{a}{2},
$$ (eq-mpcm20-ac)

representing the electrostatic energy required to remove an electron from the
largest aromatic domain, modelled as a conducting disk of radius $a_R$.
Equation {eq}`eq-mpcm20-ac` replaces the
{cite:t}`mpcm20-WeingartnerDraine2001` (WD01) term
$(Z + 2)(0.3\,\text{Å}/a)\,e^2/a$ ({eq}`eq-mpchg-ipv` on
{doc}`charging-heating`) and becomes large for sub-nm grains: a neutral
$0.4\,\mathrm{nm}$ grain has ${\rm IP} = 10.4\,\mathrm{eV}$, compared with
$6.7\,\mathrm{eV}$ for WD01 graphite. The band gap follows the
{cite:t}`mpcm20-Jones2012` size law used by DustEM,
$E_{\rm bg}(a) = 0.2\,(5\,\mathrm{nm}/a - 1)\,\mathrm{eV}$ clamped to
$[0.1, 2.5]\,\mathrm{eV}$ (`cm20_band_gap`). Below $a \simeq 1\,\mathrm{nm}$,
the electron affinity of the lowest charges becomes negative.

$Z_{\rm min}$ uses DustEM's $U_{\rm ait}$ (identical to WD01 carbon,
`most_negative_charge_cm20`), and $Z_{\rm max}$ uses {eq}`eq-mpchg-zmax` with
$W = 4.75\,\mathrm{eV}$. Inner-shell thresholds substitute $W \to I_{i,s}$ in
{eq}`eq-mpcm20-ip`, as WDB06 do for graphite.

### Band photoemission

Below $20\,\mathrm{eV}$, `cm20` uses the band photoelectric yield of
{cite:t}`mpcm20-Kimura2016` (eq. A12, `cm20_band_yield`):

$$
Y = y_2\,\min(y_0 y_1, 1), \qquad
y_0 = \frac{1}{2}\left(1 - \sqrt{1 - \frac{e_2}{e_t}}\right),
$$ (eq-mpcm20-yield)

$$
y_1 = \frac{\left(1 + \sqrt{1 - e_2/e_t}\right)\alpha^2(1 - e^{-\alpha}) + w(\alpha)(\alpha - \beta)}{\alpha - \beta + 1}\,\frac{(\beta/\alpha)^3}{w(\beta)},
\qquad w(x) = x^2 - 2x + 2(1 - e^{-x}),
$$ (eq-mpcm20-y1)

where $y_2$ and the mean kinetic energy at infinity $e_2$ of escaping electrons
come from WD01's parabolic distribution, $e_t = e_2 + h\nu - \Theta$ is the
electron's mean energy inside the grain, $\beta = \tfrac{3}{4} Q_{\rm ext}$
(from `themis_optics`), and $\alpha = \beta + a / l_e(e_t)$ with the universal
escape-length fit $l_e(E) = 143\,E^{-2} + 0.054\,E^{1/2}\,\mathrm{nm}$ ($E$ in
$\mathrm{eV}$; DustEM's `p_le`). $Q_{\rm abs}$ and $Q_{\rm ext}$ are tabulated
once per radius from $1\,\mathrm{eV}$ to $20\,\mathrm{keV}$
(`_cm20_efficiencies`), combining the DustEM tables, Mie scattering on
{cite:t}`mpcm20-Henke1993` optical constants below $0.04\,\mu\mathrm{m}$, and
anomalous diffraction above size parameter $x = 2\times 10^4$.

Between $20$ and $50\,\mathrm{eV}$, the product $y_0 y_1$ from
{eq}`eq-mpcm20-yield`–{eq}`eq-mpcm20-y1` is blended linearly in $\ln(h\nu)$ to
WDB06's atomic band yield (their eq. 9 with the Watson factor); above
$50\,\mathrm{eV}$, the channels follow WDB06 (inner shells, Auger, and
secondary electrons) using graphite's constants (WDB06 eq. 12 $l_e$,
$\epsilon = 117\,\mathrm{eV}$) at the CM20 density
$\rho = 1.6\,\mathrm{g\,cm^{-3}}$ and carbon number density
($X_{\rm H} = E_g / 4.3$, {cite:t}`mpcm20-Jones2012`).

Photodetachment uses WD01's cross section ({eq}`eq-mpchg-spd`) with
${\rm EA}(Z+1)$ from {eq}`eq-mpcm20-ip` and the {cite:t}`mpcm20-vanHoof2004`
$E_{\rm min}$. Because ${\rm EA}$ falls below $1\,\mathrm{eV}$, the
UV-background kernels of a `cm20` table start at $0.1\,\mathrm{eV}$ (versus
$1\,\mathrm{eV}$ for graphite and silicate) so that optical and near-IR
photons photodetach negative grains.

### Collisions

The electron sticking coefficient is
$s_e = \tfrac{1}{2}(1 - e^{-a/\bar{l}_e})$ with no PAH factor and $s_e = 0$ at
$Z_{\rm min}$ (`cm20_sticking`). As in DustEM, $\bar{l}_e = \langle 1/l_e \rangle^{-1}$
is averaged over the band photoemission rate once per radius in the
{cite:t}`mpcm20-Mathis1983` field (depending on field shape only), and the
sticking at charge $Z$ takes $\bar{l}_e$ evaluated at charge $Z - 1$ (rounded to
an integer). A `cm20` table stores $s_e$ at its potential nodes (format 4).

Ions stick with $s_i = 1$ with {cite:t}`mpcm20-DraineSutin1987` (DS87) focusing
({eq}`eq-mpchg-jcoll`). Autoionisation cooling vanishes at $Z_{\rm min}$
because DustEM's $s_e = 0$ there (and ${\rm EA}(Z_{\rm min})$ can be negative).
Hot-gas terms (gas-electron secondaries, electron pass-through, and ion charge
transfer; {cite:t}`mpcm20-DraineSalpeter1979`, DS79) use graphite constants at
$\rho = 1.6\,\mathrm{g\,cm^{-3}}$.

## CALIMA's amorphous carbon (`ac`): the default

While `cm20` reproduces DustEM v4.3 for benchmarking, the default aromatic
carbon carrier in CALIMA's GSD (`themis_ac` $\to$ `ac`) retains CM20's bulk
density and high-energy WDB06 channels but updates five ingredients where
laboratory measurements contradict DustEM's prescriptions.

:::{admonition} Choice: Five departures of `ac` from DustEM's `cm20`
:class: calima-choice

1. **Extended Kimura yield (`eK16`):** Replaces {eq}`eq-mpcm20-yield`–{eq}`eq-mpcm20-y1`
   with the extended Kimura model of {cite:t}`mpcm20-Hrodmarsson2025` (Sect. 4,
   `ek16_band_yield`), validated against neutral and cationic PAH
   photoionisation. The internal electron energy uses the nascent parabolic
   mean $E_t = E_{2i} + {\rm IE}_x$ with $E_{2i} = \Theta / 2$ (rather than the
   escaping mean $e_2$), and the electron–grain interaction is
   $E_x = -(Z + 1 + c_x)e^2/a$ with $c_x = 0.15$. For neutral perylene in the
   {cite:t}`mpcm20-Mathis1983` field with {cite:t}`mpcm20-DraineLi2007`
   absorption and WD01's IP ($W = 4.4\,\mathrm{eV}$), `eK16` gives a peak
   photoelectric efficiency of $1.64\%$ (matching the paper's $\sim 1.5\%$),
   versus $1.04\%$ for DustEM 4.3 (`tests/test_cm20_charging.py`).
2. **Ionisation thresholds without $A_C$:** DustEM's $A_C$ ({eq}`eq-mpcm20-ac`)
   overpredicts small-grain ionisation potentials by $1.5\text{–}3.6\,\mathrm{eV}$
   ({numref}`tbl-mpcm20-ip-bench`). Using WD01's eq. 2 ({eq}`eq-mpchg-ipv`)
   with $W = 4.75\,\mathrm{eV}$ (measured `a-C` value of
   {cite:t}`mpcm20-FeuerbacherFitton1972`, via {cite:t}`mpcm20-Kimura2016`,
   inside the $4.05\text{–}4.77\,\mathrm{eV}$ soot range of
   {cite:t}`mpcm20-Ouf2016`) and radii at $1.6\,\mathrm{g\,cm^{-3}}$ matches
   measured ionisation energies within $0.55\,\mathrm{eV}$ (only cage-like
   $\mathrm{C_{60}}$ sits $1.3\,\mathrm{eV}$ above every spherical formula).
3. **Electron affinity with optical size-limited gap:** Uses
   ${\rm EA}(Z) = W - E_{\rm lim}(a) + (Z - \tfrac{1}{2})e^2/a$ (dropping
   $A_C$). For $a \ge 1\,\mathrm{nm}$,
   $E_{\rm lim} = 0.75\,\mathrm{eV}\,(1\,\mathrm{nm}/a)^{1.06}$ (`ac_band_gap`;
   {doc}`carbon-optics`), matching the gap law required to reproduce `Q_CM20`
   at $1\text{–}10\,\mathrm{nm}$ and shifting ${\rm EA}$ by
   $-0.06\text{ to }+0.10\,\mathrm{eV}$ at $1\text{–}5\,\mathrm{nm}$. Below
   $1\,\mathrm{nm}$, `ac` retains DustEM's $E_{\rm bg}$, which remains closer
   to measured small-PAH affinities (pyrene $0.86$ vs. $0.41\,\mathrm{eV}$;
   coronene $1.37$ vs. $0.47\,\mathrm{eV}$) than WD01's eq. 4
   ($1.8\text{–}2.2\,\mathrm{eV}$).
4. **Electron sticking:** Replaces DustEM's field-averaged photoelectron
   $\bar{l}_e$ with WD01's eqs. 27–30 ($l_e = 1\,\mathrm{nm}$ with the PAH
   factor; {doc}`charging-heating`), which reflects thermalisation of an
   incoming electron and lies within an order of magnitude of the anthracene
   measurement of {cite:t}`mpcm20-Moustefaoui1998`. $Z_{\rm min}$ and
   autoionisation cooling likewise follow WD01 graphite.
5. **Recomputed CM20 optics:** Uses the recomputed CM20 efficiency tables
   ({doc}`carbon-optics`), fixing the broken DustEM `Q_CM20.DAT` entries above
   $a \gtrsim 0.9\,\mu\mathrm{m}$, with UV-background kernels starting at
   $0.1\,\mathrm{eV}$.
:::

:::{table} Ionisation potentials ($\mathrm{eV}$) of carbonaceous clusters and PAH ions compared against `ac` (WD01 eq. 2, $W = 4.75\,\mathrm{eV}$) and DustEM `cm20` ({eq}`eq-mpcm20-ip`–{eq}`eq-mpcm20-ac`; `tests/test_cm20_charging.py`).
:name: tbl-mpcm20-ip-bench

| Species | $N_{\rm C},\ Z$ | Measured [$\mathrm{eV}$] | `ac` [$\mathrm{eV}$] | `cm20` (DustEM) [$\mathrm{eV}$] |
|---|---:|---:|---:|---:|
| Pyrene | $16,\ 0$ | $7.43$ | $7.39$ | $10.99$ |
| Coronene | $24,\ 0$ | $7.29$ | $6.99$ | $10.20$ |
| $(\mathrm{coronene})_5$ ({cite:t}`mpcm20-Joblin2017`) | $120,\ 0$ | $6.45$ | $5.94$ | $7.94$ |
| $\mathrm{C_{30}^+}$ ({cite:t}`mpcm20-Wenzel2020`) | $30,\ +1$ | $10.2$ | $10.23$ | $13.03$ |
| $\mathrm{C_{48}^+}$ ({cite:t}`mpcm20-Wenzel2020`) | $48,\ +1$ | $9.1$ | $9.36$ | $11.83$ |

:::

Comparing `ac` against DustEM in its default WNM gas
(`check_cm20_dustem.py --material ac`; {numref}`tbl-mpcm20-ac-vs-dustem`),
sub-nm to few-nm grains charge more positively and heat the gas
$1.4\text{–}2.8\times$ more efficiently owing to lower thresholds and the
`eK16` yield (partially offset by higher electron sticking). Above
$\sim 10\,\mathrm{nm}$, the heating efficiency agrees with DustEM to within a
few per cent, while the largest grains follow the recomputed optics that
replace DustEM's corrupted `Q_CM20.DAT` table.

:::{table} Equilibrium charge and photoelectric heating of `ac` versus DustEM v4.3 in the default WNM cell (`check_cm20_dustem.py --material ac`).
:name: tbl-mpcm20-ac-vs-dustem

| $a$ [$\mathrm{nm}$] | $\langle Z \rangle$ DustEM | $\langle Z \rangle$ `ac` | $J_{\rm pe}$ / DustEM | $H_{\rm pe}/P_{\rm abs}$ / DustEM |
|---:|---:|---:|---:|---:|
| $0.4$ | $0.13$ | $0.38$ | $3.2$ | $1.43$ |
| $0.88$ | $0.79$ | $1.19$ | $2.7$ | $2.8$ |
| $1.3$ | $1.61$ | $2.01$ | $2.3$ | $2.3$ |
| $4.2$ | $7.6$ | $8.5$ | $1.47$ | $1.35$ |
| $14$ | $24.5$ | $28.9$ | $1.12$ | $0.97$ |
| $144$ | $119$ | $145$ | $1.13$ | $0.99$ |
| $1021$ | $-119$ | $-151$ | $0.93$ | $1.01$ |
| $4900$ | $-2226$ | $-3322$ | $0.45$ | $0.50$ |

:::

## CALIMA's H-rich `a-C:H` (`ach`)

The aliphatic carbon carrier (`a-C:H`, $E_g = 2.5\,\mathrm{eV}$,
$\rho = 1.33\,\mathrm{g\,cm^{-3}}$) is charged as `ach`, which modifies `ac`
with the polymeric `a-C:H` thresholds measured by {cite:t}`mpcm20-Schaefer1993`
using photoelectron-yield spectroscopy:

- **Work function:** $2.6\,\mathrm{eV}$ (vacuum to Fermi level) for the most
  polymeric film ($\sim 40\%$ H, $14\%$ $sp^2$), rising toward graphite's
  $\sim 4.5\,\mathrm{eV}$ as $sp^2$ grows to $37\%$.
- **Bulk ionisation energy:** Valence-band top lies $2\,\mathrm{eV}$ below the
  Fermi level, giving ${\rm IE}_{\rm bulk} = 4.6\,\mathrm{eV}$, used in place
  of $W$ in WD01's eq. 2 ({eq}`eq-mpchg-ipv`).
- **Electron affinity:** The yield onset tracks optical absorption, placing the
  conduction band at the vacuum level ("incipient negative electron affinity"):
  $\chi = 0$ and ${\rm EA}(Z) = \chi + (Z - \tfrac{1}{2})e^2/a$.

The $2.6\,\mathrm{eV}$ defect-band onset (from $10^{20}\text{–}10^{21}\,\mathrm{cm^{-3}}$
mid-gap states, $\sim 10^{-3}$ of atoms) is omitted. Because the aliphatic
carrier has higher hydrogen content ($58\%$) than the laboratory films, it is
pinned to the polymeric end of the series. Its optics come from the
{cite:t}`mpcm20-Jones2012` `a-C:H` ($E_g = 2.5\,\mathrm{eV}$) tables
({doc}`carbon-optics`) with the `eK16` yield. In single-cell tests (WNM
$8000\,\mathrm{K}$; CNM $100\,\mathrm{K}$, $n_e = 3\times 10^{-2}\,\mathrm{cm^{-3}}$;
dense $30\,\mathrm{K}$, $n_e = 10^{-3}\,\mathrm{cm^{-3}}$, $G_0 = 10^{-2}$),
`ach` grains charge $10\text{–}20\%$ more positively than `ac` in the WNM and
deliver $1.1\text{–}2\times$ higher photoelectric heating due to stronger
far-UV absorption.

:::{admonition} Open question: Photoelectron partition, $\mathrm{C_{60}}$-like sticking, and intermediate `a-C:H`
:class: calima-open

Three microphysical uncertainties remain open for amorphous carbon charging:

- **Photoelectron kinetic-energy share:** {cite:t}`mpcm20-Hrodmarsson2025`
  measure $0.55\,(h\nu - {\rm IE})$ versus the parabolic $0.5$ retained for
  consistency with $y_2$ ($< 10\%$ effect on heating; their energy-dependent
  partition is stored in `pahchem.photo.PARTITION_NODES`).
- **Large-molecule sticking:** $\mathrm{C_{60}}$ measurements
  {cite:p}`mpcm20-Viggiano2010` imply $s_e \approx 0.8$ for $N_{\rm C} \gtrsim 60$,
  above both WD01 ($\sim 0.2$) and DustEM ($\sim 0.1$).
- **Intermediate-H `a-C:H`:** {cite:t}`mpcm20-Schaefer1993` report work
  functions only at the ends of their $sp^2$ series ($2.6\text{–}4.5\,\mathrm{eV}$),
  leaving intermediate hydrogen fractions unmeasured.
:::

## Tracked hydrogen: intermediate `a-C(:H)` (`acx<E_g>`)

When tracked grain hydrogen is active ({doc}`grain-hydrogen`), covalent carbon
bins ($1\text{–}53\,\mathrm{nm}$) carry a grain-specific H/C ratio that maps to
a bulk band gap $E_g$ at each radius ({doc}`carbon-optics`), requiring charging
materials intermediate between `ac` ($0.1\,\mathrm{eV}$) and `ach`
($2.5\,\mathrm{eV}$). `wdb06_yields.acx_label(E_g)` generates these entries on
first use.

:::{admonition} Choice: Labelled interpolation assumptions for `acx<E_g>`
:class: calima-choice

Because {cite:t}`mpcm20-Schaefer1993` vary $sp^3$ at fixed $\sim 40\,\mathrm{at\%}$
H (which does not map onto {cite:t}`mpcm20-Jones2012`'s coupled H/$sp^2$
band-gap scale), intermediate `acx<E_g>` materials rest on four explicit
**labelled assumptions**:

- **Bulk ionisation energy:** Linear in $E_g$ from $4.75\,\mathrm{eV}$ (`ac`)
  to $4.6\,\mathrm{eV}$ (`ach`).
- **Electron affinity:** ${\rm EA}(Z) = {\rm IE}_{\rm bulk} - E_{\rm mob} + (Z - \tfrac{1}{2})e^2/a$,
  where the mobility gap $E_{\rm mob}$ rises linearly in $E_g$ from the
  size-limited optical gap $\max(E_g, E_{\rm lim}(a))$ at `ac` to
  ${\rm IE}_{\rm bulk}$ at `ach` (recovering $\chi = 0$).
- **Optics:** {cite:t}`mpcm20-Jones2012` tables at $E_g$ with effective-gap
  size interpolation, density, and $X_{\rm H}$ ({doc}`carbon-optics`).
- **Yield and channels:** Identical to `ac` (`eK16` yield, WD01 sticking,
  graphite high-energy channels above $20\,\mathrm{eV}$).

At $E_g = 2.5\,\mathrm{eV}$ the tables match `ach` identically; at
$0.1\,\mathrm{eV}$ the thresholds match `ac` and only the optics differ
(Jones tables vs. `Q_CM20`).
:::

## The PAH / grain seam

In the PAH-size bins ($N_{\rm C} = 20\text{–}400$), aromatic carbon is charged
with `pycalima.pahchem`'s molecule-resolved PAH tables (`pahchem.group_tables`;
{doc}`/physics/pah-photophysics/charge-balance`), whereas above $N_{\rm C,max}$
the same carbon is charged as `ac` ({doc}`/physics/gsd/pah-seam-and-kernels`).
`diagnostics/gsd/check_pah_grain_seam.py` compares both at each bin's mean
$N_{\rm C}$ (60 PAHdb v4.00 molecules per bin with `pahchem`'s calibrated
thresholds; `results/carbon_plan/check_pah_grain_seam.txt`):

- **Heating per C atom:** PAH tables heat the gas $0.9\text{–}2.7\times$ as
  much as `ac` in bin 1 ($N_{\rm C} = 20\text{–}42$) and $1.9\text{–}3.6\times$
  in bins 2–4, peaking in WNM and PDR cells.
- **Charge in illuminated gas:** In WNM and PDR cells, PAHs are less positive
  than `ac` in every bin (PDR $\langle Z \rangle = +0.32\text{ to }+0.63$ vs.
  $+0.63\text{ to }+1.47$).
- **Anions in CNM and dense gas:** Bins 2–4 carry $40\text{–}75\%$ anions
  (vs. $22\text{–}37\%$ for `ac`), while bin 1 stays mostly neutral
  ($2\text{–}6\%$ anions vs. $17\text{–}25\%$).

Bisecting the evolution of `pahchem` on bin 2
(`results/carbon_plan/seam_attribution/`; {numref}`tbl-mpcm20-seam-attr`) shows
how each physics update narrowed the heating gap from the earlier
$4.5\text{–}7.5\times$ ratio and shifted dense-gas anions from $0.2\%$ to
$62\%$. With raw uncalibrated PAHdb thresholds (`--raw-thresholds`), the
heating ratio is $1.1\text{–}4.0$ and dense-gas anions are $4\text{–}72\%$.

:::{table} Attribution of PAH–grain seam changes on bin 2 across `pycalima.pahchem` updates (`results/carbon_plan/seam_attribution/`).
:name: tbl-mpcm20-seam-attr

| `pahchem` physics update | WNM heating change | Dense-gas anions |
|---|---|---|
| Review fixes (`54fabe7`) | $-7\%$ | $0.2\%$ |
| Valence photodetachment of anions (`87c4b7b`) | $-51\%$ (PDR $-13\%$) | $0.2\%$ |
| Associative detachment by H restricted to dehydrogenated anions (`1985d5d`) | — | $0.2\% \to 58\%$ |
| UV cross section: {cite:t}`mpcm20-LiDraine2001` $\to$ {cite:t}`mpcm20-Malloci2007` $\to$ Octopus library | $-10\text{ to }-19\%$ (all cells) | $53\% \to 49\%$ |
| Measured threshold calibration (`population.CALIBRATED_SHIFTS`) | $-2\text{ to }-20\%$ | $\to 62\%$ |

:::

The dense-gas anion fraction hinges on a single laboratory choice: associative
detachment by H ($7.8\times 10^{-10}\,\mathrm{cm^3\,s^{-1}}$,
{cite:t}`mpcm20-Demarais2012`) is measured only on dehydrogenated anions, so
`pahchem` disables it on intact PAHs by default (`associative_detachment="dehydrogenated"`).
Enabling it on all anions (`"all"`) returns bin 2 to $0.2\%$ anions in dense
gas without altering heating in illuminated cells.

Swapping individual physical ingredients from the PAH side into `ac` in a
four-state chain at $N_{\rm C} \approx 63$ (evaluated prior to valence
detachment and threshold calibration; {numref}`tbl-mpcm20-seam-decomp`)
isolates the physical drivers of the residual seam:

:::{table} Multiplicative impact on `ac` photoelectric heating when swapping individual PAH ingredients into `ac` at $N_{\rm C} \approx 63$ (pre-valence-detachment baseline).
:name: tbl-mpcm20-seam-decomp

| Ingredient | WNM | CNM | PDR |
|---|---:|---:|---:|
| Electron capture | $2.8$ | $1.7$ | $2.2$ |
| Energy per photoelectron | $1.6$ | $1.9$ | $1.3$ |
| Photoabsorption cross section | $1.13$ | $1.45$ | $1.16$ |
| Yield per absorbed photon | $1.06$ | $1.18$ | $1.07$ |
| Ion and anion channels (associative detachment, mutual neutralisation, charge transfer) | $1.0$ | $0.87$ | $0.99$ |

:::

Laboratory constraints on each ingredient explain why the seam is physical
rather than purely numerical:

- **Thresholds:** Calibrated `pahchem` medians (EA $+0.37\,\mathrm{eV}$,
  ${\rm IP}_1 + 0.60\,\mathrm{eV}$, ${\rm IP}_{2,3} + 0.64\,\mathrm{eV}$;
  {doc}`/physics/pah-photophysics/photoionisation`) lie within
  $0.1\,\mathrm{eV}$ of `ac`'s ${\rm IP}_1$ in bins 1–3 ($0.7\,\mathrm{eV}$
  below in bin 4).
- **Cation recombination:** Measured $300\,\mathrm{K}$ rates for
  $N_{\rm C} = 6\text{–}16$ (`pah_electron_recombination.csv`) span
  $0.3\text{–}4.1\times 10^{-6}\,\mathrm{cm^3\,s^{-1}}$; `ac` (WD01 sticking)
  gives $1.1\text{–}2.1\times 10^{-6}\,\mathrm{cm^3\,s^{-1}}$ (within $2\times$),
  whereas {cite:t}`mpcm20-BakesTielens1994` with unit sticking was
  $3\text{–}30\times$ too high (now replaced by `lab_cold` in `pahchem`).
- **Neutral attachment:** $\mathrm{C_{60}}$ {cite:p}`mpcm20-Viggiano2010` gives
  $s_e \approx 0.8$, close to `pahchem`'s statistical limit ($\approx 1$ above
  $N_{\rm C} \approx 50$) and $4\times$ WD01's $0.19$.
- **Geometry:** Planar PAH discs of radius $0.9\sqrt{N_{\rm C}}\,\text{Å}$
  have $1.3\times$ ($N_{\rm C} = 63$) to $2.4\times$ ($N_{\rm C} = 400$) the
  geometrical cross section of compact `ac` spheres—an intrinsic structural
  difference between planar molecules and 3D grains.
- **Associative detachment:** Measured on PAH anions
  ($7.8\times 10^{-10}\,\mathrm{cm^3\,s^{-1}}$, $\pm 50\%$,
  {cite:t}`mpcm20-Demarais2012`) and absent from the bulk grain model.

## Gas-electron secondaries: energy threshold

:::{admonition} Choice: Enforcing $E_0 > \max(W, E_s)$ in DS79 gas-electron secondary emission
:class: calima-choice

During the `cm20` DustEM audit, CALIMA's DS79 gas-electron secondary yield
(`gas_secondary_yield_at`, shared by every material) was found to require only
$E_0 > W$ for the impinging electron. Because a secondary excited from the
Fermi level must overcome both $W$ and the Coulomb barrier
$E_s = (Z+1)e^2/a$ while the primary supplies $E_0 + W$, escape requires
$E_0 > \max(W, E_s)$—a condition not enforced by DS79's escape factor
$(1 + E_s^2/8)^{-1/2}$. CALIMA now enforces $E_0 > \max(W, E_s)$ and starts
thermal quadrature (`_thermal_nodes`) at that threshold.

The barrier condition binds for small, positively charged grains (e.g.
$Z \ge 4$ at $1.3\,\mathrm{nm}$), modifying only the `delta` and `E_bar` planes
of RT-group tables (photon kernels are unchanged). For a $0.4\,\mathrm{nm}$
graphite grain at $Z = +5$ and $10^4\,\mathrm{K}$, $\delta$ drops $47\times$
(negligible at $\ge 10^6\,\mathrm{K}$). Warm-gas ($8000\text{–}10^4\,\mathrm{K}$)
graphite charges decrease by $1\text{–}7\%$ and photoelectric heating increases
by $1\text{–}20\%$ (e.g. $+20\%$ at $1\,\mathrm{nm}$ for $G_0 = 10$,
$n_e = 7.2\times 10^{-3}\,\mathrm{cm^{-3}}$). Pre-existing tables must be
regenerated via `calima-export --stages dust_charging_rtgroups,dust_charging_isrf`.
:::

:::{admonition} Open question: Deferred features for `cm20` and RAMSES coupling
:class: calima-open

- **Core/mantle structure of large CM20 grains:** Photoelectrons originate
  within $l_e$ of the surface (inside the `a-C` mantle), so the entire grain
  currently inherits the mantle composition.
- **RAMSES material code 3:** The DustEM `cm20` material code (`IP`/`EA` with
  $A_C$ and $E_{\rm bg}$, tabulated $s_e$) is not yet ported into
  `calima/dust_charging_rtgroups.f90`.
:::

## Validation

### Verification against DustEM v4.3

`diagnostics/dust_charge/check_cm20_dustem.py` builds tables for all 25 CM20
radii of DustEM's `GRAIN_J13` ($0.4\,\mathrm{nm}\text{–}4.9\,\mu\mathrm{m}$),
solves the cell in DustEM's default WNM gas ($T = 8000\,\mathrm{K}$,
$n_e = 7.2\times 10^{-3}\,\mathrm{cm^{-3}}$,
$n(\mathrm{H^+}) = 7.08\times 10^{-3}\,\mathrm{cm^{-3}}$,
$n(\mathrm{C^+}) = 1.2\times 10^{-4}\,\mathrm{cm^{-3}}$) under the
{cite:t}`mpcm20-Mathis1983` field ($G_0 = 1$, $1.123$ Habing), and compares
against a fresh `gfortran -O2` build of DustEM (`build_dustem.sh`; the
pre-shipped `ZDIST.RES` is corrupted above $\sim 0.5\,\mu\mathrm{m}$, giving
$\langle Z \rangle \simeq 0$ instead of $-119$ to $-2226$, and has an
uninitialised $l_e$ when no photon exceeds threshold).
{numref}`tbl-mpcm20-dustem` summarises the comparison.

:::{table} Verification of CALIMA `cm20` charging against a fresh DustEM v4.3 build (`GRAIN_J13`, WNM gas, Mathis field; `diagnostics/dust_charge/check_cm20_dustem.py`).
:name: tbl-mpcm20-dustem

| $a$ [$\mathrm{nm}$] | $\langle Z \rangle$ DustEM | $\langle Z \rangle$ CALIMA | $\sigma_Z$ DustEM | $\sigma_Z$ CALIMA | $J_{\rm pe}$ / DustEM | $H_{\rm pe}/P_{\rm abs}$ / DustEM |
|---:|---:|---:|---:|---:|---:|---:|
| $0.4$ | $0.133$ | $0.135$ | $0.361$ | $0.362$ | $0.995$ | $1.005$ |
| $1.3$ | $1.61$ | $1.75$ | $1.00$ | $1.12$ | $0.955$ | $0.945$ |
| $4.2$ | $7.60$ | $7.91$ | $1.85$ | $1.96$ | $0.974$ | $0.958$ |
| $13.6$ | $24.5$ | $25.2$ | $3.20$ | $3.27$ | $0.998$ | $0.984$ |
| $44$ | $67.9$ | $69.8$ | $5.51$ | $5.58$ | $1.006$ | $0.997$ |
| $144$ | $119$ | $124$ | $9.32$ | $9.42$ | $1.018$ | $1.015$ |
| $1021$ | $-119$ | $-106$ | $19.3$ | $19.4$ | $1.026$ | $1.032$ |
| $4900$ | $-2226$ | $-2172$ | $40.9$ | $44.7$ | $1.030$ | $1.032$ |

:::

$P_{\rm abs}$ agrees to $0.3\%$ at every radius, and a direct Python
transcription of DustEM's `PE_CURRENT` reproduces its photoemission rates to
$0.8\%$. Every residual difference in {numref}`tbl-mpcm20-dustem` is accounted
for by physics absent from DustEM or known DustEM bugs:

- **Photo-excited secondaries (WDB06 Sect. 6):** $+1\text{–}3\%$ in
  $J_{\rm pe}$ above $\sim 10\,\mathrm{nm}$ and up to $+0.5\,\sigma_Z$ in
  $\langle Z \rangle$. Switching them off brings $\langle Z \rangle$ within
  $0.1\,\sigma_Z$ and $J_{\rm pe}$ within $1\%$ (`tests/test_cm20_charging.py`).
- **Gas-electron secondaries (DS79):** Make $1\text{–}4\,\mathrm{nm}$ grains
  slightly more positive ($+8\%$ in $\langle Z \rangle$ at $1.3\,\mathrm{nm}$)
  and raise the high-$Z$ tail of $P(Z)$.
- **$J_{\rm gas}$ below $2\,\mathrm{nm}$ ($+15\text{–}19\%$):** DustEM prints
  the electron current using $\bar{l}_e(Z)$ while solving $P(Z)$ with
  $\bar{l}_e(Z - 1)$.
- **Corrupted `Q_CM20.DAT` at $a \gtrsim 0.9\,\mu\mathrm{m}$:** DustEM's table
  has unphysical $Q_{\rm sca} = 15\text{–}670$ below $0.1\,\mu\mathrm{m}$
  (entering {eq}`eq-mpcm20-y1` via $Q_{\rm ext}$) and constant
  $Q_{\rm abs} = 0.840$ across $0.04\text{–}2.95\,\mu\mathrm{m}$ for
  $a \ge 0.45\,\mu\mathrm{m}$.
- **Optical/NIR Mathis field:** CALIMA's `radiation_fields.py`
  ({eq}`eq-mprad-mathis83` on {doc}`radiation`) is $14\text{–}18\%$ brighter
  than DustEM's `ISRF_MATHIS.DAT` at $1\text{–}2\,\mathrm{eV}$ due to the
  $4000\,\mathrm{K}$ dilution factor ($1.65\times 10^{-13}$ vs.
  $\sim 1.0\times 10^{-13}$), affecting only sub-nm anion photodetachment
  ($+7\%$; UV agrees to $0.3\%$).

### Interpolation accuracy along H/C (`acx<E_g>`)

To determine how many band-gap tables RAMSES requires per tracked-hydrogen bin,
linear interpolation in H/C of the tabulated photon and hot-gas arrays
(`rt_group_charging.interpolate_bin_tables`, keeping exact intermediate
${\rm IP}$, ${\rm EA}$, and charge limits) was tested against direct tables at
$E_g \in \{0.25, 0.75, 1.25, 1.75, 2.25\}\,\mathrm{eV}$ for $1.5$, $4$, $12$,
and $30\,\mathrm{nm}$ grains across WNM, CNM, PDR, and dense cells
(`diagnostics/dust_charge/check_acx_interpolation.py`;
{numref}`tbl-mpcm20-acx-interp`). Across the full H/C range, material evolution
changes $\Gamma$ by $16\text{–}44\%$ (largest in CNM and dense gas) and
$\langle Z \rangle$ by up to $20\%$; five band-gap nodes keep every quantity
within $1\%$.

:::{table} Maximum interpolation error along H/C for `acx<E_g>` charging tables across WNM, CNM, PDR, and dense test cells ($a = 1.5\text{–}30\,\mathrm{nm}$; `diagnostics/dust_charge/check_acx_interpolation.py`).
:name: tbl-mpcm20-acx-interp

| Band-gap nodes ($E_g$) | $\Gamma$ (heating) | $\Lambda$ (recombination cooling) | $\lvert\Delta\langle Z \rangle\rvert$ |
|---|---|---|---|
| $0.1,\ 2.5\,\mathrm{eV}$ (2-node endpoints) | $7.3\text{–}9.4\%$ | $3.5\text{–}6.7\%$ | $0.14$ ($1.5\,\mathrm{nm}$) to $2.8$ ($30\,\mathrm{nm}$) |
| $0.1,\ 1.3,\ 2.5\,\mathrm{eV}$ (3 nodes) | $\le 2.6\%$ | $\le 1.8\%$ | $\le 0.73$ |
| $0.1,\ 0.7,\ 1.3,\ 1.9,\ 2.5\,\mathrm{eV}$ (5 nodes) | $\le 0.8\%$ | $\le 0.5\%$ | $\le 0.16$ |

:::

## References

```{bibliography}
:filter: docname in docnames
:keyprefix: mpcm20-
:labelprefix: mpcm20-
```
