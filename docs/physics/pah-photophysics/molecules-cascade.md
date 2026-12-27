(pah-photophysics-molecules-cascade)=
# Molecules, modes and the vibrational cascade

The molecule library (PAHdb v4.00), the harmonic and anharmonic vibrational modes of
each charge and hydrogenation state, the vibrational density of states, and the
microcanonical cascade through which an energised PAH relaxes by infrared emission and
recurrent fluorescence.

A PAH that absorbs an ultraviolet photon, undergoes an electron or ion collision, or
captures an electron converts nearly all of the deposited electronic excitation rapidly
into internal vibrational energy $E$ by internal conversion. Everything CALIMA computes
afterwards—the IR emission spectrum, H and $\mathrm{H_2}$ loss, carbon-skeleton
fragmentation, and the fraction of absorbed starlight returned to the gas—is governed by
a competition between unimolecular rates evaluated microcanonically as functions of $E$.
This page defines the molecular library, the vibrational mode sets, the state-counting
machinery, and the vibrational master equation. Photoabsorption cross sections are
defined on {doc}`absorption`, while dissociation channels are described on
{doc}`hydrogenation` and {doc}`destruction`.

## The molecule library

CALIMA's population model (`pycalima.pahchem.population.library_v400`) is built from the
computational library of the NASA Ames PAH IR Spectroscopic Database, version 4.00
({cite:t}`mc-Ricca2025`; previous computational release {cite:t}`mc-Bauschlicher2018`,
with experimental matrix-isolation spectra and integrated intensity conversions described
in {cite:t}`mc-Mattioda2020`).

:::{admonition} How the NASA Ames PAHdb v4.00 spectra were computed
:class: calima-extra

The NASA Ames PAHdb computational library provides first-principles quantum-chemical
infrared spectra computed mostly with the **B3LYP** hybrid density functional and the
**6-31G\*** Gaussian basis set in the Gaussian 09/16 software suite
({cite:t}`mc-Ricca2025`; a small subset of older or very large entries use `4-31G` or
alternative functionals, recorded explicitly in each entry's metadata). For every
entry, the workflow consists of:

1. **Geometry optimisation** to a stationary point on the adiabatic potential-energy
   surface of a specified net charge $Z$ and spin multiplicity.
2. **Analytic harmonic frequency analysis** (second derivatives of the electronic energy
   yielding normal-mode wavenumbers $\tilde\nu_i$, together with dipole-moment derivatives
   $\partial\boldsymbol{\mu}/\partial Q_i$ yielding fundamental IR absorption intensities
   $I_i$ in $\mathrm{km\,mol^{-1}}$).
3. **Empirical three-range anharmonic scaling** applied to the raw harmonic wavenumbers
   before export so that fundamental band positions match gas-phase experiments (with no
   explicit anharmonic shifts or Fermi-resonance couplings stored in the harmonic XML).

CALIMA's XML reader (`pycalima.pahchem.ames_suite.read_xml`) parses each `<specie>`
record for its atomic coordinates and element types (used to compute a canonical
Weisfeiler–Lehman `bond_graph_hash` and carbon-skeleton `carbon_graph`), net charge
$Z$, peripheral H topological counts (`n_solo` through `n_quintet`, `n_ch2`, `n_ch3`),
electronic-structure method and basis set, total electronic energy `total_e` (in
hartree, for adiabatic ionisation thresholds), already-scaled wavenumbers $\tilde\nu_i$,
and harmonic intensities $I_i$.
:::

Because PAHdb stores wavenumbers $\tilde\nu_i$ already scaled to gas-phase band
positions, **CALIMA uses the frequencies as written** without applying a second scaling
factor or an empirical redshift ({cite:t}`mc-Ricca2025`, {cite:t}`mc-Mackie2018`).
Integrated intensities $I_i$ are converted into fundamental ($v = 1 \to 0$) spontaneous
Einstein $A$ coefficients through the standard relation ({cite:t}`mc-Mattioda2020`, eq. 7
for $S_i$):

$$
A_i^{\rm IR} = 8\pi c_0\,\tilde\nu_i^2\,S_i = \frac{8\pi c_0 \times 10^5}{N_{\rm A}}\,\tilde\nu_i^2\,I_i = 1.2512\times 10^{-7}\,\tilde\nu_i^2\,I_i \qquad [\mathrm{s^{-1}}],
$$ (eq-mc-einstein-a)

where $i$ indexes the vibrational normal mode, $\tilde\nu_i$ [$\mathrm{cm^{-1}}$] is the
mode wavenumber, $I_i$ [$\mathrm{km\,mol^{-1}}$] is the PAHdb integrated molar
intensity, $S_i = 10^5 I_i / N_{\rm A}$ [$\mathrm{cm\,molecule^{-1}}$] is the integrated
line strength per molecule, $c_0$ is the speed of light in vacuum in
$\mathrm{cm\,s^{-1}}$, and $N_{\rm A}$ is Avogadro's constant. In a harmonic oscillator, a
mode holding $v$ quanta emits at rate $v A_i^{\rm IR}$.

:::{admonition} Open question (U8): PAHdb v4.00 frequency scale factors
:class: calima-open

While the XML attributes in PAHdb v4.00 carry the {cite:t}`mc-Bauschlicher2018`
B3LYP/6-31G\* three-range factors ($0.9794$, $0.9691$, and $0.9597$),
{cite:t}`mc-Ricca2025` (Section 2.1) quote $0.975$ ($> 9\,\mu\mathrm{m}$), $0.979$
($4\text{–}9\,\mu\mathrm{m}$), and $0.964$ (C–H stretches, $\sim 3\,\mu\mathrm{m}$)
fitted to 25 gas-phase bands. CALIMA uses the exported wavenumbers verbatim (matching
`AmesPAHdbPythonSuite`), so the model follows the data release; the origin of the minor
scale-factor discrepancy in the XML header remains unclarified upstream.
:::

### Selection funnel and library census

Each **molecule** in CALIMA groups all computed charge states sharing an identical
covalent bond graph (`bond_graph_hash`). The selection funnel from the complete PAHdb
v4.00 XML archive (`10,749` raw records) to the working library is summarised in
{numref}`tbl-mc-funnel`. Where PAHdb contains two entries with the same bond graph and
charge (47 duplicate pairs across the pure C/H H-bearing archive, 40 within the selected
size/charge window), CALIMA retains the lower UID (older verified entry). From $Z=0$,
the contiguous charge ladder is built outward within $-1 \le Z \le +3$, halting at any
gap, mismatched DFT functional/basis between adjacent states (so an unusable anion step
does not discard the cation ladder), or unphysical non-increasing threshold (3 species:
$\mathrm{C_{127}H_{31}}$, $\mathrm{C_{277}H_{45}}$ with $\mathrm{IP}_2 < \mathrm{IP}_1$,
and $\mathrm{C_{212}H_{44}}$ with $\mathrm{EA} > \mathrm{IP}_1$). Species with hydrogen
outside aromatic edges (super-hydrogenated, methylated, or aliphatic side groups) carry a
different bond graph and enter only when `include_superh=True`.

:::{table} Selection funnel from the complete PAHdb v4.00 XML to CALIMA's working library. Counts give individual charge-state XML records and (in the final rows) unique covalent bond-graph molecules vs. total retained charge-state spectra.
:name: tbl-mc-funnel

| Selection stage | Retained count | Notes |
|---|---|---|
| Raw PAHdb v4.00 XML (`<specie>`) | 10,749 records | Complete theoretical database ({cite:t}`mc-Ricca2025`) |
| Pure carbon–hydrogen chemistry | 8,657 records | Excludes N, O, Si, Mg, Fe heterocycles/adducts |
| Hydrogen-bearing ($N_{\rm H} > 0$) | 7,845 records | 812 bare carbon skeletons ($\mathrm{N_H}=0$) linked separately |
| Size & charge window ($21 \le N_{\rm C} \le 384$, $-1 \le Z \le +3$) | 7,636 records | Excludes tiny molecules ($N_{\rm C} \le 20$) and unsupported charges |
| Aromatic-edge only (`include_superh=False`) | 7,428 records | Excludes 208 aliphatic/super-H records (`include_superh=True` keeps all 7,636) |
| Deduplicate `(graph, Z)` + contiguous $(0,+1)$ ladder (QC off) | 1,424 molecules (4,315 spectra) | Drops 1,522 neutral+dication-only skeletons lacking $Z=+1$, 3 inverted ladders |
| Default library after spectral QC (`qc="drop"`, no super-H) | **1,417 molecules (4,294 spectra)** | Drops 10 corrupted records (7 molecules; {numref}`tbl-mc-qc-dropped`); 19 retain bare skeletons |
| Extended library with super-H (`include_superh=True`, `qc="drop"`) | **1,445 molecules (4,388 spectra)** | Adds 28 aliphatic/super-H molecules (94 spectra); 29 retain bare skeletons |

:::

The **default library** therefore comprises **1,417 unique molecules** (spanning
$22 \le N_{\rm C} \le 268$, including 57 odd-$N_{\rm H}$ radicals and 19 with PAHdb bare
carbon skeletons; {numref}`fig-mc-census`) represented by **4,294 charge-state spectra**;
enabling `include_superh=True` expands this to **1,445 unique molecules** represented by
**4,388 charge-state spectra**. Because every retained molecule contributes at least a
neutral ($Z=0$) and a monocation ($Z=+1$) spectrum, the $Z=0$ and $Z=+1$ rows in
{numref}`tbl-mc-census` each equal the number of unique molecules (`1,417` and `1,445`),
while the column totals (`4,294` and `4,388`) count **charge-state spectra summed over all
five charges**.

:::{table} Census of charge-state spectra in CALIMA's PAHdb v4.00 library (`library_v400`, `qc="drop"`). Every retained molecule possesses both $Z=0$ and $Z=+1$; the total counts individual `(molecule, Z)` spectra across all charges.
:name: tbl-mc-census

| Charge $Z$ | Spectra (default) | Spectra (with super-H) |
|---|---:|---:|
| $-1$ | 715 | 725 |
| $0$ (equals unique molecules) | 1,417 | 1,445 |
| $+1$ (equals unique molecules) | 1,417 | 1,445 |
| $+2$ | 738 | 766 |
| $+3$ | 7 | 7 |
| **Total charge-state spectra** | **4,294** | **4,388** |

:::

:::{figure} ../../_static/pah_photophysics/01-molecules-cascade/census.png
:name: fig-mc-census
:width: 80%
:alt: Histogram of the number of library molecules against the number of carbon atoms, stacked by the highest charge computed.

Number of unique molecules in CALIMA's default PAHdb v4.00 library as a function of
carbon number $N_{\rm C}$, stacked by the highest contiguous charge state available in
the database. The sharp peak at $N_{\rm C} = 94$ alone contains 218 structural isomers.
:::

### Quality control of the PAHdb spectra

Direct inspection of the raw PAHdb v4.00 XML file confirms that a handful of records in
the upstream release contain unphysical single-mode spikes—not an artefact of CALIMA's
XML parser (`ames_suite.read_xml`). Auditing the XML `<method>` field verifies that all
ten flagged records (including the two even-electron dications UID 4434 and UID 6294)
come from unrestricted `UB3LYP/6-31G*` calculations where electronic wavefunction symmetry
breaking or near-degenerate SCF/Hessian instabilities produce artificial charge
sloshing along one or more normal coordinates and inflate dipole derivatives
$\partial\boldsymbol{\mu}/\partial Q$ by orders of magnitude ({cite:t}`mc-Bauschlicher1999`).
Left unchecked in a microcanonical cascade, a single spurious mode carries 39–83 % of
the energy radiated after a 10 eV photon absorption—for example inflating
$k_{\rm IR}(5\,\mathrm{eV})$ of $\mathrm{C_{84}H_{24}^+}$ (UID 6536) from
$678\,\mathrm{s^{-1}}$ to $4490\,\mathrm{s^{-1}}$—and distorts every branching ratio of
that molecule.

CALIMA's quality control (`population.qc_reason`, active by default via `qc="drop"`) flags
a charge-state record if either criterion holds:

1. **Unphysical wavenumber:** any mode satisfies $\tilde\nu_i \ge 3300\,\mathrm{cm^{-1}}$
   (the highest physical aromatic C–H stretch in the library is $3166\,\mathrm{cm^{-1}}$); or
2. **Giant single-mode power dominance:** its most intense mode exceeds
   $I_{\max} > 2\times 10^4\,\mathrm{km\,mol^{-1}}$ (compared to a library-wide median
   strongest band of $502\,\mathrm{km\,mol^{-1}}$ and 99th percentile of
   $7440\,\mathrm{km\,mol^{-1}}$) *and* radiates $> 50\%$ of the state's thermal IR power
   at $T = 1000\,\mathrm{K}$.

:::{admonition} Choice: Dropping the contaminated charge state (`qc="drop"`) rather than masking a single mode
:class: calima-choice

When a record fails `qc_reason`, CALIMA drops the **entire charge-state record** (removing
the molecule if the failure is $Z=0$ or $+1$, truncating the ladder at $+1$ if $Z=+2$, or
starting at $0$ if $Z=-1$) rather than deleting or rescaling only the single worst mode
(or retaining all upstream records unscreened, selectable via `qc="off"`). Raw XML
inspection demonstrates why single-mode masking is unsafe: in these `UB3LYP`
SCF-instability failures, neighbouring modes are also severely corrupted. For example,
$\mathrm{C_{98}H_{28}^{2+}}$ (UID 4434) exhibits both the
$5.84\times 10^6\,\mathrm{km\,mol^{-1}}$ mode at $4440\,\mathrm{cm^{-1}}$ *and* a
second inflated mode of $23{,}887\,\mathrm{km\,mol^{-1}}$ at $3054\,\mathrm{cm^{-1}}$;
$\mathrm{C_{84}H_{24}^+}$ (UID 6536) carries **four modes** above
$5000\,\mathrm{km\,mol^{-1}}$ and 25 modes above $1000\,\mathrm{km\,mol^{-1}}$; and
$\mathrm{C_{116}H_{32}^-}$ (UID 7388) carries 13 modes above $1000\,\mathrm{km\,mol^{-1}}$.
Removing the entire unstable Hessian costs only 7 of 1,424 molecules ($0.5\%$), plus one
dication and one anion ({numref}`tbl-mc-qc-dropped`, `V400_QC_DROPPED`; illustrated in
{numref}`fig-mc-qc`).
:::

:::{table} The ten PAHdb v4.00 records rejected by CALIMA's spectral quality control (`population.V400_QC_DROPPED`). All ten use `UB3LYP/6-31G*`; for UIDs 566 and 4434 `qc_reason` exits immediately on Rule 1, while the 1000 K IR shares (96 % and 98 %) come from the diagnostic outlier survey.
:name: tbl-mc-qc-dropped

| PAHdb UID | Molecule (neutral UID) | Charge $Z$ | Outlier mode | Share of 1000 K IR power |
|---:|---|---:|---|---:|
| 562 | $\mathrm{C_{82}H_{24}}$ (561) | $+1$ | $47{,}687\,\mathrm{km\,mol^{-1}}$ at $1709\,\mathrm{cm^{-1}}$ | 86 % |
| 566 | $\mathrm{C_{98}H_{28}}$ (565) | $+1$ | $452{,}669\,\mathrm{km\,mol^{-1}}$ at $3938\,\mathrm{cm^{-1}}$ | 96 % (Rule 1 triggered first) |
| 4434 | $\mathrm{C_{98}H_{28}}$ (565) | $+2$ | $5{,}839{,}926\,\mathrm{km\,mol^{-1}}$ at $4440\,\mathrm{cm^{-1}}$ | 98 % (Rule 1 triggered first) |
| 6294 | $\mathrm{C_{48}H_{26}}$ (3912) | $+2$ | $22{,}593\,\mathrm{km\,mol^{-1}}$ at $1754\,\mathrm{cm^{-1}}$ | 78 % |
| 6536 | $\mathrm{C_{84}H_{24}}$ (6512) | $+1$ | $767{,}221\,\mathrm{km\,mol^{-1}}$ at $1747\,\mathrm{cm^{-1}}$ | 91 % |
| 7388 | $\mathrm{C_{116}H_{32}}$ (7389) | $-1$ | $304{,}495\,\mathrm{km\,mol^{-1}}$ at $1665\,\mathrm{cm^{-1}}$ | 87 % |
| 9398 | $\mathrm{C_{94}H_{26}}$ (9408) | $+1$ | $23{,}682\,\mathrm{km\,mol^{-1}}$ at $1632\,\mathrm{cm^{-1}}$ | 51 % |
| 9470 | $\mathrm{C_{94}H_{26}}$ (9481) | $+1$ | $23{,}849\,\mathrm{km\,mol^{-1}}$ at $1643\,\mathrm{cm^{-1}}$ | 55 % |
| 9649 | $\mathrm{C_{94}H_{26}}$ (563) | $+1$ | $295{,}437\,\mathrm{km\,mol^{-1}}$ at $1796\,\mathrm{cm^{-1}}$ | 91 % |
| 10180 | $\mathrm{C_{60}H_{20}}$ (10190) | $+1$ | $355{,}549\,\mathrm{km\,mol^{-1}}$ at $1758\,\mathrm{cm^{-1}}$ | 91 % |

:::

:::{figure} ../../_static/pah_photophysics/01-molecules-cascade/qc.png
:name: fig-mc-qc
:width: 90%
:alt: Stick spectra of two dropped PAHdb states on a logarithmic intensity axis, with the outlier mode marked.

Two PAHdb v4.00 spectra rejected by CALIMA's quality control (outlier modes in red).
(a) $\mathrm{C_{84}H_{24}^+}$ (UID 6536): a single mode at $1747\,\mathrm{cm^{-1}}$ rises
far above $2\times 10^4\,\mathrm{km\,mol^{-1}}$ (dashed line) and emits 91 % of the
1000 K IR power. (b) $\mathrm{C_{98}H_{28}^+}$ (UID 566): an unphysical frequency at
$3938\,\mathrm{cm^{-1}}$, well past the $3300\,\mathrm{cm^{-1}}$ cut (dotted line).
:::

:::{admonition} Open question (U9): Two suspicious states retained by the QC rules
:class: calima-open

Two PAHdb v4.00 states pass both QC thresholds and remain in the library: the neutral
$\mathrm{C_{52}H_{18}}$ (UID 10470, which carries a $35{,}733\,\mathrm{km\,mol^{-1}}$
band at $92\,\mathrm{cm^{-1}}$ outside every diagnostic IR window) and the dication
$\mathrm{C_{216}H_{36}^{2+}}$ (UID 615, $88{,}846\,\mathrm{km\,mol^{-1}}$ at
$1007\,\mathrm{cm^{-1}}$, where other strong modes keep its 1000 K share below 50 %).
:::

## Modes of other charge and hydrogenation states

### Higher charge states above the PAHdb ladder

In harsh radiation fields or hot gas, `population.extend_ladder` extends every molecule's
charge ladder up to its Coulomb stability limit $Z_{\rm top}$ (see {doc}`photoionisation`
and {doc}`destruction`), often well above $Z_{\max,{\rm PAHdb}} \in \{+1, +2, +3\}$.
Both the quantum-chemical literature ({cite:t}`mc-BauschlicherBakes2000`;
{cite:t}`mc-Malloci2007b`) and laboratory dication action spectroscopy
({cite:t}`mc-Banhatti2021`) show that the largest qualitative spectral transformation
occurs at the **first ionisation ($0 \to +1$)**; further ionisation ($+1 \to +2$,
$+2 \to +3$) continues to suppress C–H stretching while mid-IR skeletal modes continue to
dominate radiative cooling with diminishing fractional growth per charge step. Quantitative
comparison across CALIMA's PAHdb v4.00 library ({numref}`tbl-mc-charge-trends`) confirms
this trend directly: $0 \to +1$ boosts the $1050\text{–}1700\,\mathrm{cm^{-1}}$ C–C / C–H
in-plane intensity by a median factor of $9.75\times$ and raises total 1000 K IR power
$P_{1000}$ by $3.73\times$; $+1 \to +2$ raises $P_{1000}$ more mildly by $1.70\times$
(while halving C–H stretch intensity to $0.42\times$), and $+2 \to +3$ plateaus near
$1.22\times$ in total $P_{1000}$ (with C–H stretches dropping further to $0.22\times$).
Because mean harmonic wavenumbers shift by less than $0.2\%$ across $0 \to +3$,
vibrational densities of states $\rho(E)$ vary weakly with positive charge.

:::{table} Median (and interquartile range) of vibrational property ratios across consecutive charge transitions in CALIMA's QC-cleaned PAHdb v4.00 library: total integrated intensity $\sum I_i$, total Einstein coefficient $\sum A_i^{\rm IR}$, thermal IR cooling power at $1000\,\mathrm{K}$ ($P_{1000}$), C–H stretch ($2600\text{–}3200\,\mathrm{cm^{-1}}$), C–C / C–H in-plane ($1050\text{–}1700\,\mathrm{cm^{-1}}$), out-of-plane C–H bends ($650\text{–}950\,\mathrm{cm^{-1}}$), and mean mode wavenumber $\langle\tilde\nu\rangle$.
:name: tbl-mc-charge-trends

| Transition (sample) | $\sum I_i$ ratio | $\sum A_i^{\rm IR}$ ratio | $P_{1000}$ ratio | $I_{\rm CH\,str}$ ratio | $I_{\rm CC/ip}$ ratio | $I_{\rm oop}$ ratio | $\langle\tilde\nu\rangle$ ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| $-1 \to 0$ ($n=715$) | 0.152 [0.11, 0.26] | 0.264 [0.21, 0.37] | 0.131 [0.10, 0.23] | 0.516 [0.46, 0.58] | 0.060 [0.05, 0.10] | 0.763 [0.60, 0.92] | 1.006 [1.00, 1.01] |
| $0 \to +1$ ($n=1{,}417$) | 3.235 [1.83, 5.15] | 1.554 [1.02, 2.52] | 3.730 [2.02, 6.03] | 0.532 [0.43, 0.72] | 9.751 [4.12, 14.4] | 1.068 [0.99, 1.33] | 1.001 [1.00, 1.00] |
| $+1 \to +2$ ($n=738$) | 1.661 [1.36, 1.97] | 1.454 [1.22, 1.65] | 1.698 [1.41, 2.03] | 0.420 [0.21, 0.56] | 1.784 [1.47, 2.21] | 1.176 [1.02, 1.28] | 1.001 [1.00, 1.00] |
| $+2 \to +3$ ($n=7$) | 1.219 [0.98, 1.84] | 1.202 [0.94, 1.68] | 1.224 [0.98, 1.81] | 0.222 [0.14, 0.31] | 1.215 [0.98, 1.87] | 0.969 [0.84, 1.06] | 0.999 [1.00, 1.00] |

:::

:::{admonition} Choice: Copying highest-charge vibrational modes above $Z_{\max,{\rm PAHdb}}$
:class: calima-choice

Unlike coarse grain/template treatments that assign a single average cation spectrum to
all positive ions ({cite:t}`mc-LiDraine2001`), CALIMA uses each state's own PAHdb modes
across $-1, 0, +1, +2, +3$ where computed (so a cation is not simply a neutral with a
shifted IP, and an anion's $7.6\times$ stronger cooling relative to neutral is
preserved). For stand-in states above $Z_{\max,{\rm PAHdb}}$, CALIMA copies the modes
and Einstein $A$ coefficients of that molecule's highest computed PAHdb charge state
(following the cation-like cooling trend of {cite:t}`mc-Bakes2001` and
{cite:t}`mc-Malloci2007b`).
:::

:::{admonition} Open question (future work): Vibrational intensity scaling at high positive charge ($Z \ge +3$)
:class: calima-open

While total IR cooling rates plateau gently beyond $Z = +2$,
{numref}`tbl-mc-charge-trends` shows a monotonic suppression of the $3.3\,\mu\mathrm{m}$
C–H stretch intensity by a factor of $\sim 0.42\times$ at $+1\to+2$ and $\sim 0.22\times$
at $+2\to+3$. In extreme-UV or X-ray regions where $Z \ge +3$ states are populated,
copying $+1$ or $+2$ modes unchanged may overestimate the $3.3\,\mu\mathrm{m}$ feature
from highly charged ions; a calibrated charge-dependent C–H/C–C intensity trend awaits
systematic DFT calculations of $Z = +3, +4$ PAHs across the library size range.
:::

### Dehydrogenated states and bare carbon skeletons

Because PAHdb contains only a small number of partially dehydrogenated PAHs, CALIMA builds
approximate mode sets for states with $N_{\rm H}' = N_{\rm H} - n_{\rm lost}$ hydrogens
via `PAHSpecies.stripped`:

- For each removed H atom, the algorithm drops **one** C–H stretch
  ($2600\text{–}3200\,\mathrm{cm^{-1}}$), **one** C–H in-plane bend
  ($1050\text{–}1350\,\mathrm{cm^{-1}}$), and **one** C–H out-of-plane bend
  ($700\text{–}950\,\mathrm{cm^{-1}}$), choosing the least-intense mode in each window
  (broken deterministically by mode index via stable sorting).
- The remaining modes in each window are rescaled uniformly so their summed Einstein
  coefficients equal $N_{\rm H}' / N_{\rm H}$ of the parent window's total (keeping the
  few bright collective symmetric modes intact rather than removing half of the IR power
  with the first lost H).
- The population model applies stripping only down to $N_{\rm H} = N_{\rm H,0} - 3$.

For completely dehydrogenated bare carbon skeletons ($N_{\rm H} = 0$), CALIMA substitutes
PAHdb's own computed $N_{\rm H}=0$ spectrum wherever available (19 molecules in the
default library, linked by `carbon_graph`). Because only a minority of molecules possess an
upstream bare spectrum, for all other skeletons `population.bare_species` constructs
`mol.species[Z].stripped(0)` and multiplies its Einstein coefficients by empirical
power-law fits calibrated against the matched PAHdb bare/stripped pairs
(`BARE_IR_LAW` $64.31\,N_{\rm C}^{-0.571}$ for $Z \le 0$, restoring the strong bare C–C
bands missing in `stripped(0)`, and `BARE_IR_LAW_CATION`
$0.0505\,N_{\rm C}^{0.921}$ for $Z \ge +1$, evaluated at $N_{\rm C}$ clipped to
$[24, 96]$; see {doc}`destruction`). Bare skeletons have recurrent fluorescence disabled
by default (`Params.bare_rf = False`).

## Density of states and temperature

Every unimolecular emission and dissociation rate depends on the microcanonical
vibrational density of states $\rho(E)$ [$\mathrm{cm}$], the number of vibrational states
per unit energy interval at internal energy $E$ measured above the zero-point level.

CALIMA counts harmonic states exactly with the {cite:t}`mc-BeyerSwinehart1973` algorithm
(`pycalima.pahchem.dos.beyer_swinehart`). Mode wavenumbers are rounded to the nearest
grid grain $\Delta E_{\rm g}$ ($1\,\mathrm{cm^{-1}}$ in stand-alone DOS evaluations;
$2\,\mathrm{cm^{-1}}$ inside cascade builds), and the **per-bin state count** vector
$c(E)$ is initialised to $c(0) = 1$ (zero elsewhere) and updated in place for each
vibrational mode $i$ with integer grain step $q_i = \lfloor \tilde\nu_i / \Delta E_{\rm g} \rceil$:

$$
c(E) \leftarrow c(E) + c(E - q_i \Delta E_{\rm g}), \qquad E = q_i \Delta E_{\rm g},\ \ldots,\ E_{\max},
$$ (eq-mc-bs)

giving the vibrational density of states $\rho(E) = c(E) / \Delta E_{\rm g}$ (while the
integrated sum of states is obtained via cumulative summation over bins). Because discrete
harmonic counts exhibit combinatorial spikes at sparse low energies, transition rates
smooth $c(E)$ over a $100\,\mathrm{cm^{-1}}$ window. The semi-classical
{cite:t}`mc-WhittenRabinovitch1963` approximation is retained strictly for diagnostic
checks and selecting numerical tilt parameters—never for production rates (in
$\mathrm{C_{54}H_{18}}$ and $\mathrm{C_{96}H_{24}}$ it departs from exact counting by
$|\Delta\ln\rho| \sim 0.4\text{–}1.0$ below $10\,\mathrm{eV}$).

:::{admonition} Avoiding IEEE 754 float64 overflow via exponential tilting
:class: calima-extra

For medium and large PAHs at high vibrational energy (e.g., $N_{\rm C} \ge 54$ above
$E \gtrsim 10\,\mathrm{eV}$), the exact state count $c(E)$ exceeds the overflow limit of
IEEE 754 **double-precision floating point (`float64`)**, whose largest finite number is
$\approx 1.7977\times 10^{308}$ ($\ln c \approx 709.78$).

To evaluate exact cascades at arbitrarily high $E$ without overflowing `float64`,
`dos.count_tilt` first estimates the logarithmic slope
$\beta \equiv d\ln\rho_{\rm WR}/dE$ [$\mathrm{cm}$] at the energy where the
Whitten–Rabinovitch count reaches $\ln c_{\rm WR} = 600$ (taking $\beta = 0$ if the grid
never exceeds $e^{600}$). Because $\ln\rho(E)$ is concave in $E$, the exponentially tilted
count $c_\beta(E) \equiv e^{-\beta E}\,c(E)$ stays safely bounded well below $e^{600}$
everywhere on the grid and obeys the exact recursion (`dos._bs_kernel_tilted`):

$$
c_\beta(E) \leftarrow c_\beta(E) + c_\beta(E - q_i \Delta E_{\rm g})\,e^{-\beta q_i \Delta E_{\rm g}}.
$$ (eq-mc-bs-tilt)

Every consumer—`tilted_window_sum`, `mode_emission_rates`, `recurrent_fluorescence_rates`,
and `rrkm`—takes the same tilt $\beta$. Because $c_\beta(E - \Delta E_{\rm jump}) / c_\beta(E)
= e^{+\beta\Delta E_{\rm jump}}\,\rho(E - \Delta E_{\rm jump}) / \rho(E)$, the common
energy factor $e^{-\beta E}$ cancels and each rate recovers the exact untilted ratio by
applying the explicit jump factor $e^{-\beta \Delta E_{\rm jump}}$:

$$
\frac{\rho(E - \Delta E_{\rm jump})}{\rho(E)} = e^{-\beta\,\Delta E_{\rm jump}}\,\frac{c_\beta(E - \Delta E_{\rm jump})}{c_\beta(E)},
$$ (eq-mc-tilt-ratio)

which matches an un-tilted calculation to machine precision (`cooling.py` applies
`exp(-beta * grain * s)`).
:::

The vibrational temperature of an isolated PAH at fixed energy $E$ is the
**microcanonical temperature** $T_{\rm micro}(E)$:

$$
\frac{1}{k_{\rm B}\,T_{\rm micro}(E)} = \frac{d\ln\rho(E)}{dE},
$$ (eq-mc-tmicro)

where $k_{\rm B}$ is the Boltzmann constant ($0.695035\,\mathrm{cm^{-1}\,K^{-1}}$).
Above $\sim 1\,\mathrm{eV}$, $T_{\rm micro}(E)$ agrees within $3\%$ with the canonical
bath temperature $T_{\rm can}(E)$ defined by equating the thermal average vibrational
energy $\langle U(T_{\rm can})\rangle$ to $E$ ({numref}`fig-mc-temperature`). Below
$\sim 0.5\,\mathrm{eV}$, windowed discrete state counts become too sparse to differentiate
$\ln\rho(E)$ smoothly (for instance giving $T_{\rm micro} = 369\,\mathrm{K}$ vs.
$T_{\rm can} = 190\,\mathrm{K}$ at $0.1\,\mathrm{eV}$ in coronene), so CALIMA never
evaluates rates using $T_{\rm micro}$.

:::{figure} ../../_static/pah_photophysics/01-molecules-cascade/temperature.png
:name: fig-mc-temperature
:width: 80%
:alt: Microcanonical and canonical temperature against internal energy for C24H12 and C54H18, nearly on top of each other.

Microcanonical temperature $T_{\rm micro}(E)$ (solid curves) and canonical temperature
$T_{\rm can}(E)$ (dashed curves) versus internal energy $E$ for neutral coronene
($\mathrm{C_{24}H_{12}}$) and circumcoronene ($\mathrm{C_{54}H_{18}}$). At $10\,\mathrm{eV}$,
$\mathrm{C_{54}H_{18}}$ reaches $\sim 1100\,\mathrm{K}$ compared to $\sim 1800\,\mathrm{K}$
for $\mathrm{C_{24}H_{12}}$.
:::

## The vibrational cascade

After energy deposition, a PAH descends down the internal-energy ladder in discrete steps
via three competing classes of radiative and dissociation channels.

**Infrared emission.** By microcanonical statistical mechanics, the probability that
harmonic mode $i$ (quantum energy $\varepsilon_i = h_{\rm P} c_0 \tilde\nu_i$, where
$h_{\rm P}$ is Planck's constant) holds at least $v$ quanta at total energy $E$ yields an
exact emission rate ({cite:t}`mc-Stockett2020`, eq. 1; {cite:t}`mc-Subramani2025`, eq. 2):

$$
k_i^{\rm IR}(E) = A_i^{\rm IR} \sum_{v \ge 1}^{\lfloor E / \varepsilon_i \rfloor} \frac{\rho(E - v\,\varepsilon_i)}{\rho(E)}, \qquad k_{\rm IR}(E) = \sum_i k_i^{\rm IR}(E),
$$ (eq-mc-kir)

where each photon emission shifts the molecule from $E$ to $E - \varepsilon_i$ (using
$100\,\mathrm{cm^{-1}}$ windowed state counts in `cooling.mode_emission_rates`, zeroed for
$E < \varepsilon_i$ in `CascadeModel`). CALIMA retains the full sum over overtone
occupations $v \ge 1$, though $v = 1$ alone contributes 84–97 % of the emitted power. For
diagnostic checks (`cooling.thermal_mode_rates`), the canonical thermal approximation
substitutes the Planck occupation at $T_{\rm can}(E)$:

$$
k_i^{\rm th}(E) = \frac{A_i^{\rm IR}}{\exp\left[\varepsilon_i / \left(k_{\rm B} T_{\rm can}(E)\right)\right] - 1}.
$$ (eq-mc-kth)

Whereas total power from {eq}`eq-mc-kth` matches {eq}`eq-mc-kir` within $1\text{–}6\%$ at
$0.5\text{–}10\,\mathrm{eV}$ for $\mathrm{C_{24}H_{12}}$, it overestimates high-frequency
C–H stretch emission ($3.3\,\mu\mathrm{m}$) by $+23\%$ at $2\,\mathrm{eV}$ because finite
heat-bath fluctuations exaggerate high-energy mode tails ({cite:t}`mc-DraineLi2001`).
(Unlike {cite:t}`mc-Andrews2016`, eq. 3, whose continuum approximation defines a total
IR photon rate $k_{\rm IR} = 4\pi\sum_i \sigma_{{\rm IR},i} B(\tilde\nu_i, T)/E$ from
the mode-integrated IR cross section $\sigma_{{\rm IR},i}$ and Planck radiance
$B(\tilde\nu_i, T)$, CALIMA tracks every mode-by-mode discrete photon jump directly.)

**Recurrent fluorescence (Poincaré fluorescence).** Through rapid inverse internal
conversion, an isolated hot PAH can transiently populate an excited electronic state $p$
at vertical excitation energy $E_p = h_{\rm P} c_0 \tilde\nu_p$ above the ground
electronic state, and spontaneously emit a visible or near-IR photon directly back to
the ground electronic manifold, carrying away $E_p$ in a single step ({cite:t}`mc-Leger1988`;
{cite:t}`mc-Stockett2023`, eqs. 14–15; {cite:t}`mc-Subramani2025`, eq. 3):

$$
k_p^{\rm RF}(E) = A_{p0}^{\rm RF}\,\frac{g_p}{g_0}\,\frac{\rho(E - E_p)}{\rho(E)} = \left(\frac{8\pi^2 e^2}{m_e c_0}\,\tilde\nu_p^2\,f_{0p}\right)\frac{\rho(E - E_p)}{\rho(E)},
$$ (eq-mc-krf)

where $g_0$ and $g_p$ are the electronic degeneracies of the ground and excited states,
$e$ and $m_e$ are the elementary charge and electron mass, $\tilde\nu_p$
[$\mathrm{cm^{-1}}$] is the transition wavenumber ($E_p / h_{\rm P} c_0$), and $f_{0p}$ is
the dimensionless absorption oscillator strength. Assuming identical vibrational densities
of states $\rho(E)$ in the ground and excited electronic states and using the Einstein
detailed-balance relation between absorption and emission,

$$
A_{p0}^{\rm RF} = \frac{8\pi^2 e^2}{m_e c_0}\,\tilde\nu_p^2\,f_{0p}\,\frac{g_0}{g_p} \approx 0.6670\,\tilde\nu_p^2\,f_{0p}\,\frac{g_0}{g_p} \qquad [\mathrm{s^{-1}}],
$$ (eq-mc-arf)

the degeneracy ratio $g_p/g_0$ cancels identically in {eq}`eq-mc-krf`. Even modest
low-lying oscillator strengths compete effectively with IR emission at high internal
energy because each RF photon sheds $E_p \sim 1\text{–}3\,\mathrm{eV}$ at once against
$0.1\text{–}0.4\,\mathrm{eV}$ per IR photon ({numref}`fig-mc-cascade`).

**The energy master equation.** Let $P_{\rm vib}(E)$ [$\mathrm{cm}$] denote the
probability density for the molecule to reside at vibrational energy $E$
($P_{\rm vib}(E)\,dE$ is the dimensionless bin population, distinct from thermal IR power
$P_{1000}$ and electronic degeneracies $g_0, g_p$). Writing $s$ to index all downward
radiative transitions—both vibrational IR modes ($\varepsilon_s = \varepsilon_i = h_{\rm P}
c_0\tilde\nu_i$, $k_s = k_i^{\rm IR}$) and electronic RF levels ($\varepsilon_s = E_p$,
$k_s = k_p^{\rm RF}$)—the internal-energy distribution evolves according to
(`pycalima.pahchem.energy_me.CascadeModel`):

$$
\frac{dP_{\rm vib}(E)}{dt} = \sum_s \left[k_s(E + \varepsilon_s)\,P_{\rm vib}(E + \varepsilon_s) - k_s(E)\,P_{\rm vib}(E)\right] + \int_0^E h(E_{\rm ph})\,P_{\rm vib}(E - E_{\rm ph})\,dE_{\rm ph} - k_{\rm abs}\,P_{\rm vib}(E) - k_{\rm diss}(E)\,P_{\rm vib}(E) + \delta(E)\int_0^\infty k_{\rm diss}(E')\,P_{\rm vib}(E')\,dE',
$$ (eq-mc-master)

where $h(E_{\rm ph})$ [$\mathrm{s^{-1}\,cm}$] is the heating-photon absorption rate
density (per unit photon energy $E_{\rm ph}$, defined on {doc}`absorption`),
$k_{\rm abs} = \int_0^\infty h(E_{\rm ph})\,dE_{\rm ph}$ [$\mathrm{s^{-1}}$] is the total
heating absorption rate, and $k_{\rm diss}(E) = \sum_\gamma k_\gamma(E)$ [$\mathrm{s^{-1}}$]
is the total unimolecular dissociation rate summed over all H, $\mathrm{H_2}$, and
carbon-loss channels $\gamma$ ({doc}`hydrogenation`, {doc}`destruction`). Energetic-particle
deposits and chemical energy releases enter identically as additional upward-jump kernels
where enabled ({doc}`energetic-particles`).

CALIMA discretises {eq}`eq-mc-master` on a uniform energy grid of bin width
$\Delta E_{\rm bin}$ (`de_cm = 200 cm^-1` in `BaselineModel`; finer grids for spectral
cascades) up to $E_{\max}$ (`e_max_ev = 45 eV`). Any radiative or absorption jump landing
between grid points is split linearly between the two bracketing bins (`_split`) so that
mean jump energy is preserved. Provided $k_{\rm diss} = 0$ and no jump exceeds $E_{\max}$
(any overshoot is clamped to the top bin and recorded in `SteadyState.overflow`), absorbed
and radiated power balance to numerical round-off. Two complementary problems are solved:

1. **Single-photon yield (`photon_yields`):** Without further photon absorption
   ($h = 0$) and without cold reinjection, backward/upward recursion gives the probability
   $Y_\gamma(E_b)$ that a PAH excited to bin $E_b$ dissociates through channel $\gamma$
   before cooling completely ({cite:t}`mc-DraineLi2001`, eq. 14;
   {cite:t}`mc-Montillaud2013`). Because dissociation enters as a genuine probability
   sink, $\sum_\gamma Y_\gamma(E_b) \le 1$ strictly (unlike the sink-free Poisson
   approximation of {cite:t}`mc-Andrews2016`, eqs. 4–8).
2. **Steady-state irradiation (`steady_state`):** Under continuous irradiation including
   multiphoton heating ($h > 0$), CALIMA solves $dP_{\rm vib}/dt = 0$ with the renewal
   closure of {cite:t}`mc-Montillaud2013`: every dissociating molecule is re-injected into
   the cold ground bin ($\delta(E)$ term in {eq}`eq-mc-master`), solved directly via a
   banded LU decomposition with rank-1 cold-row handling (`stationary_banded`) that
   preserves tail populations down to $\sim 10^{-25}$ and reproduces sparse-matrix
   solutions ~100$\times$ faster. Effective channel loss rates follow as
   $\sum_b P_{{\rm vib}, b}\,k_\gamma(E_b)$.

:::{figure} ../../_static/pah_photophysics/01-molecules-cascade/cascade.png
:name: fig-mc-cascade
:width: 100%
:alt: Rates of IR emission, recurrent fluorescence and H loss of coronene cation against internal energy, and the mean internal energy against time after a 10 eV absorption with and without recurrent fluorescence.

(a) Microscopic rates of total IR emission, recurrent fluorescence (RF, using
{cite:t}`mc-Malloci2007` electronic levels), and H loss for $\mathrm{C_{24}H_{12}^+}$
versus internal energy $E$; RF overtakes IR near $9\,\mathrm{eV}$ and H loss overtakes
both near $12\,\mathrm{eV}$. (b) Mean internal energy vs. time after a $10\,\mathrm{eV}$
photon absorption without dissociation: RF cuts the cooling time from $10$ to
$2\,\mathrm{eV}$ from $0.81\,\mathrm{s}$ to $0.53\,\mathrm{s}$.
:::

### Recurrent fluorescence across models

`photo.rf_levels_from_cross_section` extracts electronic levels $(E_p, f_{0p})$ from a
cation absorption spectrum between $0.5$ and $3.1\,\mathrm{eV}$ (keeping bands with
$f_{0p} \ge 10^{-4}$; bands below $0.5\,\mathrm{eV}$ overlap vibrational fundamentals and
are excluded). Neither neutral PAHs nor PAH anions have laboratory-confirmed RF and carry
no levels.

- **Named benchmark parents (`BaselineModel`):** `Params.recurrent_fluorescence = True`
  and `Params.rf_levels = "malloci07"` are the defaults. The database of
  {cite:t}`mc-Malloci2007` supplies TD-DFT spectra for **40 PAHs**
  ($\mathrm{C_{10}}\text{–}\mathrm{C_{66}}$), from which `BaselineModel`'s `RF_SPECTRA`
  assigns `coronene+` ($0.60, 1.70, 2.10, 2.85\,\mathrm{eV}$) and `circumcoronene+` (while
  the storage-ring validation benchmarks in `test_pahchem_recurrent_fluorescence.py`
  explicitly load {cite:t}`mc-Malloci2007` levels for `anthracene+` and `tetracene+`).
- **Full PAHdb population (`Population`):** Because `Malloci+07` covers only a small
  subset of the 1,417 library structures (and none above $N_{\rm C}=66$), **population
  molecules have no Malloci levels, so RF is inactive in the default `Population`**.
  Selecting `rf_levels = "uvlib"` supplies cation/dication levels from CALIMA's Octopus
  TD-DFT library (`uvlib.rf_levels`), but failed CALIMA's gate for the default:
  1. For $\mathrm{C_{24}H_{12}^+}$, even though the Octopus TD-LDA run used the
     $D_{2h}$ Jahn–Teller-distorted {cite:t}`mc-Malloci2007` geometry (UID 19; see
     {doc}`absorption` and {doc}`octopus-library`), its $0.6\,\mathrm{eV}$ band is
     $\sim 27\times$ weaker than Malloci's; total RF rates vary by $0.008\text{–}0.76\times$
     (or $2.5\text{–}5\times$ relative to Malloci depending on isomer mix, and up to
     $32\times$ when restricted to levels $\ge 1\,\mathrm{eV}$).
  2. Size-to-size isomer variations in the TD-DFT library shift weak sub-1 eV bands
     erratically, producing abrupt jumps of up to $7\times$ in $k_{\rm RF}$ between
     adjacent carbon numbers (and $17\text{–}210\times$ departures from Malloci on mixed
     $\mathrm{C_{54}H_{18}^+}$).

At the same time, even the `Malloci+07` equilibrium-geometry levels systematically
underpredict storage-ring measurements of tetracene⁺ ({cite:t}`mc-Bernard2023`, ratio
$0.47\text{–}0.64$) and anthracene⁺ ({cite:t}`mc-Martin2013`, ratio $0.21\text{–}0.33$;
see {numref}`tbl-mc-rf-validation`). Two physical effects explain this shortfall:
1. **Herzberg–Teller vibronic coupling:** Electronic oscillator strengths computed at the
   symmetric equilibrium geometry are strict lower bounds whenever symmetry-forbidden or
   weak low-lying states ($D_1, D_2$) borrow intensity through nuclear vibrations—e.g.
   boosting $f$ from $10^{-4}$ to $0.011$ in cyanonaphthalene⁺ ({cite:t}`mc-Stockett2023`;
   {cite:t}`mc-Subramani2025`, Section 2.2).
2. **Exponential sensitivity to excitation energy $E_p$:** Because $k_p^{\rm RF} \propto
   \rho(E - E_p)/\rho(E)$, a modest TD-DFT overestimate of $0.15\text{–}0.20\,\mathrm{eV}$
   in the $D_2$ band energy (Malloci puts tetracene⁺ $D_2$ at $1.60\,\mathrm{eV}$ vs.
   $1.40\,\mathrm{eV}$ in {cite:t}`mc-Bernard2023`, and anthracene⁺ at $1.85\,\mathrm{eV}$
   vs. $1.70\,\mathrm{eV}$ in {cite:t}`mc-Martin2013`) suppresses $\rho(E-E_p)/\rho(E)$
   by factors of $\sim 2\text{–}4$ at $6\text{–}8\,\mathrm{eV}$, even when $f_{0p}$
   itself is already comparable to or larger than the empirically inferred value.

:::{admonition} Choice: RF inactive by default in `Population` (no `Malloci+07` coverage)
:class: calima-choice

Unlike literature models that apply a universal or generic one-level RF prescription
across all cation sizes ({cite:t}`mc-Leger1988`; {cite:t}`mc-Montillaud2013`), CALIMA
keeps `rf_levels="malloci07"` as the default—which restricts RF to named `BaselineModel`
benchmarks and leaves RF **inactive across the 1,417-molecule `Population`** because
library molecules lack `Malloci+07` coverage and the Octopus `rf_levels="uvlib"` option
currently suffers from factor-of-7 size-to-size jumps (and up to $\sim 5\times 10^4$
between $\mathrm{C_{210}^+}$ and $\mathrm{C_{216}^+}$) and a $27\times$ weaker
coronene$^+$ $0.6\,\mathrm{eV}$ band. Setting
`rf_levels="uvlib"` opts the population into the Octopus levels (whereas
`recurrent_fluorescence=False` toggles `BaselineModel` RF off for comparison).
:::

:::{admonition} Open question (U1, U2): Enabling physically calibrated RF in the population
:class: calima-open

Bringing recurrent fluorescence reliably into the full population requires: (1) a
controlled UID 18 / UID 19 TD-DFT comparison for $\mathrm{C_{24}H_{12}^+}$ to isolate the
$27\times$ $0.6\,\mathrm{eV}$ band discrepancy (`U12`), (2) laboratory measurements of
low-lying cation bands and oscillator strengths below $1.1\,\mathrm{eV}$ for
$N_{\rm C} = 24\text{–}54$ PAHs, and (3) a smooth size-and-charge prescription
incorporating Herzberg–Teller vibronic activity (`U1`).
:::

## Anharmonicity and the C–H stretch intensity scale

Real hot PAHs deviate from purely harmonic normal-mode emission in two ways:
anharmonic mode–mode couplings shift and broaden lines dynamically as internal energy
rises, and B3LYP/6-31G\* systematically overpredicts harmonic C–H stretching
intensities relative to laboratory gas-phase measurements.

### Anharmonic couplings, VPT2 polyads, and cooling rates

Within second-order vibrational perturbation theory (VPT2; {cite:t}`mc-Barone2005`), the
internal vibrational energy depends nonlinearly on quantum occupations through the
anharmonicity matrix $\chi_{ij}$ ($\mathrm{cm^{-1}}$). At microcanonical temperature
$T_{\rm micro}(E)$ with Bose mean mode occupations
$\bar{n}_j = [\exp(h_{\rm P} c_0 \tilde\nu_j / (k_{\rm B} T_{\rm micro})) - 1]^{-1}$, an
emitting fundamental mode $i$ experiences an **emission-weighted mean transition
redshift** (`mackie2018.mode_shifts`, following {cite:t}`mc-Mackie2018`):

$$
\Delta\tilde\nu_i(T_{\rm micro}) = \sum_{j \neq i} \chi_{ij}\,\bar{n}_j + 4\,\chi_{ii}\,\bar{n}_i,
$$ (eq-mc-vpt2-shift)

where the diagonal factor $4\chi_{ii}\bar{n}_i$ (twice the unweighted level shift
$2\chi_{ii}\bar{n}_i$) arises because emission rate weights each excited quantum level by
its occupation $n_i$. Line broadening around the shifted centre is governed separately by
the **fixed-energy variance** of $\sum_j \chi_{ij} n_j$ at total energy $E$ (or by the
exact discrete Bose shift distribution via FFT). Simultaneously, strong Fermi resonances
($\tilde\nu_r \approx 2\tilde\nu_j$ or $\tilde\nu_r \approx \tilde\nu_j + \tilde\nu_l$) mix
bright C–H stretches with dense manifolds of two-quantum overtones and combination bands,
redistributing the $3\,\mu\mathrm{m}$ band into asymmetric wings observed in
high-resolution gas-phase spectra ({cite:t}`mc-Maltseva2015`, {cite:t}`mc-Maltseva2016`).

CALIMA implements this physics directly for spectral synthesis in
`pycalima.pahchem.mackie2018` (coupled with `pycalima.pahchem.vpt2`), following the
deperturbed VPT2 polyad method of {cite:t}`mc-Mackie2018` on B3LYP/N07D quartic force
fields: bright C–H stretches and resonant two-quantum states are diagonalised inside
temperature-dependent Fermi polyads under {eq}`eq-mc-vpt2-shift` on top of
`CascadeModel`'s photon-emission ladder.

Across the full 1,417-molecule population (which lacks quartic force fields for almost all
entries), CALIMA retains harmonic state counts and fundamental-plus-overtone IR cascades
({eq}`eq-mc-kir`). Action-spectroscopy storage-ring experiments confirm that the harmonic
cascade already reproduces measured IR cooling rates within a factor of $\sim 2$
({cite:t}`mc-Stockett2020`, {cite:t}`mc-Stockett2025`), while direct anharmonic cascade
modelling bounds the enhancement of total $k_{\rm IR}$ from overtone/combination emission
to at most a factor of $\sim 2$ ({cite:t}`mc-Stockett2025`, where combinations and
overtones reach $\sim 50\%$ of the emitted IR power above $4\,\mathrm{eV}$ in the small
cyano-PAH 2-cyanoindene).

:::{admonition} Open question (U7): Anharmonic density of states and library-wide cascades
:class: calima-open

While `pycalima.pahchem.mackie2018` models anharmonic spectral shifts and polyads for the
20 molecules with published B3LYP/N07D quartic force fields, anharmonicity is not yet
included in the microcanonical density of states $\rho(E)$ or radiative cooling rates
$k_{\rm IR}(E)$ across PAHdb v4.00. No read source currently quantifies the net
anharmonic correction to $\rho(E)$ at $5\text{–}15\,\mathrm{eV}$ for large cosmic PAHs.
:::

### C–H stretch intensity scale and global IR scaling

Because B3LYP/6-31G\* overestimates C–H stretching dipole derivatives relative to
experiment—and because $3.3\,\mu\mathrm{m}$ C–H stretches dominate radiative cooling at the
highest internal energies—`baseline.scaled_einstein_a` applies `Params.stretch_scale`
to every mode in the C–H stretch window $[2600, 3200)\,\mathrm{cm^{-1}}$ before building
any cascade:

$$
A_i^{\rm eff} = s_{\rm IR}\,\times\,
\begin{cases}
s_{\rm CH}\,A_i^{\rm IR} & \text{if } 2600 \le \tilde\nu_i < 3200\,\mathrm{cm^{-1}}, \\
A_i^{\rm IR} & \text{otherwise},
\end{cases}
$$ (eq-mc-stretch-scale)

where $s_{\rm CH} = \text{Params.stretch\_scale}$ and $s_{\rm IR} = \text{Params.ir\_scale}$
({numref}`tbl-mc-stretch-scale`). Although {cite:t}`mc-Maltseva2015`,
{cite:t}`mc-Maltseva2016` demonstrate that the gas-phase $3\,\mu\mathrm{m}$ feature is
fragmented by Fermi resonances, a uniform band-integrated scale $s_{\rm CH}$ represents the
mean over the redistributed complex cleanly ({cite:t}`mc-Yang2017`;
{cite:t}`mc-Lemmens2023`). Note that $s_{\rm CH}$ is calibrated solely on neutral PAHs,
and the stronger `MATRIX_STRETCH_SCALE` ($-0.29\,\mathrm{dex}$) reflects matrix
suppression rather than gas-phase physics.

:::{table} C–H stretch intensity scaling options (`Params.stretch_scale`, defined as the ratio of laboratory to B3LYP/6-31G\* band-integrated intensity).
:name: tbl-mc-stretch-scale

| Setting | $s_{\rm CH}$ | $\log_{10} s_{\rm CH}$ (dex) | Provenance & notes |
|---|---:|---:|---|
| Default | `1.00` | `0.00` | Unmodified PAHdb v4.00 harmonic intensities |
| `GAS_STRETCH_SCALE` | `0.68` | `−0.17` | Median of four neutral PAHs (naphthalene, anthracene, pyrene, coronene; {cite:t}`mc-Yang2017`); consistent with `-0.18` dex from {cite:t}`mc-Lemmens2023` |
| `MATRIX_STRETCH_SCALE` | `0.51` | `−0.29` | Median across 35 matrix-isolated neutral PAHs in PAHdb; stronger than gas-phase due to matrix suppression |

:::

:::{admonition} Choice: Default unscaled PAHdb intensities and ad hoc `ir_scale` sensitivity knob
:class: calima-choice

Unlike models that bake empirical B3LYP stretch corrections ({cite:t}`mc-Yang2017`) or
matrix-derived factors directly into baseline cross sections, CALIMA keeps
`stretch_scale = 1.0` and `ir_scale = 1.0` by default so baseline IR power directly
reflects PAHdb v4.00 as released (`GAS_STRETCH_SCALE = 0.68` and
`MATRIX_STRETCH_SCALE = 0.51` remain opt-in). `Params.ir_scale` ($s_{\rm IR}$) is
explicitly an **ad hoc sensitivity multiplier** (used e.g. for `"IR x3"` bounding tests,
motivated by the $\lesssim 2\times$ anharmonic cooling upper bound of
{cite:t}`mc-Stockett2025`), not a physical radiative model.

The default $s_{\rm CH} = 1$ was kept after fitting the PDRs4All Orion Bar templates
({doc}`emission`). At $s_{\rm CH} = 1$ the model's $3.3/(11.0+11.2)$ band ratio is
$0.70$ of the observed one under the default `sourced_tdep` band convention
($0.56\text{–}0.80$ across the conventions); `GAS_STRETCH_SCALE` and
`MATRIX_STRETCH_SCALE` lower it to $0.5\text{–}0.6$ for an rms residual only
$2\text{–}4\%$ lower, so they remain brackets. The $3.3\,\mu\mathrm{m}$ deficit is
open (`U57`, {doc}`open-questions`).
:::

## Choices and parameters

{numref}`tbl-mc-params` collects all parameters in `Params` and `library_v400` that
govern the molecular library, state counting, and radiative cascades.

:::{table} Parameters and design choices governing molecules, vibrational modes, and cascades.
:name: tbl-mc-params

| Parameter / Option | Default | Alternatives | Reference / Module |
|---|---|---|---|
| Molecule library | `library_v400` ($21 \le N_{\rm C} \le 384$, `include_superh=False`) | `include_superh=True`, `min_nc`, `max_nc` | {cite:t}`mc-Ricca2025`, `population` |
| Spectral QC | `qc="drop"` (10 corrupted records dropped) | `"off"` | {cite:t}`mc-Bauschlicher1999`, `population` |
| Frequencies | As written in PAHdb v4.00 (pre-scaled) | None | {cite:t}`mc-Ricca2025`, `ames_suite` |
| State modes | `"parent"` (`BaselineModel`); `"stripped"` to $N_{\rm H,0}-3$ (`Population`); bare `BARE_IR_LAW` / `_CATION` fallback | `"stripped"` in `BaselineModel` | `molecule.PAHSpecies`, `population.bare_species` |
| Recurrent fluorescence | `recurrent_fluorescence = True`, `rf_levels = "malloci07"` (inactive in `Population`); `bare_rf = False` | `False`; `rf_levels = "uvlib"` or `"none"`; `bare_rf = True` | {cite:t}`mc-Leger1988`, {cite:t}`mc-Malloci2007`, `photo`, `population` |
| C–H stretch scale | `stretch_scale = 1.0` | `GAS_STRETCH_SCALE` (`0.68`), `MATRIX_STRETCH_SCALE` (`0.51`) | {cite:t}`mc-Yang2017`, {cite:t}`mc-Lemmens2023`, `baseline` |
| Global IR multiplier | `ir_scale = 1.0` | Any float (**ad hoc** sensitivity knob only) | {cite:t}`mc-Stockett2025`, `baseline` |
| Master-equation grid | `de_cm = 200.0`, `e_max_ev = 45.0` (`BaselineModel`) | Finer `de_cm` in spectral cascades; fixed in `Population` | `energy_me.CascadeModel` |

:::

## Validation

CALIMA verifies the state-counting, radiative-cascade, and stripped-mode machinery against
exact analytical limits, storage-ring radiative cooling measurements, and PAHdb DFT
benchmarks (`tests/test_pahchem_molecules_cascade.py`,
`tests/test_pahchem_recurrent_fluorescence.py`):

1. **Exact state counting and energy conservation:** `dos.beyer_swinehart` reproduces
   brute-force enumeration (`dos.direct_count`) identically on small mode sets, and
   exponentially tilted cascades (`dos.count_tilt`) reproduce untilted ratios
   $\rho(E - \Delta E_{\rm jump})/\rho(E)$ to machine precision ($\lesssim 10^{-14}$).
   Across the master-equation grid (`energy_me.CascadeModel`), absorbed and radiated
   power balance to numerical round-off ($\lesssim 10^{-14}$ relative error provided
   $k_{\rm diss} = 0$ and no jump overshoots $E_{\max}$), and `stationary_banded` matches
   the general sparse LU reference identically.
2. **Microcanonical vs. thermal IR cascades and storage-ring IR cooling:** Comparison
   against `cooling.thermal_mode_rates` verifies {cite:t}`mc-DraineLi2001`'s finding that
   canonical thermal rates overestimate the $3.3\,\mu\mathrm{m}$ C–H stretch rate of
   $\mathrm{C_{24}H_{12}}$ by $+23\%$ at $2\,\mathrm{eV}$ while agreeing within $1\text{–}6\%$
   on total cooling power. Against electrostatic storage-ring measurements of isolated PAH
   ions, the harmonic microcanonical cascade {eq}`eq-mc-kir` matches total IR cooling
   rates within a factor of $\sim 2$ ({cite:t}`mc-Stockett2020`, {cite:t}`mc-Stockett2025`).
3. **Storage-ring recurrent fluorescence rates:** {numref}`tbl-mc-rf-validation` and
   {numref}`fig-mc-rf-storage-ring` compare CALIMA's PAHdb v4.00 modes paired with
   {cite:t}`mc-Malloci2007` levels against absolute storage-ring measurements of
   tetracene⁺ ({cite:t}`mc-Bernard2023`) and anthracene⁺ ({cite:t}`mc-Martin2013`), and
   explain the consistent factor of $0.2\text{–}0.6$ shortfall via Herzberg–Teller
   vibronic coupling and the $0.15\text{–}0.20\,\mathrm{eV}$ TD-DFT level offset noted
   above. (Relative photon-count decays for naphthalene⁺ in {cite:t}`mc-Saito2020` show
   the same $1\text{–}2\,\mathrm{dex}$ RF dominance over IR.)
4. **Dehydrogenated mode stripping (`PAHSpecies.stripped`):** Evaluated at
   $300 / 800 / 1500\,\mathrm{K}$ against PAHdb v4.00 dehydrogenated species, stripped
   thermal IR power agrees to within $1\text{–}14\%$ for one or two lost H atoms in
   neutrals—$0.98 / 1.00 / 1.02$ for $\mathrm{C_{96}H_{23}}$ and $0.86 / 0.91 / 0.99$
   for $\mathrm{C_{96}H_{22}}$, matching {cite:t}`mc-BauschlicherRicca2013`'s conclusion
   that losing $1\text{–}2$ H barely alters the overall spectrum—while $\mathrm{C_{54}H_{17}^+}$
   is low at $300\,\mathrm{K}$ ($0.46$) before matching at $800 / 1500\,\mathrm{K}$
   ($1.00 / 1.09$). As documented in `PAHSpecies.stripped`, the prescription fails in
   both directions for dications ($2.4\text{–}2.6\times$ high for
   $\mathrm{C_{96}H_{23}^{2+}}$ vs. $0.41\text{–}0.43\times$ low for
   $\mathrm{C_{96}H_{22}^{2+}}$) and severely underpredicts bare skeletons
   ($0.08\text{–}0.18\times$, where PAHdb's $\mathrm{N_H}=0$ records or `BARE_IR_LAW`
   supply the missing strong C–C skeletal bands).

:::{table} Storage-ring validation of CALIMA's recurrent fluorescence rate (PAHdb v4.00 modes with {cite:t}`mc-Malloci2007` electronic levels) against laboratory measurements of tetracene⁺ ({cite:t}`mc-Bernard2023`, Table 3 iterated $k_{\rm RF}$) and anthracene⁺ ({cite:t}`mc-Martin2013`).
:name: tbl-mc-rf-validation

| Cation | $E$ ($\mathrm{eV}$) | Measured $k_{\rm RF}$ ($\mathrm{s^{-1}}$) | Model $k_{\rm RF}$ ($\mathrm{s^{-1}}$) | Model / Measured | Source |
|---|---:|---:|---:|---:|---|
| Tetracene⁺ ($\mathrm{C_{18}H_{12}^+}$) | 7.0 | 139 | 65 | 0.47 | {cite:t}`mc-Bernard2023` |
| | 8.0 | 391 | 205 | 0.52 | |
| | 9.0 | 874 | 527 | 0.60 | |
| | 9.4 | 1,150 | 731 | 0.64 | |
| Anthracene⁺ ($\mathrm{C_{14}H_{10}^+}$) | 6.6 | 120 | 39 | 0.33 | {cite:t}`mc-Martin2013` |
| | 6.7 | 200 | 45 | 0.23 | |
| | 6.8 | 250 | 52 | 0.21 | |

:::

:::{figure} ../../_static/pah_photophysics/01-molecules-cascade/rf_storage_ring.png
:name: fig-mc-rf-storage-ring
:width: 100%
:alt: Recurrent fluorescence rate against internal energy for tetracene and anthracene cations, model against storage-ring data.

Recurrent fluorescence rates $k_{\rm RF}(E)$ vs. internal energy $E$ for (a) tetracene⁺
against {cite:t}`mc-Bernard2023` and (b) anthracene⁺ against {cite:t}`mc-Martin2013`,
comparing {cite:t}`mc-Malloci2007` levels (solid red) and opt-in Octopus TD-DFT library
levels (`rf_levels="uvlib"`, dashed red; an extrapolation at $N_{\rm C}=14$ for
anthracene⁺) against the total IR photon emission rate $k_{\rm IR}(E)$ (blue).
:::

## References

:::{bibliography}
:filter: docname in docnames
:keyprefix: mc-
:labelprefix: mc-
:::
