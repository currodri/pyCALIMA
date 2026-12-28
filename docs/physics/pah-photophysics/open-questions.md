(pah-photophysics-open-questions)=
# Open questions and missing data

This page collects the modelling decisions that remain open across CALIMA's PAH
photophysics module (`pycalima.pahchem`), the physical prescriptions that still
rest on extrapolations beyond laboratory or quantum-chemical data, and the
measurements or calculations that would settle them. Each revised chapter
documents the quantitative sensitivity and implementation details (note that
{doc}`numerics` is a pending page).

:::{table} High-leverage open decisions across CALIMA's PAH photophysics chapters.
:name: tbl-oq-summary

| Topic | Default | Opt-in / bracket | Decisive missing data | Page |
|---|---|---|---|---|
| IR band shapes & positions | `sourced_tdep` (chosen on the Orion Bar $11.2\,\mu\mathrm{m}$ peak position) | `legacy` ($11.2\,\mu\mathrm{m}$ at $11.39\,\mu\mathrm{m}$), `sourced`, `pahdb400` | Validated band-ratio calibration across PDR templates | {doc}`emission` |
| Neutral UV band positions | $+0.4\,\mathrm{eV}$ uniform shift (`octopus_library`) | Unshifted TD-LDA ($0.0\,\mathrm{eV}$) | Gas-phase spectra of compact neutral PAHs ($N_{\rm C} \ge 54$) | {doc}`absorption`, {doc}`octopus-library` |
| Population recurrent fluorescence | Off in `Population` (on in baseline parents via {cite:t}`oq-Malloci2007`) | `rf_levels = "uvlib"` (fails $\times 2$ gate) | Cation bands $< 1.1\,\mathrm{eV}$ ($N_{\rm C} = 24\text{–}54$); controlled UID 18 / UID 19 $\mathrm{C_{24}H_{12}^+}$ check | {doc}`molecules-cascade`, {doc}`absorption` |
| Multiply charged EUV yields | `yield_euv = "unity20"` | `"continued"` (Wenzel plateau flat into X-rays) | Yield measurements for $Z \ge +2$ at any energy and cations above $20\,\mathrm{eV}$ | {doc}`photoionisation` |
| Intact $\mathrm{PAH^- + H}$ | `associative_detachment = "dehydrogenated"` | `"all"` (applies $k_{\rm AD}$ to intact anions) | Gas-phase rate and branching for intact $\mathrm{PAH^- + H}$ | {doc}`charge-balance`, {doc}`hydrogenation` |
| Silent IR below $N_{\rm H,0} - 3$ | Deep states ($N_{\rm H} < N_{\rm H,0} - 3$) absorb but emit no IR | Full dehydrogenation-ladder IR modes | Computed vibrational modes along the dehydrogenation ladder | {doc}`molecules-cascade`, {doc}`hydrogenation` |
| Electron-impact ionisation | `electron_ionisation = "model"` (dipole) | `"beb_hf"` (HF BEB size fit; $1.16\text{–}1.50\times$ lower) | Absolute cross section of naphthalene or larger PAH ($N_{\rm C} \ge 10$) | {doc}`energetic-particles` |
| Large-deposit passage routing | `passage_multifragmentation = "grid_top"` | `"hybrid"`, `"fragmentation_chain"`, `"chabot20"`, `passage_charge_separation = True` | Carbon-loss and $\mathrm{C_2H_2^+}$ yields of PAH ions at $50\text{–}300\,\mathrm{eV}$ | {doc}`energetic-particles` |
| Hot-gas destruction | `hot_gas = False` (opt-in) | `hot_gas = True` | Bare-PAH carbon loss in $10^4\text{–}10^5\,\mathrm{K}$ plasma; per-bin CALIMA sputtering tables | {doc}`energetic-particles` |
| CR-induced UV field | `Environment.field_cr_uv = None` (runtime adds `"heays17"`) | `"crispy"`; dust-ice photodesorption floor | Unified CR-UV spectrum once CRISpy joins CALIMA | {doc}`energetic-particles` |

:::

## Decisions still open

- **IR band shapes and positions.** The default `sourced_tdep` convention (sourced band
  positions and widths that follow each state's emission temperature) puts the Orion Bar's
  $11.2\,\mu\mathrm{m}$ peak within $0.01\,\mu\mathrm{m}$ of the observed one; the former
  default, `legacy`, places the band at $11.39\,\mu\mathrm{m}$. The conventions change the
  $11.0/11.2$ ratio by about $2\times$, so band-ratio tests of the charge distribution depend
  on the convention, and every convention gives an $11.0/11.2$ several times the observed one.
  The fits to observed spectra are being redone, so these comparisons are provisional.
  ({doc}`emission`)
- **The $3.3\,\mu\mathrm{m}$ deficit.** With the PAHdb intensities as released
  (`stretch_scale = 1`), the model's $3.3/(11.0+11.2)$ falls short of the Orion Bar's (about
  0.7 of it in the current fits); the gas-phase and matrix stretch scales make it weaker
  still. Gas-phase C–H stretch and out-of-plane intensities at PAHdb v4.00's level of theory
  would test it. ({doc}`molecules-cascade`, {doc}`emission`)
- **UV band positions.** Neutral absorption bands are shifted up by $0.4\,\mathrm{eV}$, a
  calibration on seven measured bands in pyrene, ovalene, and HBC (mean $-0.03\,\mathrm{eV}$,
  rms $0.18\,\mathrm{eV}$); ions are not shifted. A per-molecule shift from hybrid-functional
  spectra did not reproduce the measurements, so the choice between this uniform shift and
  unshifted TD-LDA positions rests on three molecules. ({doc}`absorption`, {doc}`octopus-library`)
- **Electron-impact ionisation.** The default is the dipole (Bethe) model;
  `electron_ionisation = "beb_hf"` (binary-encounter Bethe on Hartree–Fock orbitals) is the
  opt-in alternative. Across $30\,\mathrm{eV}\text{–}5\,\mathrm{keV}$, the default runs
  $1.16\text{–}1.50\times$ higher than `"beb_hf"` for $N_{\rm C} \ge 24$ (up to $1.80\times$
  down to $15\,\mathrm{eV}$), where no absolute cross section of naphthalene or any larger
  PAH has been measured. Against measured benzene, toluene, and indene ({cite:t}`oq-Bull2014`,
  to $285\,\mathrm{eV}$, $\pm 4\%$), both models give $0.73\text{–}0.88$ of the measurement
  at $100\text{–}285\,\mathrm{eV}$ (inside the $25\%$ gate), but both are extrapolated below
  their library and fit range and coincide there, so the test does not separate them. Against
  $\mathrm{C_{60}}$ ({cite:t}`oq-Foltin1998`), both models and every additivity-type theory
  overshoot by $2\text{–}3\times$, with no quantitative explanation published. An absolute
  cross section of naphthalene or a larger PAH would settle the default.
  ({doc}`energetic-particles`)
- **EUV yields of multiply charged ions.** The default is unit yield above
  $\max(20\,\mathrm{eV},\, \mathrm{IP}_Z)$ for every charge (`yield_euv = "unity20"`). No
  yield is measured for $Z \ge +2$ at any energy, and the cations' $0.8\text{–}0.98$ at
  $18\text{–}20\,\mathrm{eV}$ ({cite:t}`oq-Zhen2016`; {cite:t}`oq-Wenzel2020`) are branching
  ratios and thus upper bounds. Continuing each law to its own end is the opt-in
  `yield_euv = "continued"`. It stays opt-in because {cite:t}`oq-Wenzel2020`'s plateau is
  measured to $20\,\mathrm{eV}$ only and, held flat into the X-rays, leaves $1\text{–}15\%$
  of X-ray absorptions of $N_{\rm C} = 32\text{–}49$ cations without ionising, and because
  under `charge_ladder = "library"` the highest state's ramp starts below $13.6\,\mathrm{eV}$
  for $1,382$ of $1,417$ molecules. The two rules differ in the ionisation rate of the
  highest charges by factors of $0.2\text{–}0.4$ in a hot-star field and $0.6\text{–}0.75$ in
  a power law, and in the mean charge by $1\text{–}2$ in the most extreme EUV case.
  ({doc}`photoionisation`)
- **Recurrent fluorescence in the population.** RF is off by default in `Population`, because
  population molecules have no {cite:t}`oq-Malloci2007` levels and the TD-DFT library levels
  (`rf_levels = "uvlib"`) fail the validation gate: for $\mathrm{C_{24}H_{12}^+}$ the rate
  lies outside a factor $2$ of {cite:t}`oq-Malloci2007`, and it steps by up to a factor $7$
  between neighbouring sizes (and by $\sim 5\times 10^4$ between $\mathrm{C_{210}^+}$ and
  $\mathrm{C_{216}^+}$). ({doc}`molecules-cascade`, {doc}`absorption`)
- **PAHdb v4.00 frequency scale factors.** The XML data carry
  $0.9794 / 0.9691 / 0.9597$ ($>9\,\mu\mathrm{m}$ / $4\text{–}9\,\mu\mathrm{m}$ / C–H
  stretch; {cite:t}`oq-Bauschlicher2018`), whereas {cite:t}`oq-Ricca2025` (Section 2.1) print
  $0.975 / 0.979 / 0.964$ in the same range order (printed in reverse order in their text).
  CALIMA uses the frequencies as written in the database, so band positions follow the
  distributed data. ({doc}`molecules-cascade`)
- **Silent IR emission below $N_{\rm H,0} - 3$.** Deeply dehydrogenated states
  ($N_{\rm H} < N_{\rm H,0} - 3$) have no IR modes in `Population`: they absorb photons and
  dissociate, but emit zero IR power. This removes $16\text{–}32\%$ of the population's IR
  output near the dehydrogenation transition and all of $\mathrm{C_{24}H_{12}}$'s IR in the
  three benchmark cells. ({doc}`molecules-cascade`, {doc}`hydrogenation`)
- **Routing of large energy deposits (cosmic rays and hot gas).** The default,
  `passage_multifragmentation = "grid_top"`, has no multifragmentation below $320\,\mathrm{eV}$
  (a first $\mathrm{C_2H_2}$ loss inside the grid still counts as destruction, whereas
  non-$\mathrm{C_2H_2}$ deposits below $320\,\mathrm{eV}$ run a single cascade, so a
  $300\,\mathrm{eV}$ coronene loses one $\mathrm{H_2}$). Above $320\,\mathrm{eV}$ or past
  the charge ceiling ($15$ charges, or $\max(15, Z_{\rm top} - Z) + 5$ for emission-limited
  $N_{\rm C} \ge 100$ molecules), each passage is booked once with all its carbon. The opt-in
  `"hybrid"` (molecular channels followed by multifragmentation) is unvalidated: its
  $\mathrm{C_2H_2}$ route controls the outcome at $20\text{–}60\,\mathrm{eV}$, and no single
  $\mathrm{C_2H_2}$ setting reproduces the coronene$^{2+}$ band at both $20$ and
  $40\,\mathrm{eV}$. A DFT study of the $\mathrm{C_2H_2}$ route of coronene cations is
  underway. ({doc}`energetic-particles`)
- **Hot gas.** `hot_gas` is opt-in. In ionised gas from $3\times 10^4$ to $10^8\,\mathrm{K}$,
  CALIMA strips every PAH completely bare ($f(N_{\rm H} = 0) = 1.000$). Below $10^6\,\mathrm{K}$,
  the low-temperature excess applies to $\mathrm{C_{54}H_{18}}$ only: collisional
  $\mathrm{C_3}$ sublimation supplies $91.5\text{–}92.0\%$ of its destruction events at
  $3\times 10^4\text{–}3.2\times 10^5\,\mathrm{K}$ ($632\times$ {cite:t}`oq-Micelotta2010b`
  at $3\times 10^4\,\mathrm{K}$), whereas `fold` ($\Delta N_{\rm C} = 0$) dominates
  $\mathrm{C_{96}H_{24}}$ and $\mathrm{C_{216}H_{36}}$ up to $10^6\,\mathrm{K}$, keeping
  their carbon loss at $0.0008\text{–}0.12\times$ {cite:t}`oq-Micelotta2010b`. Above
  $10^6\,\mathrm{K}$, Coulomb explosions (`explosions`, $11.0\text{–}55.3\%$ on
  $\mathrm{C_{54}H_{18}}$ from $10^6\,\mathrm{K}$ and $16.5\text{–}36.6\%$ on
  $\mathrm{C_{96}H_{24}}$ from $3.2\times 10^6\,\mathrm{K}$) drive carbon loss up to
  $18.5\times$ ($\mathrm{C_{54}H_{18}}$) and $76.9\times$ ($\mathrm{C_{96}H_{24}}$) at
  $3.2\times 10^7\,\mathrm{K}$; emission-limited $\mathrm{C_{216}H_{36}}$ switches above
  $3\times 10^6\,\mathrm{K}$ to `Cp` ($60.0\text{–}86.1\%$), `fold` ($13.2\text{–}39.2\%$),
  and `knockout` ($0.7\text{–}0.8\%$). Per-bin hot-gas sputtering tables computed through
  CALIMA are not built yet. ({doc}`energetic-particles`)
- **Cosmic-ray-induced UV field strength.** CALIMA's default CR-UV spectrum
  (`Environment.field_cr_uv = None`, resolved at runtime to `"heays17"`, {cite:t}`oq-Heays2017`,
  per total ionisation following {cite:t}`oq-Gredel1989`), its opt-in `"crispy"` source, and
  the grain model's ice-photodesorption CR-UV floor (close to {cite:t}`oq-PrasadTarafdar1983`)
  differ substantially in integrated UV flux. The field should be unified once CRISpy joins
  CALIMA. ({doc}`energetic-particles`)

```{admonition} Highest-priority cross-chapter open questions
:class: calima-open

Five uncertainties propagate across multiple chapters and dominate model spread in
astrophysical environments: (1) intact $\mathrm{PAH^- + H}$ associative detachment and
electron attachment across $N_{\rm C} = 24\text{–}60$ ({doc}`charge-balance`,
{doc}`hydrogenation`), (2) population recurrent fluorescence for $N_{\rm C} = 24\text{–}54$
cations ({doc}`molecules-cascade`, {doc}`absorption`, {doc}`destruction`), (3) silent IR
emission and missing vibrational modes below $N_{\rm H,0} - 3$ ({doc}`molecules-cascade`,
{doc}`hydrogenation`), (4) high-energy ($50\text{–}300\,\mathrm{eV}$) passage routing and
$\mathrm{C_2H_2^+}$ charge separation ({doc}`destruction`, {doc}`energetic-particles`), and
(5) bare-PAH carbon loss in $10^4\text{–}10^5\,\mathrm{K}$ ionised gas ({doc}`destruction`,
{doc}`energetic-particles`).
```

## Physics resting on extrapolations

### Molecules, modes, and the vibrational cascade

- **Recurrent fluorescence** lies below storage-ring measurements in every model:
  $0.47\text{–}0.64\times$ for tetracene$^+$ and $0.21\text{–}0.33\times$ for anthracene$^+$
  with the {cite:t}`oq-Malloci2007` levels, owing to both equilibrium-geometry oscillator
  strengths (a lower bound without Herzberg–Teller coupling) and TD-DFT excitation energies
  overestimated by $0.15\text{–}0.20\,\mathrm{eV}$. No RF rate is measured for neutrals or
  anions, and anion RF is omitted from `Attachment`. ({doc}`molecules-cascade`,
  {doc}`charge-balance`)
- **Anharmonicity** is omitted from the density of states and transition rates. The harmonic
  cascade matches measured IR cooling within a factor $2$, and the effect of anharmonicity on
  $\rho(E)$ at $5\text{–}15\,\mathrm{eV}$ is not quantified in the literature we read.
  ({doc}`molecules-cascade`)
- **C–H stretch intensities** are PAHdb's values as released. Matrix-isolation ($-0.29\,\mathrm{dex}$)
  and gas-phase ($-0.17\,\mathrm{dex}$) scales are opt-in and calibrated on neutrals only;
  C–H stretch intensities at $Z \ge +3$ are uncalibrated. ({doc}`molecules-cascade`)
- **Dehydrogenated modes** are taken from the parent stripped of C–H modes for up to three H
  lost. Total IR power matches within $1\text{–}14\%$ for neutrals with one or two H lost
  (but $\mathrm{C_{54}H_{17}^+}$ is $0.46\times$ at $300\,\mathrm{K}$), and dications fail in
  both directions ($2.4\text{–}2.6\times$ high for $\mathrm{C_{96}H_{23}^{2+}}$,
  $0.41\text{–}0.43\times$ low for $\mathrm{C_{96}H_{22}^{2+}}$), because dehydrogenated
  states gain bands (a weak $5.1\,\mu\mathrm{m}$ C–C band; the bare skeleton's strong C–C
  band) that raw mode stripping misses ($0.08\text{–}0.18\times$ on bare skeletons, for which
  `Population` instead uses PAHdb bare spectra or `BARE_IR_LAW`). States with more than three
  H lost have no IR modes and inherit H and $\mathrm{H_2}$ loss rates from the states above
  them ($\mathrm{C_2H_2}$ loss has its own deep-state tables via `prepare_deep`).
  ({doc}`molecules-cascade`, {doc}`hydrogenation`, {doc}`destruction`)

### Radiation fields and photoabsorption

- **Absorption below $1\,\mathrm{eV}$.** Low-lying ion bands come from TD-LDA, with no
  measurement below $\sim 0.5\,\mathrm{eV}$. They carry up to $9.5\%$ of the energy absorbed
  by ions in the Draine field with old stars, $19\%$ of the *prompt* photodetachment of
  coronene$^-$, and $9.1\%$ of its total photodetachment. ({doc}`absorption`)
- **Size interpolation of the cross section in cool fields.** The size rule is accurate
  within $4\%$ in far-UV fields but up to $15\text{–}18\%$ where light below $5\,\mathrm{eV}$
  matters, and up to a factor $4$ for neutrals in a $3000\,\mathrm{K}$ blackbody, because it
  mixes two absorption edges. ({doc}`absorption`)
- **Coronene$^+$ $0.6\,\mathrm{eV}$ band.** CALIMA's Octopus calculation already used the
  $D_{2h}$ Jahn–Teller-distorted {cite:t}`oq-Malloci2007` geometry (UID 19), yet its
  $0.6\,\mathrm{eV}$ band is still $\sim 27\times$ weaker than {cite:t}`oq-Malloci2007`'s;
  geometry distortion alone does not explain the discrepancy, and a controlled UID 18 /
  UID 19 comparison is needed. ({doc}`absorption`, {doc}`octopus-library`)
- **UV cross sections of bare and deeply dehydrogenated PAHs.** `Population` reuses the
  intact parent's UV cross section along the entire dehydrogenation ladder, including bare
  carbon skeletons. ({doc}`absorption`, {doc}`destruction`)

### Photoionisation, photodetachment, and photoelectrons

- **Charges above the computed ladder.** For $Z \ge +3$, the UV cross section is always the
  dication's ($Z = +2$) while IR modes come from the highest computed charge state.
  Thresholds use the molecule's own DFT step when it lies within $25\%$ of the size fit,
  otherwise continuing on the DFT step law with the shift of the third step. That third step
  is measured on only four values (with unidentified isomers): measured minus model
  $\mathrm{IP}_{+2}$ has a median of $+0.35\,\mathrm{eV}$, and the measured third step
  exceeds the second by $0.2\text{–}0.6\,\mathrm{eV}$ where DFT gives nearly equal steps.
  ({doc}`photoionisation`)
- **Photoelectron energy share below $13.6\,\mathrm{eV}$.** The default is $0.46$, coronene's
  value—the only measurement in the library's size range. Nine molecules of
  $\mathrm{C_{13}}\text{–}\mathrm{C_{20}}$ ({cite:t}`oq-Hrodmarsson2025`) give $0.86$ falling
  to $0.48$ between $0.5$ and $6\,\mathrm{eV}$ of excess energy, with no size trend there,
  and the authors caution that extrapolating to larger PAHs is non-trivial because higher
  electronic-state density should lower the share. The opt-in
  `photoelectron_partition = "hrodmarsson25"` raises heating below $13.6\,\mathrm{eV}$ by
  $\sim 1.9\times$. ({doc}`photoionisation`)
- **Neutral yield shape at $9\text{–}13.6\,\mathrm{eV}$.** {cite:t}`oq-Jochims1996`'s ramp
  rests on six molecules of $\mathrm{C_6}\text{–}\mathrm{C_{18}}$, and its extension to
  $N_{\rm C} \ge 50$ is the authors' conjecture. It lies below {cite:t}`oq-Verstraete1990`'s
  coronene ($0.40$ vs. $0.625$ at $11\,\mathrm{eV}$) and below {cite:t}`oq-Hrodmarsson2025`'s
  total ion yield divided by a cross section (indicative, as it depends on the cross-section
  shape). Combining the ramp with the default cross section, and normalising both at $17\,\mathrm{eV}$,
  the default ionisation cross section of a neutral is $0.43\text{–}0.84$ of the measured total
  ion yields of eight $\mathrm{C_{13}}\text{–}\mathrm{C_{20}}$ neutrals at $9\text{–}15\,\mathrm{eV}$,
  while its absolute value at $17\,\mathrm{eV}$ agrees with the scale the authors adopt.
  Whether the ramp or the cross-section shape is responsible is not yet separated.
  ({doc}`photoionisation`, {doc}`validation`)
- **Photoelectron partition above $21.9\,\mathrm{eV}$.** Above $21.9\,\mathrm{eV}$ the ion
  keeps its $21.9\,\mathrm{eV}$ hole energy (about $6\,\mathrm{eV}$) and the electron takes
  the remainder. No PAH photoelectron spectrum resolves the partition above $22\,\mathrm{eV}$.
  ({doc}`photoionisation`)
- **Double photoionisation** (opt-in) uses one curve for every size and charge, drawn through
  measurements that disagree: coronene and pentacene (lower limits), $\mathrm{C_{60}}$ and
  $\mathrm{C_{60}^+}$, differing by up to a factor $2$ at large excess energy. Nothing is
  measured above $Z = +1$, and pyrene shows a resonance that a single curve cannot capture.
  ({doc}`photoionisation`)
- **Anion photodetachment near threshold.** The prompt cross section is
  {cite:t}`oq-WeingartnerDraine2001`'s fit to $\mathrm{C_6F_6^-}$; no absolute
  photodetachment cross section of a PAH anion is measured. Near threshold, detachment is
  dominated by resonances (tetracene$^-$). In the Draine field with old stars about $9.1\%$
  of $\mathrm{C_{24}H_{12}^-}$ photodetachment comes from photons below $1\,\mathrm{eV}$
  (about half prompt), and the {cite:t}`oq-WeingartnerDraine2001` floor on absorption adds
  $2.2\%$ to the rate (nothing from $\mathrm{C_{32}^-}$ upward). ({doc}`photoionisation`)
- **Carbon 1s Auger decay** takes its mean excitation of $17.3\,\mathrm{eV}$ from benzene
  (no PAH Auger spectrum exists), and its double-Auger share of $9\%$ lies in the lower half
  of the $7\text{–}12\%$ range (a fit to measured hydrocarbons gives $11\text{–}12\%$ for
  aromatic carbon). ({doc}`photoionisation`)

### Charge balance with the gas

- **Cation recombination beyond $N_{\rm C} = 16$ and its $T$-dependence.** Electron sticking
  on cations rests on four photo-ion rates of $10\text{–}16$ carbon atoms (azulene,
  acenaphthene, anthracene, pyrene), reaching $s = 0.37$. The rise to $s = 1$ by
  $N_{\rm C} \approx 40$ is imposed by $1 - \exp[-(N_{\rm C}/N_s)^b]$, not measured.
  Acenaphthene shows a factor-$3$ disagreement between photo-ion and charge-transfer
  measurements, and two charge-transfer measurements on naphthalene also disagree by a factor
  $3$ (adding charge-transfer ions shifts $s(24)$ by $0.03$, and counting one naphthalene
  value as cold shifts it by $0.17$). {cite:t}`oq-Gatchell2024`'s model of $\mathrm{C_{60}^+}$
  lies at $0.44$ of the curve. The same $s$ is applied to every positive charge, and the
  temperature dependence of $s$ is unmeasured. At $300\,\mathrm{K}$ the default recombination
  rate is $0.16\times$ the measured one for benzene⁺ (below the fitted sizes) and $2.85\times$
  for acenaphthene⁺ (the fit's largest residual); six other cations lie within $2\sigma$.
  ({doc}`charge-balance`, {doc}`validation`)
- **Charge at high $\psi$ against {cite:t}`oq-WeingartnerDraine2001`.** The default
  $\langle Z\rangle$ of $\mathrm{C_{54}H_{18}}$ is $0.20$ at $\psi = 10^4$, where their
  model gives $0.82$ ($\mathrm{C_{24}H_{12}}$: $-0.44$ below it); at $\psi \le 10^3$ the two
  agree within $0.35$. Both are models, so data on PAH charge in high-$\psi$ gas would settle
  it. ({doc}`charge-balance`, {doc}`validation`)
- **Attachment share between $N_{\rm C} = 24$ and $60$, and size vs. $\mathrm{EA}_1$.**
  The logistic in $N_{\rm C}$ rests on two ends: anthracene ($f_{\rm att} \approx 0.002\text{–}0.005$),
  coronene (constraining $f_{\rm att} s_e \approx 0.005$ within a factor $10$, vs.
  $1.2\times 10^{-3}$ in CALIMA), and $\mathrm{C_{60}}$ ($f_{\rm att} \approx 0.5\text{–}0.7$,
  or above $1$ with the cage radius, scale uncertain by $3$). Pentacene$^-$ requires
  $f_{\rm att} \approx 0.009\text{–}0.08$ against the logistic's $0.0033$.
  {cite:t}`oq-WeingartnerDraine2001`'s logistic centred at $N_{\rm C} = 20$ fits the
  $N_{\rm C} \le 20$ data but predicts $f_{\rm att} \approx 0.15$ for coronene against
  $\sim 10^{-3}$ measured; the opt-in logistic in $\mathrm{EA}_1$ gives $0.05$ for pentacene.
  No attachment measurement exists between $24$ and $60$ carbon atoms. ({doc}`charge-balance`)
- **Intact $\mathrm{PAH^- + H}$ and dianions.** Associative detachment is measured only on
  dehydrogenated anions ({cite:t}`oq-Demarais2012`, $7.8\times 10^{-10}\,\mathrm{cm^3\,s^{-1}}$,
  $\pm 50\%$). Thermochemically, $\mathrm{PAH^- + H} \to \mathrm{PAH\text{-}H} + e^-$ is
  exothermic for $\mathrm{C_{24}H_{12}^-}$ ($-0.92\,\mathrm{eV}$) but endothermic for
  $\mathrm{C_{54}H_{18}^-}$ ($+0.12\,\mathrm{eV}$) and $\mathrm{C_{96}H_{24}^-}$
  ($+0.74\,\mathrm{eV}$), motivating the default `associative_detachment = "dehydrogenated"`.
  Applying it to intact anions controls the dense-gas anion fraction wherever
  $7.8\times 10^{-10}\,n({\rm H})$ exceeds photodetachment, from $n({\rm H}) = 9\text{–}84\,\mathrm{cm^{-3}}$
  with old-star light and $0.03\text{–}0.05\,\mathrm{cm^{-3}}$ without: at
  $10^4\,\mathrm{cm^{-3}}$ (with old-star light), the anion fraction of
  $\mathrm{C_{24}H_{12}}\text{–}\mathrm{C_{96}H_{24}}$ drops from
  $4\times 10^{-5}\text{–}0.24$ to $3\times 10^{-7}\text{–}3\times 10^{-4}$. In addition,
  CALIMA currently stops the negative charge ladder at $Z = -1$, omitting dianions ($Z = -2$)
  that become bound for large PAHs ($N_{\rm C} \gtrsim 200\text{–}400$).
  ({doc}`charge-balance`, {doc}`hydrogenation`)
- **Energy partitioning in ion–PAH collisions.** Charge transfer onto a neutral deposits all
  of $\mathrm{IP}({\rm X}) - \mathrm{IP}_0$ into the cation (an upper bound), whereas mutual
  neutralisation deposits nothing (all energy goes to atomic excitation). In a translucent
  cloud mutual neutralisation releases $160\times$ the charge-transfer power.
  ({doc}`charge-balance`)

### Hydrogenation and $\mathrm{H/H_2}$ loss

- **H addition to neutral PAHs.** No gas-phase rate or cross section of H + a neutral,
  dehydrogenated PAH is measured. The default, $0.07\times$ the geometric rate
  ($\sigma_{\rm geo} = 35.7\,\text{\AA}^2\,N_{\rm C}/24$), is {cite:t}`oq-Andrews2016`'s
  transfer of {cite:t}`oq-Betts2006`'s coronene$^+$ efficiency ($7\%$ of Langevin) to a
  geometric reference ($3.6\times 10^{-11}\,\mathrm{cm^3\,s^{-1}}$ for $\mathrm{C_{24}H_{12}}$
  at $100\,\mathrm{K}$, or $2.5\,\text{\AA}^2$). Films give $0.7\text{–}13\,\text{\AA}^2$
  per molecule ({cite:t}`oq-Thrower2012`; {cite:t}`oq-Mennella2012`), DFT gives only barriers
  on intact coronene ($60$, $0$, and $30\,\mathrm{meV}$ for the first three H;
  {cite:t}`oq-RaulsHornekaer2008`), and {cite:t}`oq-Montillaud2013` adopt zero or
  $3\times 10^{-13}\text{–}3\times 10^{-11}\,\mathrm{cm^3\,s^{-1}}$. ({doc}`hydrogenation`)
- **Loss parameters beyond coronene-type cations.** One $(E_0, \Delta S^\ddagger)$ pair per
  channel serves every charge and size. It is measured on cations up to $N_{\rm C} = 24$
  ({cite:t}`oq-West2018`: $\pm 0.6\text{–}1.3\,\mathrm{eV}$,
  $\pm 28\text{–}100\,\mathrm{J\,K^{-1}\,mol^{-1}}$), and the radical pair mixes subsets (six
  $\mathrm{sp}^2$ second-H fits average $3.06\,\mathrm{eV}$ and $5.8\,\mathrm{J\,K^{-1}\,mol^{-1}}$,
  all eight average $3.36\,\mathrm{eV}$ and $10.6\,\mathrm{J\,K^{-1}\,mol^{-1}}$, and CALIMA
  takes {cite:t}`oq-West2018`'s $3.16\,\mathrm{eV}$ with $10\,\mathrm{J\,K^{-1}\,mol^{-1}}$).
  DFT puts the cation's first H at $4.86\text{–}5.2\,\mathrm{eV}$ ({cite:t}`oq-Holm2011`;
  {cite:t}`oq-Paris2014`; {cite:t}`oq-Castellanos2018`) vs. the measured $4.41\,\mathrm{eV}$,
  the neutral's $0.1\text{–}0.5\,\mathrm{eV}$ lower, and the dication's shift has disputed
  sign ($-0.5\,\mathrm{eV}$, {cite:t}`oq-Holm2011`; $+0.34\,\mathrm{eV}$,
  {cite:t}`oq-Paris2014`); no anion is measured. The transition $G_0$ of $\mathrm{C_{54}H_{18}}$
  varies by up to $16\times$ across {cite:t}`oq-West2018`'s second-H pairs. The reaction-path
  degeneracy $g_{\rm rxn}$ is set to $N_{\rm H}$ for the first H and $1$ for the radical,
  whereas {cite:t}`oq-West2018`'s supporting data assign it site by site (coronene$^+$:
  $12 = N_{\rm H}$, reproduced at $E_0 = 4.34\,\mathrm{eV}$; dibenzo[a,l]pyrene first H: $2$,
  second H: $1$, $2$, or $5$). ({doc}`hydrogenation`)
- **Isomer-mediated $\mathrm{H_2}$ loss (H-roaming).** {cite:t}`oq-Castellanos2018` and
  {cite:t}`oq-Castellanos2018b` show that H migration to aliphatic $\mathrm{CH_2}$
  intermediates lowers the $\mathrm{H_2}$-loss barrier enough that for $N_{\rm C} \ge 32$,
  $\mathrm{H_2}$ elimination dominates over sequential H loss. CALIMA does not yet model an
  explicit H-roaming branching fraction, though the measured perylene$^+$ threshold
  ($4.58\,\mathrm{eV}$) already lies below coronene$^+$'s $5.42\,\mathrm{eV}$ direct DFT
  barrier. ({doc}`hydrogenation`)
- **Cold-gas $\mathrm{H_2}$ re-hydrogenation of dehydrogenated cations.** Intact
  $\mathrm{PAH^+}$ does not react detectably with $\mathrm{H_2}$, whereas
  $[\mathrm{PAH{-}H}]^+ + \mathrm{H_2} \to \mathrm{PAH^+} + \mathrm{H}$ becomes competitive
  with atomic-H addition at $n({\rm H_2})/n({\rm H}) \gtrsim 280$ in shielded layers where
  cations survive. This channel is currently set to zero in CALIMA. ({doc}`hydrogenation`)
- **Rates of the deeper dehydrogenated states and $N_{\rm H}$-dependent thresholds.** H and
  $\mathrm{H_2}$ loss rates are computed for $N_{\rm H,0}$ down to $N_{\rm H,0} - 3$; deeper
  states inherit $N_{\rm H,0} - 2$ (even H lost, H loss scaled by $N_{\rm H}$) or
  $N_{\rm H,0} - 3$ (odd H lost), whereas $\mathrm{C_2H_2}$ loss has its own deep-state
  tables (`prepare_deep`). Giving every state its own stripped modes shifts the transition
  $G_0$ by $0.91\times$, $0.54\times$, and $0.65\times$ for $\mathrm{C_{24}H_{12}}$,
  $\mathrm{C_{54}H_{18}}$, and $\mathrm{C_{96}H_{24}}$, and those stripped modes are
  themselves inaccurate. In addition, the default `"charge_averaged"` solver omits
  $N_{\rm H}$-dependent ionisation-potential and electron-affinity shifts (available only in
  the opt-in `"joint"` solver). ({doc}`hydrogenation`)
- **Kinetic energy release and sequential losses.** By default the product of an H loss
  keeps $E - E_0 - \mathrm{KER}$, with a statistical KER, and may lose again
  (`loss_products = "sequential"`, on both hydrogenation chains). The emission cascades take
  the losses as sinks and the products re-emit, so the energy the losses remove is not
  radiated as well. `loss_products = "cold"` restarts the product cold and is kept as a
  bracket. The only measurements are {cite:t}`oq-Ling1995` for the pyrene cation
  ($0.35\,\mathrm{eV}$ for H, $0.24\,\mathrm{eV}$ for consecutive H, $0.61\,\mathrm{eV}$
  for $\mathrm{H_2}$), at microseconds and high excess energy rather than near threshold.
  Measured KER distributions of H loss from PAH cations near threshold would settle it.
  ({doc}`hydrogenation`)
- **Only upper limits for interstellar hydrogenation.** Observed $3.4/3.3\,\mu\mathrm{m}$
  ratios place upper limits on excess hydrogenation ($\langle N_{\rm H}\rangle/N_{\rm H,0} - 1 \lesssim 0.04\text{–}0.09$),
  but no direct anchor constrains the dehydrogenation transition. {cite:t}`oq-Montillaud2013`
  and {cite:t}`oq-Andrews2016` disagree by two to three orders of magnitude on when
  $\mathrm{C_{54}H_{18}}$ dehydrogenates; CALIMA requires $2.9\text{–}3.4$ orders of
  magnitude higher $G_0/n({\rm H})$ than {cite:t}`oq-Montillaud2013` (leaving an unexplained
  $-1.40\,\mathrm{dex}$ residual against {cite:t}`oq-Montillaud2013`'s Fig. 10) and keeps
  $\mathrm{C_{54}H_{18}}$ intact in NGC 7023 where {cite:t}`oq-Andrews2016` find partial
  dehydrogenation. {cite:t}`oq-Ekern1997` and {cite:t}`oq-Ekern1998` measured no critical
  size (cations up to $N_{\rm C} = 24$ dehydrogenate fully in multiphoton lamp experiments).
  The default H-loss rate of the neutral parent is also $1.1\text{–}1.3\,\mathrm{dex}$ below an
  emulation of {cite:t}`oq-Andrews2016`'s network rate in five of six cells.
  ({doc}`hydrogenation`, {doc}`validation`)
- **H on intact and super-hydrogenated anions.** Nothing is measured. {cite:t}`oq-Demarais2012`
  saw associative detachment on dehydrogenated anions only, with no association product. The
  joint chain therefore sets `anion_h_addition = "none"`; `"as_neutral"` or `"scaled"`
  ($7\%$) are brackets that move the super-hydrogenated share of $\mathrm{C_{54}H_{18}}$ in
  shielded gas from $0.03$ to $0.85$. {cite:t}`oq-BauschlicherBakes2001` compute the addition
  as exothermic. ({doc}`hydrogenation`)
- **Loss parameters of extra H (super-hydrogenated states).** The binding energies
  $1.40\,\mathrm{eV}$ (anions, neutrals) and $1.55\,\mathrm{eV}$ (cations) come from
  {cite:t}`oq-Andrews2016` on one duo site of $\mathrm{C_{96}H_{25}}$ and sit at the bottom
  of the literature range: the cation's first seven extra H bind at $1.5\text{–}2.7\,\mathrm{eV}$
  ({cite:t}`oq-Reitsma2014`) or $1.95\text{–}3.6\,\mathrm{eV}$ ({cite:t}`oq-Cazaux2016`), and
  the neutral's at $1.45\,\mathrm{eV}$ (first H) to $\sim 3.25\,\mathrm{eV}$ (second,
  closed-shell; {cite:t}`oq-RaulsHornekaer2008`). Parity alternation is not modelled. The
  entropy $55.6\,\mathrm{J\,K^{-1}\,mol^{-1}}$ is {cite:t}`oq-Ling1995`'s odd-H value used
  by {cite:t}`oq-Andrews2016` and {cite:t}`oq-Murga2022`; {cite:t}`oq-Boschman2015` give
  $20.9\,\mathrm{J\,K^{-1}\,mol^{-1}}$, which lowers the loss rate by $65\times$.
  ({doc}`hydrogenation`)
- **Addition barriers of extra H.** Only coronene$^+$'s second and fourth extra H are
  measured ($72 \pm 6$ and $43 \pm 8\,\mathrm{meV}$; {cite:t}`oq-Boschman2012`). Neutral
  barriers are DFT on coronene ($60$, $0$, and $30\,\mathrm{meV}$,
  {cite:t}`oq-RaulsHornekaer2008`; $28$, $46$, and $64\,\mathrm{meV}$,
  {cite:t}`oq-Boschman2015`), cation barriers beyond $+4$ shift {cite:t}`oq-Boschman2015`'s
  table by one H with {cite:t}`oq-Cazaux2016`'s three magic-number steps, and cross sections
  come from films ($1.1$ and $0.06\,\text{\AA}^2$ per site, {cite:t}`oq-Mennella2012`) vs.
  {cite:t}`oq-Thrower2012`'s $0.7\,\text{\AA}^2$ per molecule and {cite:t}`oq-Foley2018`'s
  gas-phase $\ge 0.45\,\text{\AA}^2$ for abstraction. Eley–Rideal abstraction is applied per
  molecule by {cite:t}`oq-Andrews2016` and per reactive site by {cite:t}`oq-Boschman2015`,
  yielding opposite conclusions on $\mathrm{H_2}$ catalysis. ({doc}`hydrogenation`)
- **Threshold shifts past $+4$ H.** Ionisation potentials and electron affinities of
  super-hydrogenated states are CALIMA's B3LYP $\Delta$SCF calculations up to $+4$ on one
  isomer per count of $\mathrm{C_{24}}$, $\mathrm{C_{54}}$, and $\mathrm{C_{96}}$ (plus
  B3LYP ladders for $\mathrm{C_{27}H_{13}}$, $\mathrm{C_{31}H_{15}}$, and
  $\mathrm{C_{43}H_{17}}$); beyond $+4$ they follow the parity pattern. The only measurement
  is the 1-hydronaphthyl IP ({cite:t}`oq-Sebree2010`). ({doc}`hydrogenation`)
- **Observables and PAHdb records of super-hydrogenated states.** Super-hydrogenated states
  radiate with the parent's emission and absorption, preserving total power but missing the
  one-third drop in aromatic C–H count for coronene at $+4$; the $3.4/3.3\,\mu\mathrm{m}$
  ratio is a C–H-count proxy, and methyl side groups produce the same bands
  ({cite:t}`oq-Yang2020`). Any PAHdb v4.00 record carrying aliphatic H receives aromatic loss
  energies ($4.41$ and $3.16\,\mathrm{eV}$) in `Population` (which warns once).
  ({doc}`hydrogenation`, {doc}`emission`)

### Carbon-skeleton loss and destruction

- **$\mathrm{C_2H_2}$ loss of large and pericondensed cations.** The end-ring barrier
  ($4.50\,\mathrm{eV}$) is measured on cations up to $N_{\rm C} = 16$ and carried to every
  end ring and dication. The pericondensed channel ($7.86\,\mathrm{eV}$ for cations,
  $7.05\,\mathrm{eV}$ for dications) is a DFT barrier for pyrene and coronene only, paired
  with anthracene$^+$'s entropy, degeneracy $g_{\rm rxn} = 1$, and no size or $N_{\rm H}$
  dependence. ({doc}`destruction`)
- **Deep-state $\mathrm{C_2H_2}$ loss.** Deeply dehydrogenated states retain their end-ring
  or pericondensed barrier, and for $N_{\rm H} = 1$ CALIMA has no carbon channel at all.
  ({doc}`destruction`)
- **Bare-skeleton IR and recurrent fluorescence.** PAHdb provides bare skeletons for a few
  sizes ($\mathrm{C_{24}}$, $\mathrm{C_{54}}$, $\mathrm{C_{66}}$, $\mathrm{C_{96}}$, and
  $204$ neutrals of $14\text{–}34$ carbons); other sizes use a size fit (rms $\times 1.95$
  neutrals, $\times 1.28$ cations). Bare ground states are polyradicals with many spin states
  within a few $\mathrm{kcal\,mol^{-1}}$, and BP86 gives $1.9\text{–}3.6\times$ less IR than
  B3LYP for cations and dications ($1.04\times$ for neutrals). Bare RF is off by default
  (`bare_rf = False`; one ad hoc level at $2\,\mathrm{eV}$, $10^7\,\mathrm{s^{-1}}$ when
  enabled), as measured RF is for $\mathrm{C}_N^+$ rings and chains rather than flakes.
  ({doc}`destruction`)
- **Folding size limit, rate, and $\mathrm{C_{66}} \to \mathrm{C_{60}}$ cage tracking.** The
  fold ($10^{15}\,\mathrm{s^{-1}}$, $4.0\,\mathrm{eV}$) is {cite:t}`oq-Berne2015`'s value
  from MD of $\mathrm{C_{96}}$ and $\mathrm{C_{384}}$ applied from $N_{\rm C} = 66$.
  {cite:t}`oq-Zhen2014` observe planar $\mathrm{C_{60}H_{20}^+}$ fragment without forming a
  cage and $\mathrm{C_{66}}$ / $\mathrm{C_{78}}$ fold after losing $\mathrm{C_2}$, the
  opposite order. Full $\mathrm{C_{66}^{\rm cage}} \to \mathrm{C_{60}^{\rm cage}}$ population
  tracking is not yet integrated into `Population`. ({doc}`destruction`)
- **$\mathrm{C_2}$ loss of the $\mathrm{C_{60}}$ cage.** The opt-ins `c60_cage` and
  `c60_berne15` differ by $148\times$ at $2000\,\mathrm{K}$ and $18\times$ at
  $3000\,\mathrm{K}$, and neither measures a PAH flake (nor does the graphite default of
  {cite:t}`oq-Leger1989`). ({doc}`destruction`)
- **Proton-emission barrier beyond $\mathrm{C_{24}}$ and $Z = 10$.** {cite:t}`oq-Holm2011`'s
  DFT barrier fit covers $N_{\rm C} \le 24$ at $Z = 3\text{–}10$ (rms $0.28\,\mathrm{eV}$),
  is extrapolated to $N_{\rm C} = 400$, and reuses H-loss transition-state frequencies. Their
  $\mathrm{C_2H_2^+}$ barrier on naphthalene lies below the proton barrier at $Z = 4\text{–}5$.
  ({doc}`destruction`)
- **Top charge $Z_{\rm top}$ for $N_{\rm C} \ge 60$.** {cite:t}`oq-Holm2011`'s stable ions
  stop at $N_{\rm C} = 24$, and $\mathrm{C_{60}}$ is the only anchor above that ($12$ charges
  seen intact, $14$ computed; CALIMA gives $12$). {cite:t}`oq-Chabot2020`'s $4/60$ boundary
  applies to hot ions. Between $N_{\rm C} = 60$ and $99$, CALIMA caps $Z_{\rm top}$ at
  $0.2\,N_{\rm C}$; the grain ion-emission term applies from $N_{\rm C} \ge 100$.
  ({doc}`destruction`)

### Cosmic rays and hot gas

- **Multifragmentation of large PAHs.** The `"hybrid"` routing breaks the bare skeleton above
  $E' = 1.3\,N_{\rm C}\,\mathrm{eV}$ (the $\mathrm{C_{60}^+}$ onset; $\mathrm{C_{60}^{4+}}$
  opens at half that, {cite:t}`oq-Martin2008`) over a factor $3$ in energy ($\mathrm{C_{60}}$
  spans $80\text{–}240\,\mathrm{eV}$), after hydrogen leaves first. This picture
  ({cite:t}`oq-Zhen2014`; MD of $\mathrm{C_{60}}$ and $\mathrm{C_{240}}$) rests on one
  measured size ($\mathrm{C_{60}}$); no PAH with $N_{\rm C} \ge 40$ has data above
  $\sim 40\,\mathrm{eV}$. ({doc}`energetic-particles`)
- **$\mathrm{C_2H_2^+}$ charge-separation barrier at high charge.** The opt-in
  `passage_charge_separation` uses the larger of {cite:t}`oq-Huo2022`'s coronene dissociation
  energies ($7.0$ and $3.8\,\mathrm{eV}$ at $Z = 2$ and $3$, lower bounds on a barrier) and
  CALIMA's fit to {cite:t}`oq-Holm2011`'s proton-emission barriers, which vanishes near
  $Z = 2.2\sqrt{N_{\rm C}}$ (just above $Z_{\rm top}$ for large PAHs, though at $Z \approx 16$
  vs. $Z_{\rm top} = 10$ for $\mathrm{C_{54}}$). The only published $\mathrm{C_2H_2^+}$
  transition states are naphthalene at $Z = 3\text{–}5$ ({cite:t}`oq-Holm2011`), up to
  $2.4\,\mathrm{eV}$ below the proton law. The channel speeds hot-gas carbon loss for
  $N_{\rm C} \ge 100$ by $4\text{–}11\times$ at $10^6\,\mathrm{K}$. ({doc}`energetic-particles`)
- **Hole left by a close collision.** An ionising close collision on a valence oscillator
  leaves the same hole energy as a photon of that energy. A binary-encounter split
  ({cite:t}`oq-KimRudd1994`) would deposit less energy into the ion and is not implemented.
  ({doc}`energetic-particles`)
- **Charge-beyond passages on large PAHs.** Passages that push a molecule past the charge
  ceiling ($15$ charges, or $\max(15, Z_{\rm top} - Z) + 5$ for emission-limited
  $N_{\rm C} \ge 100$ molecules) or past $Z_{\rm top}$ are counted as full-carbon destruction
  events. For emission-limited molecules the carbon booked in the chain may be low; how
  excess charge splits between ion emission and fragmentation is unmeasured.
  ({doc}`energetic-particles`)
- **Cosmic-ray secondaries and heavy-ion composition.** Secondary electrons produced by
  primary gas ionisation ($\sim 30\,\mathrm{eV}$ each) are omitted, leaving out roughly a
  factor $2$ of ionisation and heating; CRISpy's secondary spectrum would supply them. Heavy
  nuclei are normalised to add $0.51\times$ the proton ionisation ({cite:t}`oq-Padovani2009`),
  using {cite:t}`oq-PDG2022` abundances measured at $10.6\,\mathrm{GeV\,nucleon^{-1}}$
  carried to all energies. ({doc}`energetic-particles`)

### Missing IR carriers

- **Unmodelled spectral carriers:** aliphatic side groups for the $3.4\,\mu\mathrm{m}$
  complex, PAH clusters for the $11.25\,\mu\mathrm{m}$ component, and species responsible for
  the blue shift of the C–C bands. ({doc}`emission`)

## Data wanted

- Vibrational modes, UV cross sections, ionisation potentials, and electron affinities along
  the full dehydrogenation and super-hydrogenation ladders (including $+5$ to $+8$ H and
  aliphatic H-loss barriers), plus C–H stretch calibrations at $Z \ge +3$.
- Controlled UID 18 / UID 19 TD-DFT comparison for $\mathrm{C_{24}H_{12}^+}$, cation
  electronic bands $< 1.1\,\mathrm{eV}$ for $N_{\rm C} = 24\text{–}54$, anion RF rates, and
  gas-phase UV spectra of compact neutral PAHs with $N_{\rm C} \ge 54$.
- Site-resolved barriers, $\Delta S^\ddagger$, and $k(E)$ for H, $\mathrm{H_2}$, and
  H-roaming loss of neutral, anionic, and large ($N_{\rm C} > 24$) PAHs, near-threshold
  KER distributions, gas-phase rates of H + neutral PAH radicals and
  $[\mathrm{PAH{-}H}]^+ + \mathrm{H_2}$, and an observed $3.4\,\mu\mathrm{m}$ discriminant
  between super-H and methyl carriers.
- Barriers and $k(E)$ of $\mathrm{C_2H_2}$ loss from large ($N_{\rm C} > 24$) and
  dehydrogenated cations, electronic levels and IR spectra of bare carbon flakes,
  $\mathrm{C_2}$-loss rates of $\mathrm{C_{60}^+}$ and $\mathrm{C_{66}}$ cages, folding
  rates vs. size and charge, and stability ceilings $Z_{\rm top}$ for $N_{\rm C} \ge 54$.
- Photo-ion recombination rates and temperature dependence for cations with $N_{\rm C} \ge 24$
  or $\mathrm{C_{60}^+}$, thermal attachment rates for $N_{\rm C} = 24\text{–}60$ with known
  $\mathrm{EA}_1$, and pentacene$^-$ vibrational/electronic modes.
- Rate and branching of $\mathrm{PAH^- + H}$ for intact and hydrogen-rich anions, and
  product-state-resolved charge transfer and mutual neutralisation on PAHs.
- EUV ionisation yields for $Z \ge +2$ at any energy and for cations above $20\,\mathrm{eV}$,
  double-to-single photoionisation ratios above $Z = +1$, absolute C 1s ion yields, and
  measured Auger spectra of a PAH.
- Products of dissociative recombination of PAH cations, photoelectron spectra of PAH cations
  (including above $22\,\mathrm{eV}$), and absolute photodetachment cross sections of PAH
  anions from threshold to $3\,\mathrm{eV}$.
- Absolute electron-impact ionisation cross sections of naphthalene or larger PAHs
  ($N_{\rm C} \ge 10$), plus doubly charged and fragment-ion yields from electron impact.
- Carbon-loss and fragment-size yields of PAH ions with $N_{\rm C} \ge 40$ at
  $50\text{–}300\,\mathrm{eV}$, and $\mathrm{C_2H_2^+}$ emission barriers from coronene and
  larger ions at $Z = 3\text{–}8$.
- Carbon-loss rates of a bare PAH in $10^4\text{–}10^5\,\mathrm{K}$ ionised gas and the
  ionisation-state distribution of PAHs in hot plasma.

## References

```{bibliography}
:filter: docname in docnames
:keyprefix: oq-
:labelprefix: oq-
```
