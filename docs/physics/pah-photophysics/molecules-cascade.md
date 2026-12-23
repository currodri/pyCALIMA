(pah-photophysics-molecules-cascade)=
# Molecules, modes and the vibrational cascade

The molecule library (PAHdb v4.00), the vibrational modes of each charge and hydrogenation state, the density of states, and how an absorbed photon's energy cascades down through IR emission and recurrent fluorescence.

A PAH that absorbs a UV photon keeps almost all the energy as vibrations. Everything pahchem
computes afterwards (IR emission, H loss, fragmentation, the fraction of the energy that ends in
the gas) is a competition between a handful of rates that depend on that vibrational energy $E$.
This page defines the molecules and the modes those rates are built from, and the rates themselves.
Absorption is on {doc}`absorption`, and the loss channels on {doc}`hydrogenation` and
{doc}`destruction`.

## The molecule library

The library is the set of molecules pahchem's population model follows. Each molecule carries the
harmonic modes of every charge state computed for it.

The modes come from the NASA Ames PAH database, version 4.00 (Ricca et al. 2025). Its spectra are
B3LYP/6-31G* harmonic frequencies and intensities (4-31G for a few large states), computed with Gaussian.
PAHdb stores the frequencies already scaled to match gas-phase experiments, by one factor for each of
three frequency ranges (0.9794, 0.9691 and 0.9597, the B3LYP/6-31G* factors of Bauschlicher et al. 2018; the
factors printed in Ricca et al. 2025 differ, see {doc}`open-questions`). pahchem **uses the frequencies as written**: it applies no second scaling and
no shift (Ricca et al. 2025 find none is needed). The intensities are in km mol$^{-1}$ and become Einstein
coefficients through

$$
A_i = 8\pi c\,\tilde\nu_i^2\,S_i = 1.2512\times10^{-7}\,\tilde\nu_i^{2}\,I_i
\quad[\mathrm{s^{-1}}],
$$

for $\tilde\nu_i$ in cm$^{-1}$ and $I_i$ in km mol$^{-1}$ (the line strength is $S_i = 10^5 I_i/N_A$,
Mattioda et al. 2020, eq. 7). In the harmonic cascade a mode holding $v$ quanta emits at the rate $v A_i$.

**What is selected.** A molecule enters if it is a pure C/H skeleton with at least 21 carbon atoms and
both a neutral and a cation in PAHdb. Charge states of one bond graph are grouped into one molecule.
Where PAHdb holds two entries for the same graph and charge, the lower UID is kept. The charges kept
are the contiguous ladder around the neutral, from $-1$ up to $+3$. The ionisation threshold between
two charges is the difference of PAHdb's total energies where both states were computed at the same
level of theory, and a fit in $N_{\rm C}^{-1/2}$ otherwise. PAHdb entries with hydrogen outside the
aromatic edges (super-hydrogenated, methylated) are separate molecules and enter only with
`include_superh=True`. The census of the default library:

| Charge | States | With super-H |
|---|---|---|
| $-1$ | 715 | 725 |
| $0$ | 1417 | 1445 |
| $+1$ | 1417 | 1445 |
| $+2$ | 738 | 766 |
| $+3$ | 7 | 7 |
| total | 4294 | 4388 |

The library has 1417 molecules (1445 with super-H) with $N_{\rm C}$ from 22 to 268, of which 57 (66)
have an odd number of H atoms. Nineteen have PAHdb's bare carbon skeleton as well.

```{figure} ../../_static/pah_photophysics/01-molecules-cascade/census.png
:width: 80%
:alt: Histogram of the number of library molecules against the number of carbon atoms, stacked by the highest charge computed.

The library's molecules by number of carbon atoms, stacked by the highest charge PAHdb computed for
them. The peak just below 100 is $N_{\rm C}=94$ alone, with 218 molecules.
```

### Quality control of the PAHdb spectra

Some PAHdb v4.00 entries contain a single mode that is not physical, with an intensity hundreds of
times the usual one or a frequency beyond any C-H stretch. In a cascade such a mode would carry most of
the emission, and every rate of that molecule would be wrong. A state is dropped when it fails either rule:

1. it has a mode above 3300 cm$^{-1}$ (the highest C-H stretch in the library is 3166 cm$^{-1}$); or
2. its most intense mode exceeds $2\times10^{4}$ km mol$^{-1}$ and carries more than half of the
   state's IR power at 1000 K. (The median strongest band of a state is 502 km mol$^{-1}$, and the
   99th percentile 7440 km mol$^{-1}$.)

Dropping a neutral or a cation removes the molecule; dropping a dication ends its ladder at $+1$, and
dropping an anion starts it at 0. The ten records that fail are listed in `population.V400_QC_DROPPED`:

| PAHdb UID | Molecule (neutral UID) | Charge | Outlier mode | Share of 1000 K IR power |
|---|---|---|---|---|
| 562 | C$_{82}$H$_{24}$ (561) | $+1$ | 47687 km mol$^{-1}$ at 1709 cm$^{-1}$ | 86 % |
| 566 | C$_{98}$H$_{28}$ (565) | $+1$ | mode at 3938 cm$^{-1}$ | rule 1 |
| 4434 | C$_{98}$H$_{28}$ (565) | $+2$ | mode at 4440 cm$^{-1}$ | rule 1 |
| 6294 | C$_{48}$H$_{26}$ (3912) | $+2$ | 22593 km mol$^{-1}$ at 1754 cm$^{-1}$ | 78 % |
| 6536 | C$_{84}$H$_{24}$ (6512) | $+1$ | 767221 km mol$^{-1}$ at 1747 cm$^{-1}$ | 91 % |
| 7388 | C$_{116}$H$_{32}$ (7389) | $-1$ | 304495 km mol$^{-1}$ at 1665 cm$^{-1}$ | 87 % |
| 9398 | C$_{94}$H$_{26}$ (9408) | $+1$ | 23682 km mol$^{-1}$ at 1632 cm$^{-1}$ | 51 % |
| 9470 | C$_{94}$H$_{26}$ (9481) | $+1$ | 23849 km mol$^{-1}$ at 1643 cm$^{-1}$ | 55 % |
| 9649 | C$_{94}$H$_{26}$ (563) | $+1$ | 295437 km mol$^{-1}$ at 1796 cm$^{-1}$ | 91 % |
| 10180 | C$_{60}$H$_{20}$ (10190) | $+1$ | 355549 km mol$^{-1}$ at 1758 cm$^{-1}$ | 91 % |

Seven molecules leave the library (C$_{60}$H$_{20}$, C$_{82}$H$_{24}$, C$_{84}$H$_{24}$, C$_{98}$H$_{28}$ and three
C$_{94}$H$_{26}$), C$_{48}$H$_{26}$ loses its dication and C$_{116}$H$_{32}$ its anion. In the dropped
states the outlier mode carries 39 to 83 % of the energy radiated by a 10 eV cascade. For C$_{84}$H$_{24}^+$ it
sets $k_{\rm IR}$ at 5 eV to 4490 s$^{-1}$ against 678 s$^{-1}$ without it.

```{figure} ../../_static/pah_photophysics/01-molecules-cascade/qc.png
:width: 90%
:alt: Stick spectra of two dropped PAHdb states on a logarithmic intensity axis, with the outlier mode marked.

Two dropped spectra, with the outlier mode in red. (a) C$_{84}$H$_{24}^+$: one mode at 1747 cm$^{-1}$ lies
far above the $2\times10^{4}$ km mol$^{-1}$ line (dashed) and carries 91 % of the IR power at 1000 K.
(b) C$_{98}$H$_{28}^+$: a mode at 3938 cm$^{-1}$, beyond the 3300 cm$^{-1}$ limit (dotted).
```

Two suspicious states are **kept** because the rules do not catch them. The neutral C$_{52}$H$_{18}$
(UID 10470) has a mode of 35733 km mol$^{-1}$ at 92 cm$^{-1}$, outside every IR window. The dication of
C$_{216}$H$_{36}$ (UID 615) has a mode of 88846 km mol$^{-1}$ at 1007 cm$^{-1}$, but no single mode
dominates its power.

## Modes of the other states

The cascade of a molecule depends on its modes, and a molecule that has lost or gained hydrogen has
different ones. This section says which modes each state uses.

- **Charge states.** Each charge has its own PAHdb modes, so a cation is not a neutral with a different
  threshold. Charges above the highest one computed take the modes of that highest state.
- **Fewer hydrogens.** PAHdb has few dehydrogenated species, so the population builds the modes of a
  state with $N_{\rm H}-n$ hydrogens from the parent (`PAHSpecies.stripped`). For each missing H it removes
  one C-H stretch (2600 to 3200 cm$^{-1}$), one in-plane bend (1050 to 1350 cm$^{-1}$) and one
  out-of-plane bend (700 to 950 cm$^{-1}$), always the least intense mode, and rescales the Einstein
  coefficients left in each window so that they sum to $N_{\rm H}'/N_{\rm H}$ of the window's total. The
  population removes at most three H.
- **Bare skeletons.** Where PAHdb has the bare carbon skeleton (19 library molecules) its modes are used.

Against the few dehydrogenated PAHdb entries, the thermal IR power of the stripped modes is right to
a few per cent for one or two H lost. At 300 / 800 / 1500 K it is 0.98 / 1.00 / 1.02 of PAHdb's for
C$_{96}$H$_{23}$ and 0.86 / 0.91 / 0.99 for C$_{96}$H$_{22}$, in line with Bauschlicher & Ricca (2013), who
find that one or two H lost barely change the spectra. It fails for dications (2.4 to 2.6 times too much
for C$_{96}$H$_{23}^{2+}$) and for bare skeletons (0.08 to 0.18), because a dehydrogenated state gains bands
(a weak 5.1 $\mu$m C-C band, accidental cation bands, the strong C-C band of a bare skeleton) that no
rescaling of the parent's modes produces.

## Density of states and temperature

The rates below depend on the number of ways of sharing the energy $E$ among the modes, the vibrational
density of states $\rho(E)$, which is counted exactly for a harmonic molecule.

pahchem counts states with the Beyer-Swinehart algorithm: each frequency is rounded to the grid
(1 cm$^{-1}$, 2 cm$^{-1}$ in the cascade) and the count is updated mode by mode, $c(E) \mathrel{+}= c(E-\nu_k)$,
from $c(0)=1$. For large molecules at high energy the count overflows a double, so the counts carry an
exponential tilt that cancels in every ratio of densities. Rates use $\rho$ averaged over 100 cm$^{-1}$,
because a grid count is spiky where states are sparse. The semi-classical Whitten-Rabinovitch form is
used only for checks.

The temperature of an isolated molecule is the microcanonical one,

$$
\frac{1}{k_{\rm B}T_{\rm micro}(E)} = \frac{d\ln\rho}{dE},
$$

which differs from the canonical temperature $T_{\rm can}$, the one of a heat bath whose mean vibrational
energy equals $E$. Above 1 eV the two agree within 3 % (C$_{24}$H$_{12}$ and C$_{54}$H$_{18}$);
below about 0.5 eV the windowed count is too sparse for $T_{\rm micro}$ to be reliable.

```{figure} ../../_static/pah_photophysics/01-molecules-cascade/temperature.png
:width: 80%
:alt: Microcanonical and canonical temperature against internal energy for C24H12 and C54H18, nearly on top of each other.

Microcanonical (solid) and canonical (dashed) temperature against internal energy for the neutrals C$_{24}$H$_{12}$
and C$_{54}$H$_{18}$. At 10 eV the larger molecule is at 1100 K against 1800 K.
```

## The vibrational cascade

After an absorption the molecule sits at some energy $E$ and loses it in jumps: IR photons, recurrent
fluorescence photons, or the loss of an H atom or a fragment. The rates of those jumps decide which
happens first.

**IR emission.** The probability that mode $i$ holds $v$ quanta at total energy $E$ is a ratio of densities of
states, so the photon rate of mode $i$ is exactly (Stockett et al. 2020, eq. 1; Subramani et al. 2025, eq. 2)

$$
k_i(E) = A_i \sum_{v\ge1} \frac{\rho(E - v\,h\nu_i)}{\rho(E)}.
$$

Each emission takes the molecule from $E$ to $E-h\nu_i$. The sum over $v$ is kept, though $v=1$ alone gives
84 to 97 % of the emitted power. The total $k_{\rm IR}$ is the sum over modes. The harmonic cascade
reproduces measured storage-ring IR cooling within a factor 2 (Stockett et al. 2020, 2025). A thermal
approximation, $A_i/(e^{h\nu_i/kT}-1)$ at $T_{\rm can}$, is kept as a check: it gives 1.06 of the exact
power at 0.5 eV and 1.01 at 10 eV for C$_{24}$H$_{12}$, but overestimates the C-H stretch by 23 % at 2 eV, as
Draine & Li (2001) note.

**Recurrent fluorescence (RF).** A molecule at energy $E$ is sometimes in a low-lying electronic state $n$,
$E_n$ above the ground state, and can emit a visible or near-IR photon from there. This is the
Boltzmann-like probability $\rho(E-E_n)/\rho(E)$ times the emission rate of the state, and it removes
$E_n$ at once (Léger et al. 1988, in the form of Stockett et al. 2023, eqs. 14-15, and Subramani et al. 2025, eq. 3):

$$
k_n^{\rm RF}(E) = A_n\,\frac{\rho(E-E_n)}{\rho(E)},
\qquad
A_n = \frac{8\pi^2 e^2}{m_e c}\,\tilde\nu_n^{2} f_{0n} = 0.667\,\tilde\nu_n^{2} f_{0n}\ \mathrm{s^{-1}},
$$

with $\tilde\nu_n$ in cm$^{-1}$ and $f_{0n}$ the absorption oscillator strength. The excited state is
given the ground state's density of states, and the degeneracy factors cancel. RF competes with IR when
$E_n$ is small, because each photon removes 1 to 3 eV against 0.1 to 0.4 eV for an IR photon.

**Master equation.** The probability $g(E)$ of the energy bins evolves by the jumps above. With $s$
running over the IR modes ($\epsilon_s = h\nu_s$) and the RF levels ($\epsilon_s = E_n$),

$$
\frac{dg(E)}{dt} = \sum_s\left[k_s(E+\epsilon_s)\,g(E+\epsilon_s) - k_s(E)\,g(E)\right]
+ (\text{absorption}) - k_{\rm diss}(E)\,g(E),
$$

on a grid of bins (200 cm$^{-1}$ wide in `BaselineModel`). A jump that lands between two bins is split
between them so that the mean energy is conserved. The absorbed and the radiated energy therefore
balance to round-off on the grid, which the tests use as a check. Two solutions are used:

- the **single-photon yield**: the probability that a molecule raised to $E$ ends in each channel
  (IR cooling, H loss, ...) before it has cooled, with the dissociation channels as sinks
  (Draine & Li 2001, eq. 14; Montillaud et al. 2013 for the bins);
- the **steady state under continuous irradiation**, with multiphoton heating. A molecule that dissociates is
  re-injected cold (a renewal process, as in Montillaud et al. 2013), so a channel's rate is
  $\sum_E P(E)k_c(E)$. This holds while $k_c$ is small against the absorption rate, which is when $P(E)$
  has time to reach its quasi-stationary form.

```{figure} ../../_static/pah_photophysics/01-molecules-cascade/cascade.png
:width: 100%
:alt: Rates of IR emission, recurrent fluorescence and H loss of coronene cation against internal energy, and the mean internal energy against time after a 10 eV absorption with and without recurrent fluorescence.

(a) The rates of the three processes for C$_{24}$H$_{12}^+$ (PAHdb v4.00 modes, Malloci et al. 2007
levels). RF overtakes IR near 9 eV and H loss overtakes both near 12 eV. (b) The mean internal energy after
a 10 eV absorption, cooling continuously with IR only and with IR and RF (no dissociation). RF cuts the
time to cool from 10 to 2 eV from 0.81 s to 0.53 s.
```

### Recurrent fluorescence in each model

RF needs the electronic levels $(E_n, f_{0n})$ of the cation, and what is on depends on where
the levels come from. The levels are read off an absorption spectrum: each band between 0.5 and 3.1 eV
becomes one level at its peak, with $f$ from the band's integral, if $f \ge 10^{-4}$.

- `Params.recurrent_fluorescence = True` and `Params.rf_levels = "malloci07"` are the defaults.
- `BaselineModel`'s named parents get the TD-DFT spectra of Malloci et al. (2007): coronene$^+$ for
  C$_{24}$ (levels at 0.60, 1.70, 2.10 and 2.85 eV) and circumcoronene$^+$ for C$_{54}$.
- Population molecules have no Malloci spectrum, so **RF is off in the population** unless
  `rf_levels="uvlib"` is chosen. That option takes the levels from the TD-DFT absorption library and
  is opt-in because those levels disagree with Malloci et al. (2007) by large factors: for C$_{24}$H$_{12}^+$
  the RF rate is 2.5 to 5 times Malloci's, or 0.003 to 0.3 times, depending on the structure assumed; for
  C$_{54}$H$_{18}^+$ it is 17 to 210 times Malloci's for the mixed structure.
- Only cations carry levels. No RF has been measured for a neutral PAH, and none for a PAH anion.

The library's levels were examined on the absorption page ({doc}`absorption`): they agree with Malloci et al.
(2007) for C$_{54}$H$_{18}^+$ but not for C$_{24}$H$_{12}^+$, and the rate jumps between neighbouring sizes.
That check failed, so the population's RF stays off.

Storage-ring experiments give measured RF rates to test the model. With Malloci levels on the PAHdb v4.00
modes, the model is below both measurements:

| Ion | $E$ (eV) | Measured (s$^{-1}$) | Model (s$^{-1}$) | Model / measured |
|---|---|---|---|---|
| tetracene$^+$ (Bernard et al. 2023, Table 3) | 7.0 | 139 | 65 | 0.47 |
| | 8.0 | 391 | 205 | 0.52 |
| | 9.0 | 874 | 527 | 0.60 |
| | 9.4 | 1150 | 731 | 0.64 |
| anthracene$^+$ (Martin et al. 2013) | 6.6 | 120 | 39 | 0.33 |
| | 6.7 | 200 | 45 | 0.23 |
| | 6.8 | 250 | 52 | 0.21 |

The model reaches about 0.5 of the tetracene rates and about 0.2 of the anthracene ones. This is expected:
oscillator strengths at the equilibrium geometry are a lower bound on the RF strength, because
vibronic (Herzberg-Teller) coupling can raise it by orders of magnitude (Stockett et al. 2023: $f = 0.011$ against
$10^{-4}$ for the 1-cyanonaphthalene cation; Subramani et al. 2025, section 2.2).

```{figure} ../../_static/pah_photophysics/01-molecules-cascade/rf_storage_ring.png
:width: 100%
:alt: Recurrent fluorescence rate against internal energy for tetracene and anthracene cations, model against storage-ring data.

The model's RF rate against the storage-ring measurements for (a) tetracene$^+$ (Bernard et al. 2023) and
(b) anthracene$^+$ (Martin et al. 2013), with the Malloci et al. (2007) levels (solid red) and the opt-in
TD-DFT library levels (dashed; for anthracene, 14 carbon atoms, an extrapolation). The blue curve is the model's
total IR photon rate.
```

## The C-H stretch intensity scale

B3LYP/6-31G* overestimates the intensity of the C-H stretches, and the stretches set the cascade at
high $E$. `Params.stretch_scale` multiplies the Einstein coefficients of the modes in the stretch window (2600
to 3200 cm$^{-1}$) in every cascade. The default is 1: PAHdb as released. Two opt-in values are provided,
both defined as the ratio of the laboratory to the computed stretch intensity:

| Name | Factor | In dex | Source |
|---|---|---|---|
| (default) | 1 | 0 | PAHdb v4.00 as released |
| `GAS_STRETCH_SCALE` | 0.68 | $-0.17$ | gas phase: median of four molecules, B3LYP/6-31G* stretches 45, 11, 54 and 60 % above experiment (Yang et al. 2017); Lemmens et al. (2023) find $-0.18$ from the oop/stretch ratio |
| `MATRIX_STRETCH_SCALE` | 0.51 | $-0.29$ | matrix isolation: median of 35 neutrals against PAHdb's experimental spectra |

The matrix value is stronger than the gas-phase range ($-0.05$ to $-0.20$), probably because matrix
isolation suppresses the stretch intensities. Both are calibrated on neutrals and applied to every charge. The
gas-phase 3 $\mu$m band is redistributed by Fermi resonances (Maltseva et al. 2015, 2016), so a harmonic scale is
an average over the band.

The default of 1 was kept after the fit of the PDRs4All Orion Bar templates (clean-up topic 8). At 1 the model's
3.3/(11.0+11.2) ratio is 0.70 of the observed one with the default band convention, and 0.56 to 0.80 across the
conventions; the gas and matrix scales lower it to 0.5 to 0.6, for an rms residual only 2 to 4 % lower. The 3.3
$\mu$m deficit is an open question ({doc}`open-questions`); the gas and matrix scales are brackets.

A second factor, `Params.ir_scale`, multiplies every IR Einstein coefficient. It is **ad hoc**: a sensitivity
knob (the entry "IR x3" of the sensitivity analysis), not a model. Anharmonic emission is expected to raise the
IR rate by at most a factor 2 (Stockett et al. 2025). Both factors are applied in one place, `scaled_einstein_a`,
so every cascade of every model sees the same coefficients.

## Choices and parameters

| Choice | Default | Options | Source |
|---|---|---|---|
| Molecule library | `library_v400`, $N_{\rm C}$ 21 to 384, no super-H | `include_superh`, `min_nc`, `max_nc` | PAHdb v4.00 (Ricca et al. 2025) |
| Data QC | `qc="drop"` | `"off"` | rules above |
| Frequencies | as written in PAHdb | none | Ricca et al. (2025) |
| `modes` | `"parent"` (`BaselineModel`) | `"stripped"`; the population always strips | this page |
| `recurrent_fluorescence` | `True` | `False` | Léger et al. (1988) |
| `rf_levels` | `"malloci07"` (off in the population) | `"uvlib"`, `"none"` | Malloci et al. (2007) |
| `stretch_scale` | 1 | `GAS_STRETCH_SCALE`, `MATRIX_STRETCH_SCALE` | Yang et al. (2017) |
| `ir_scale` | 1 | any factor (**ad hoc**) | sensitivity only |
| `de_cm`, `e_max_ev` | 200 cm$^{-1}$, 45 eV (`BaselineModel`) | the population raises on other values | numerical |

The open items of this page (the PAHdb scale factors, the RF levels of the population, anharmonicity)
are on {doc}`open-questions`.
