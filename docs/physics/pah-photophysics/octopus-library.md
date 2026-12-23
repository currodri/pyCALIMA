(pah-photophysics-octopus-library)=
# Appendix: The Octopus TD-DFT photoabsorption library

Full parameter specification, molecular roster, post-processing pipeline, and model
comparisons for reproducing CALIMA's 92-spectrum real-time TD-DFT photoabsorption
library from scratch.

CALIMA's default UV–X-ray cross sections (`external_data/pahchem/pah_uv_library.npz`)
and per-molecule cation RF levels (`external_data/pahchem/pah_uv_rf_levels.npz`) are
assembled from **92 real-time, real-space TD-DFT calculations** (23 PAH molecules across
four charge states $Z \in \{-1, 0, +1, +2\}$) computed with **Octopus 16.4**
({cite:t}`oct-TancogneDejean2020`). The entire generation, post-processing, and quality-gate
workflow is scripted inside `diagnostics/pahchem/octopus/` (`make_run.py`,
`make_dial3_library.py`, `build_library.py`).

## Molecule selection and geometry provenance

Each of the 20 larger and non-compact library molecules (80 states, $N_{\rm C} \ge 24$)
uses its per-charge-state equilibrium geometry optimised at **B3LYP/6-31G\*** in the
NASA Ames PAHdb v4.00 XML archive ({cite:t}`oct-Ricca2025`). The three small compact
anchors ($\mathrm{C_{16}H_{10}}$ pyrene, $\mathrm{C_{24}H_{12}}$ coronene, and
$\mathrm{C_{32}H_{14}}$ ovalene; 12 states) instead adopt the B3LYP database geometries of
{cite:t}`oct-Malloci2007` for $Z \in \{-1, 0, +1\}$—specifically, all three cations use
their own relaxed cation geometries (e.g., Jahn–Teller-distorted $D_{2h}$ for coronene$^+$),
`coronene-` uses its relaxed $D_{2h}$ anion geometry while `pyrene-` and `ovalene-` share
the neutral geometry—and all three dications ($Z = +2$) use the neutral geometry
(`coronene+2` as a spin-polarised triplet; `pyrene+2` and `ovalene+2` as closed-shell
singlets). The 23 retained molecules span eight anchor sizes $N_{\rm C} \in \{16, 24, 32,
42, 54, 96, 150, 216\}$ ({numref}`tbl-oct-roster`), pairing the compact
circumcoronene-type family with non-compact PAHdb v4.00 isomers spanning compactness index
$N_{\rm H} / \sqrt{6 N_{\rm C}} \approx 1.0\text{–}1.67$ across the full library
($1.0\text{–}1.5$ across the $\mathrm{C_{24}}\text{–}\mathrm{C_{42}}$ non-compact subset).

:::{table} Complete roster of the 23 PAH molecules (92 charge states, $-1 \le Z \le +2$) included in CALIMA's Octopus 16.4 TD-DFT library (`diagnostics/pahchem/octopus/make_dial3_library.py` and `build_library.py`). One attempted $\mathrm{C_{42}}$ isomer (`C42H24_3973`, whose $+1$ state UID 3971 hit a LAPACK `dsyev` NaN in Octopus) was excluded because only complete four-charge ladders enter `build_library.py`.
:name: tbl-oct-roster

| Size $N_{\rm C}$ | Family / Label | Structure axis | Geometry provenance ($-1, 0, +1, +2$) | Notes |
|---:|---|---|---|---|
| 16 | `pyrene` ($\mathrm{C_{16}H_{10}}$) | `compact` & `mixed` | Malloci+07 ($Z=-1,0,+1$; $-1$ uses $Z=0$); $Z=0$ geom for $+2$ | Only size anchor at $N_{\rm C}=16$; closed-shell singlet at $+2$ |
| 24 | `coronene` ($\mathrm{C_{24}H_{12}}$) | `compact` & `mixed` | Malloci+07 ($-1$ $D_{2h}$, $0$ $D_{6h}$, $+1$ $D_{2h}$); $Z=0$ geom for $+2$ | Dication run as spin-polarised triplet; see {doc}`absorption` |
| 24 | `C24H14_538` | `mixed` only | PAHdb v4.00 UIDs 550, 538, 549, 6322 | Non-compact isomer at $N_{\rm C}=24$ |
| 32 | `ovalene` ($\mathrm{C_{32}H_{14}}$) | `compact` & `mixed` | Malloci+07 ($Z=-1,0,+1$; $-1$ uses $Z=0$); $Z=0$ geom for $+2$ | Closed-shell singlet at $+2$ |
| 32 | `C32H14_591`, `C32H18_535`, `C32H18_536` | `mixed` only | PAHdb UIDs (593,591,592,4437), (545,535,544,4427), (547,536,546,4428) | Three non-compact isomers at $N_{\rm C}=32$ |
| 42 | `C42H16_620`, `C42H18_134`, `C42H20_3983`, `C42H22_3970` | `mixed` only | PAHdb UIDs (3168,620,3167,4450), (136,134,135,4332), (3980,3983,3977,6315), (3968,3970,3966,6313) | `C42` omitted from `compact` (interpolated between $\mathrm{C_{32}}$ and $\mathrm{C_{54}}$); `C42H24_3973` dropped |
| 54 | `C54H18` (circumcoronene) | `compact` & `mixed` | PAHdb UIDs 46, 37, 38, 44 | Compact anchor |
| 54 | `C54H20_3176`, `C54H24_3870`, `C54H28_3826`, `C54H30_3835` | `mixed` only | PAHdb UIDs (3178,3176,3177,6045), (3898,3870,3907,6285), (3823,3826,3857,6265), (3832,3835,3829,6268) | `C54H30_3835` ($Z=-1$) converged with `--shared-electron` ($0.5/0.5$) |
| 96 | `C96H24` (circumcircumcoronene) | `compact` & `mixed` | PAHdb UIDs 114, 108, 111, 112 | Compact anchor; production MPI scaling baseline |
| 96 | `C96H22_699`, `C96H28_3373`, `C96H30_3317` | `mixed` only | PAHdb UIDs (701,699,700,4476), (3372,3373,3371,6119), (3321,3317,3342,6104) | Non-compact isomers at $N_{\rm C}=96$ |
| 150 | `C150H30` | `compact` & `mixed` | PAHdb UIDs 614, 612, 613, 4444 | Compact anchor |
| 150 | `C150H36_4010` | `mixed` only | PAHdb UIDs 4026, 4010, 4036, 6325 | Non-compact isomer at $N_{\rm C}=150$ |
| 216 | `C216H36` | `compact` & `mixed` | PAHdb UIDs 622, 615, 621, 4445 | `C216H36` ($Z=+1$) converged with `--shared-hole` ($0.5/0.5$) |

:::

## Octopus 16.4 settings and reproducible input files

Every run adapts the methodology of {cite:t}`oct-Malloci2007` ({cite:t}`oct-Malloci2004`)
for Octopus 16.4, with a tighter spatial grid spacing ($\Delta x = 0.25\,\text{Å}$
instead of $0.30\,\text{Å}$) because test runs with Octopus 16.4's `standard`
Troullier–Martins LDA pseudopotentials at $0.30\,\text{Å}$ systematically overestimated
coronene's integrated oscillator strength to $30\,\mathrm{eV}$ by $\sim 10\%$ and blue-shifted
bands by $+0.2\,\mathrm{eV}$, whereas $0.25\,\text{Å}$ and $0.20\,\text{Å}$ agree to
better than $1\%$ ({numref}`tbl-oct-settings`). Open-shell species (all odd-electron
doublets and triplet dications) run spin-polarised (`SpinComponents = spin_polarized`)
with `ExtraStates = 4` and explicit fixed occupations to prevent the unpaired spin from
hopping between channels across SCF iterations (two quasi-degenerate doublets—`C216H36+`
with $0.8\,\mathrm{meV}$ splitting and `C54H30_3835-` with $0.05\,\mathrm{eV}$
splitting—required $0.5/0.5$ fractional orbital occupations to converge).

:::{table} Octopus 16.4 simulation parameters generated by `diagnostics/pahchem/octopus/make_run.py` and `make_dial3_library.py`.
:name: tbl-oct-settings

| Setting | Value | Rationale & notes |
|---|---|---|
| Code version | Octopus 16.4 | Executed across workstation (`-1..+2` small anchors) and HPC cluster (`ParStates=4`, `ParDomains=32`, 128-core nodes) |
| Exchange–correlation | `lda_x + lda_c_pz` (TD-LDA) | Real-time Kohn–Sham with Perdew–Zunger LDA ({cite:t}`oct-Malloci2007`) |
| Pseudopotentials | `PseudopotentialSet = standard` | Troullier–Martins LDA norm-conserving pseudopotentials |
| Real-space grid | `Spacing = 0.25*angstrom` | Converged to $<1\%$ against $0.20\,\text{Å}$; improves on $0.30\,\text{Å}$ |
| Simulation box | `BoxShape = minimum`, `Radius = 5.0*angstrom` | Union of $5\,\text{Å}$ atom-centred spheres ($4\,\text{Å}$ free space + $1\,\text{Å}$ absorber) |
| Ground-state SCF | `ConvRelDens = 1e-7`, `LCAOStart = lcao_none` | Random start avoids OpenBLAS `DSYGVD` workspace failure on multi-rank runs |
| TD propagator & duration | `TDPropagator = aetrs`, `TDTimeStep = 0.002/eV`, `TDPropagationTime = 20/eV` | Explicitly evolved $T_{\rm prop} = 20\,\hbar\,\mathrm{eV^{-1}}$ ($\sim 10{,}000$ steps), giving Fourier resolution $\sim 2\pi\hbar/T_{\rm prop} \approx 0.31\,\mathrm{eV}$ |
| Perturbation & absorber | `TDDeltaStrength = 0.01/angstrom`, `AbsorbingBoundaries = mask`, `ABWidth = 1.0*angstrom` | Three orthogonal electric-field $\delta$-kicks along $x, y, z$; mask absorber |
| Orientation average | `oct-propagation_spectrum` ($\Delta E_{\rm sp} = 0.05\,\mathrm{eV}$ to $150\,\mathrm{eV}$) & `octopus_sigma` ($\Delta E_{\rm TD} = 0.02\,\mathrm{eV}$) | `oct-propagation_spectrum` provides a diagnostic check ($\sim 98.8\%$ valence $f$-sum for compact anchors); `build_library.py` transforms the kicks' `multipoles` directly onto $\Delta E_{\rm TD} = 0.02\,\mathrm{eV}$ |

:::

Input blocks generated verbatim by `make_run.py` for reproducing an open-shell doublet
cation (`gs/inp`, `td_x/inp`—repeated for `y`, `z`—and `spectrum/inp`; `make_dial3_library.py`
appends `ParStates = 4` and `ParDomains = 32` to `td_*/inp` for 128-core MPI runs):

```text
# gs/inp
CalculationMode = gs
UnitsOutput = eV_angstrom
XYZCoordinates = "../geom.xyz"
ExcessCharge = 1
SpinComponents = spin_polarized
XCFunctional = lda_x + lda_c_pz
PseudopotentialSet = standard
Spacing = 0.25*angstrom
BoxShape = minimum
Radius = 5.0*angstrom
ConvRelDens = 1e-7
MaximumIter = 300
LCAOStart = lcao_none
ExtraStates = 4
%Occupations
  1 | 1 | 0
  1 | 0 | 0
%
```

```text
# td_x/inp (restart/gs copied from gs/restart/gs)
CalculationMode = td
UnitsOutput = eV_angstrom
XYZCoordinates = "../geom.xyz"
ExcessCharge = 1
SpinComponents = spin_polarized
XCFunctional = lda_x + lda_c_pz
PseudopotentialSet = standard
Spacing = 0.25*angstrom
BoxShape = minimum
Radius = 5.0*angstrom
TDPropagator = aetrs
TDTimeStep = 0.002/eV
TDPropagationTime = 20.0/eV
TDDeltaStrength = 0.01/angstrom
TDPolarizationDirection = 1
AbsorbingBoundaries = mask
ABWidth = 1.0*angstrom
ExtraStates = 4
%Occupations
  1 | 1 | 0
  1 | 0 | 0
%
```

```text
# spectrum/inp (diagnostic orientation-averaged check; multipoles.1..3 from td_x..z)
UnitsOutput = eV_angstrom
PropagationSpectrumMaxEnergy = 150*eV
PropagationSpectrumEnergyStep = 0.05*eV
```

And the CLI sequence to generate the Slurm suite, ingest the small compact anchors
(`pyrene`, `coronene`, `ovalene`, $Z \in \{-1, 0, +1, +2\}$), and assemble both shipped
`.npz` tables (`--anchors` and `--rf-levels`):

```bash
python diagnostics/pahchem/octopus/make_dial3_library.py --set library --out runs/library
python diagnostics/pahchem/octopus/make_dial3_library.py --set small   --out runs/small
python diagnostics/pahchem/octopus/build_library.py \
    --root runs/library --isomer-root runs/small \
    --small-root runs/small_compact --dications-root runs/dications \
    --shift 0.4 --ck-edge src/pycalima/data/external_data/pahchem/gordon03_pyrene_kedge.dat \
    --anchors src/pycalima/data/external_data/pahchem/pah_uv_library.npz \
    --rf-levels src/pycalima/data/external_data/pahchem/pah_uv_rf_levels.npz
```

## Post-processing pipeline (Stages 1–4)

Rather than using the coarse $\Delta E_{\rm sp} = 0.05\,\mathrm{eV}$ diagnostic output of
`oct-propagation_spectrum`, `diagnostics/pahchem/octopus/build_library.py` recomputes the
orientation-averaged dipole response directly from the three kicks' `td.general/multipoles`
files (`plot_progress.octopus_sigma`) onto the uniform grid $E_{\rm TD} = 0.02\text{–}150.0\,\mathrm{eV}$
($\Delta E_{\rm TD} = 0.02\,\mathrm{eV}$), and executes four conservative post-processing stages
per molecule and charge:

1. **Gaussian damping and positivity clipping:** The dipole autocorrelation is damped with
   a Gaussian time window $\exp(-\frac{1}{2} w_0^2 t^2)$ of base width
   $w_0 = 0.15\,\mathrm{eV}$ (matching pyrene warm-vapour linewidths while decaying by
   $e^{-4.5}$ at the cut $t = T_{\rm prop} = 20\,\hbar\,\mathrm{eV^{-1}}$). Remaining
   negative sinc ringing below $7.5\,\mathrm{eV}$ (at worst $\ge -10^{-3}\,\sigma_{\max}$)
   is clipped to zero so $\sigma(E_{\rm ph}) \ge 0$ everywhere for collisional oscillator
   strengths.
2. **Conservative energy-diffusion widening:** Above the valence region, finite-box
   continuum discretisation introduces artificial ripples. Rather than convolving with a
   variable-width kernel (whose asymmetric drift $w_{\rm G} w_{\rm G}' \sigma$ shifts
   continuum strength downward below $13.6\,\mathrm{eV}$), `build_library.py:widen`
   integrates the flux-conservative diffusion equation ({eq}`eq-oct-diffusion`) to
   pseudo-time $\tau = 1$ (400 implicit Euler steps):

   $$
   \frac{\partial \sigma}{\partial \tau} = \frac{\partial}{\partial E_{\rm ph}}\!\left[D(E_{\rm ph})\,\frac{\partial \sigma}{\partial E_{\rm ph}}\right], \qquad D(E_{\rm ph}) = \frac{w_{\rm G}(E_{\rm ph})^2 - w_0^2}{2},
   $$ (eq-oct-diffusion)

   where the target Gaussian width $w_{\rm G}(E_{\rm ph})$ rises from $w_0 = 0.15\,\mathrm{eV}$
   at $7.5\,\mathrm{eV}$ to $0.8\,\mathrm{eV}$ at $14\text{–}30\,\mathrm{eV}$, and from
   $0.8\,\mathrm{eV}$ to $4.0\,\mathrm{eV}$ over $30\text{–}40\,\mathrm{eV}$ (zero-flux
   boundary conditions preserve $\int \sigma\,dE_{\rm ph}$ identically).
3. **Oscillator-strength-conserving neutral band shift:** For neutrals ($Z = 0$) only,
   bands below $6\,\mathrm{eV}$ are transported upward by $\Delta E_0 = +0.4\,\mathrm{eV}$
   with a smooth $\cos^2$ taper fading to zero by $10\,\mathrm{eV}$
   (`build_library.py:shift_bands`):

   $$
   E_{\rm ph}' = E_{\rm ph} + \Delta E_0\,\eta_{\rm sh}(E_{\rm ph}), \qquad \eta_{\rm sh}(E_{\rm ph}) = \cos^2\!\left[\frac{\pi}{2}\,\mathrm{clip}\!\left(\frac{E_{\rm ph} - 6}{4}, 0, 1\right)\right], \qquad \sigma'(E_{\rm ph}') = \frac{\sigma(E_{\rm ph})}{dE_{\rm ph}' / dE_{\rm ph}},
   $$ (eq-oct-shift)

   conserving total oscillator strength identically across the transition in {eq}`eq-oct-shift`
   (`sigma_cm2_tdlda` retains the unshifted spectra with $\Delta E_0 = 0$). (At the grid start,
   `np.interp` in `shift_bands` omits `left=0.0`, leaving nodes below $0.4\,\mathrm{eV}$
   unzeroed while leaving the shipped $\ge 0.5\,\mathrm{eV}$ population tables unaffected.)
4. **Atomic valence handover and measured C 1s K-edge:** Over $E_{\rm ph} \in [E_{\rm J,0},
   E_{\rm J,1}] = [80, 130]\,\mathrm{eV}$, TD-LDA hands smoothly over to the summed
   {cite:t}`oct-Verner1996` atomic valence cross section $\sigma_{\rm at,val}$ (C $2s, 2p$
   plus H $1s$). Both TD-LDA ($\times 0.84\text{–}0.92$ of the atomic sum) and dipole $(e,e)$
   benzene measurements ($\times 0.78\text{–}0.79$, flat to $200\,\mathrm{eV}$) sit below
   the unscaled atomic sum by an energy-independent factor; CALIMA normalises the atomic
   valence tail continuously onto TD-LDA via
   $k_{\rm val} = \int_{80}^{130} \sigma'\,dE_{\rm ph} / \int_{80}^{130} \sigma_{\rm at,val}\,dE_{\rm ph} \approx 0.884\text{–}0.891$,
   and adds the gas-phase pyrene C $1s$ ISEELS curve of {cite:t}`oct-Gordon2003`
   ($284\text{–}296\,\mathrm{eV}$, capturing the $1s \to \pi^*$ resonances), tapered to
   atomic Verner C $1s$ by $E_{\rm K,end} = 310\,\mathrm{eV}$ (`build_library.py:build`):

   $$
   \sigma_{\rm final}(E_{\rm ph}) = \chi_{\rm J}(E_{\rm ph})\,\sigma'(E_{\rm ph}) + \left[1 - \chi_{\rm J}(E_{\rm ph})\right]\left[k_{\rm val}\,\sigma_{\rm at,val}(E_{\rm ph}) + \sigma_{1s}(E_{\rm ph})\right],
   $$ (eq-oct-join)

   where $\chi_{\rm J}(E_{\rm ph}) = \cos^2\!\left[\frac{\pi}{2}\,\mathrm{clip}\!\left(\frac{E_{\rm ph}-80}{50}, 0, 1\right)\right]$
   (since $\chi_{\rm J} = 0$ above $130\,\mathrm{eV}$ and $\sigma_{1s} = 0$ below $\sim 284\,\mathrm{eV}$,
   the $(1-\chi_{\rm J})\sigma_{1s}$ factor in {eq}`eq-oct-join` equals $\sigma_{1s}$ everywhere).

## Comparison with published PAH cross-section models

{numref}`fig-oct-vs-models` and {numref}`tbl-oct-comparison` compare CALIMA's assembled
Octopus library against the classical analytical Drude+continuum model of
{cite:t}`oct-LiDraine2001` / {cite:t}`oct-DraineLi2007`, the `AmesPAHdbPythonSuite`
hybrid prescription ({cite:t}`oct-DraineLi2007` + {cite:t}`oct-Mattioda2005a`), the
mean spectrum of {cite:t}`oct-Malloci2007` (`sigma_malloci_average`), and the
compact-PAH Octopus bump study of {cite:t}`oct-Lin2023`, {cite:t}`oct-Lin2025`.

:::{figure} ../../_static/pah_photophysics/02-fields-absorption/octopus_vs_models.png
:name: fig-oct-vs-models
:width: 100%
:alt: Four-panel log-log comparison of per-carbon PAH absorption cross sections from 0.5 to 30 eV for C24 and C54 neutrals and cations across Octopus, Li and Draine, AmesPAHdb, and Malloci averages.

Per-carbon absorption cross section $\sigma / N_{\rm C}$ from $0.5$ to $30\,\mathrm{eV}$
for $\mathrm{C_{24}}$ (left) and $\mathrm{C_{54}}$ (right) neutrals (top) and cations
(bottom). Curves show CALIMA default (`octopus_library`, solid blue), compact subset
(`octopus_library_compact`, dashed green), unshifted TD-LDA (dotted light blue),
{cite:t}`oct-LiDraine2001` / {cite:t}`oct-DraineLi2007` (solid orange),
`sigma_amespahdb` on its unscaled per-carbon suite convention (pink dot-dashed), and the
$5\text{–}30\,\mathrm{eV}$ average of {cite:t}`oct-Malloci2007` (grey). Vertical dashed
lines mark $5\,\mathrm{eV}$ and $13.6\,\mathrm{eV}$.
:::

:::{table} Quantitative differences between CALIMA's Octopus library (`octopus_library`) and published PAH cross-section models.
:name: tbl-oct-comparison

| Property / Metric | Octopus default | {cite:t}`oct-Malloci2007` | {cite:t}`oct-LiDraine2001` / {cite:t}`oct-DraineLi2007` | `AmesPAHdb` ({cite:t}`oct-Mattioda2005a`) | {cite:t}`oct-Lin2023`, {cite:t}`oct-Lin2025` |
|---|---|---|---|---|---|
| Band positions ($Z=0$, $<6\,\mathrm{eV}$) | $+0.4\,\mathrm{eV}$ calibration (mean $-0.03$, RMS $0.18\,\mathrm{eV}$) | Raw TD-LDA ($-0.43\,\mathrm{eV}$ mean bias) | Fitted astronomical UIB peaks | DL07 UV Drude + cutoff by $N_{\rm C}$ | Raw $0.30\,\text{Å}$ Octopus (Gaussian/Lorentzian fit; $+0.3\,\mathrm{eV}$ in 2023, unshifted in 2025) |
| Integrated UV $f$-sum vs. Octopus | $1.00\times$ | $0.87\text{–}0.90\times$ ($0\text{–}13.6\,\mathrm{eV}$ on compact anchors) | $1.08\text{–}1.24\times$ ($5\text{–}13.6\,\mathrm{eV}$, $\mathrm{C_{24}}\text{–}\mathrm{C_{54}}$) | Unscaled per-C suite convention; lacks steep $>17\,\mathrm{eV}$ drop | Comparable compact-PAH bump strength at $0.2\,\mathrm{eV}$ Lorentzian width |
| Mathis ISRF rate vs. Octopus | $1.00\times$ | $\sim 3\times$ higher $<5\,\mathrm{eV}$ rate ($60\text{–}300\times$ higher floor at $1\text{–}1.5\,\mathrm{eV}$) | $1.29\times$ ($\mathrm{C_{24}}^0$), $0.82\times$ ($\mathrm{C_{54}}^0$), $0.76\times$ ($\mathrm{C_{24}}^+$), $0.39\times$ ($\mathrm{C_{54}}^+$) | Anions & cations use same NIR formula; negative ($-2.3\times 10^{-24}$ to $-9.9\times 10^{-25}\,\mathrm{cm^2\,C^{-1}}$) at $0.645\,\mathrm{eV}$ | Compact PAHs only; non-compact isomers fail Drude bump fit |
| Charge coverage | $-1, 0, +1, +2$ computed per anchor; `INCONSISTENT` files absent | Missing `coronene-` (actually $\mathrm{C_{54}H_{18}^-}$) and corrupted `benzocoronene+` | Same `iPAH` table for all cations; `nPAH` used for anions in CALIMA's wrapper | Any $Z \ne 0$ takes the same ion NIR continuum | 30 compact PAHs at $Z \in \{-1, 0, +1\}$ (no $+2$) |

:::

## Validation

Every build of `pah_uv_library.npz` runs an automated verification suite
(`diagnostics/pahchem/octopus/build_library.py:checks`, archived in Topic 2 checks
`c02`–`c05`):

1. **Thomas–Reiche–Kuhn (TRK) sum rule:** Across all 92 individual states (`checks.csv`),
   the total integrated oscillator strength divided by the valence electron count
   $N_{\rm val} = 4 N_{\rm C} + N_{\rm H} - Z$ spans $0.840\text{–}0.858$ up to
   $54.4\,\mathrm{eV}$ and $0.978\text{–}0.980$ up to $130\,\mathrm{eV}$, while over
   $0\text{–}10\,\mathrm{keV}$ relative to $N_{\rm val} + 2 N_{\rm C}$ it lies at
   $0.990\text{–}0.991$. On the shipped per-carbon anchor table (`c03_fsum`), the
   $0\text{–}150\,\mathrm{eV}$ integral divided by $N_{\rm val}$ spans **$0.988\text{–}1.015$**
   ($0.988\text{–}0.990$ across all compact anchors).
2. **Grid, box, and propagation-time convergence:** On coronene, tightening spacing from
   $0.30\,\text{Å}$ to $0.25\,\text{Å}$ removes a $+10\%$ $f_{30}$ overestimate and $+0.2\,\mathrm{eV}$
   blue shift, whereas $0.25\,\text{Å}$ vs. $0.20\,\text{Å}$ agrees to $< 1\%$. Extending
   propagation time from $T_{\rm prop} = 20$ to $T_{\rm prop} = 40\,\hbar\,\mathrm{eV^{-1}}$
   changes CALIMA's photon rates on coronene by $\le 2.4\%$, and halving all post-processed
   grid steps shifts rates by $\le 5\times 10^{-4}$ across all field shapes.
3. **Continuity across energy joins:** Relative discontinuities across $5\,\mathrm{eV}$,
   $13.6\,\mathrm{eV}$, $30\,\mathrm{eV}$, and $80\text{–}130\,\mathrm{eV}$ are
   $< 10^{-6}$ (confirming zero jump, in contrast to `malloci_average`'s $+37\text{–}54\%$
   jump at $5\,\mathrm{eV}$ and $-31\%$ drop at $30\,\mathrm{eV}$). At $295.92\,\mathrm{eV}$
   where the pyrene K-edge blends smoothly toward Verner C $1s$, the mean over the top
   $0.3\,\mathrm{eV}$ leaves a benign $+2.2\%$ step (`K_BLEND_END_EV = 310 eV`).
4. **Ring clipping budget:** Zeroing negative time-window ringing below $7.5\,\mathrm{eV}$
   removes at most $< 0.1\%$ of $f_{<13.6}$ (`checks.csv`).

## References

:::{bibliography}
:filter: docname in docnames
:keyprefix: oct-
:labelprefix: oct-
:::
