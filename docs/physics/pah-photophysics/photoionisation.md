(pah-photophysics-photoionisation)=
# Photoionisation, photodetachment and photoelectrons

Charge-state ionisation-potential ladders, valence photoionisation yields, double
ionisation, anion photodetachment, inner-shell C $1s$ Auger cascades, and photoelectron
gas-heating partitions in CALIMA.

A PAH molecule absorbing a photon of energy $E_{\rm ph}$ above its ionisation threshold (or
electron affinity for an anion) either ejects an electron with probability
$Y_{\rm ion}(E_{\rm ph})$ or relaxes internally into heat ({eq}`eq-abs-heating` on
{doc}`absorption`). With photoabsorption cross section $\sigma(E_{\rm ph})$
({doc}`absorption`) and angle-integrated photon flux $F(E_{\rm ph})$ ({eq}`eq-abs-rate`),
the valence photoionisation (or detachment) rate out of charge $Z$ is

$$
k_{\rm ion}(Z) = \int \sigma(E_{\rm ph})\,Y_{\rm ion}(E_{\rm ph})\,F(E_{\rm ph})\,{\rm d}E_{\rm ph} \qquad [\mathrm{s^{-1}}],
$$ (eq-pi-rate)

where the outgoing electron carries kinetic energy $\langle E_{\rm pe} \rangle$ into gas
photoelectric heating and the product ion retains residual internal excitation
$E_{\rm int}$ to initiate its vibrational cascade ({eq}`eq-mc-master` on
{doc}`molecules-cascade`). Throughout this page, ionisation thresholds use 0-indexed
charge labels: $\mathrm{IP}_Z \equiv \mathrm{IP}(Z \to Z+1)$ [$\mathrm{eV}$] (with
$\mathrm{IP}_{-1} \equiv \mathrm{EA}$ for anion detachment, $\mathrm{IP}_0$ for neutral
$0 \to +1$, $\mathrm{IP}_{+1}$ for cation $+1 \to +2$, and $\mathrm{IP}_{+2}$ for
dication $+2 \to +3$).

## Ionisation thresholds and the charge ladder

CALIMA starts from the B3LYP/6-31G\* adiabatic thresholds in NASA Ames PAHdb v4.00
({cite:t}`pi-Ricca2025`) and applies a per-step empirical shift $\Delta_{\rm cal}(Z)$
calibrated against laboratory gas-phase measurements ({numref}`tbl-pi-shifts`,
`population.CALIBRATED_SHIFTS`).

:::{table} Empirical per-step threshold shifts applied to PAHdb v4.00 B3LYP/6-31G\* adiabatic thresholds (`Params.threshold_calibration = "measured"`). Residuals list Measured minus raw DFT and Measured minus calibrated CALIMA thresholds across matched molecular formulas. Unidentified $\mathrm{C_{24}H_{14}}$ and $\mathrm{C_{36}H_{18}}$ appearance energies enter the $+2 \to +3$ comparison across all library isomers of each formula (nine isomer comparisons for the four measured values).
:name: tbl-pi-shifts

| Step | Shift $\Delta_{\rm cal}$ ($\mathrm{eV}$) | Measured reference set | $n$ | Measured $-$ DFT, median (RMS) | Measured $-$ CALIMA, median (RMS) |
|---|---:|---|---:|---:|---:|
| $\mathrm{EA}$ ($-1 \to 0$) | $+0.37$ | NIST compiled electron affinities | 6 | $+0.39$ ($0.47$) | $+0.02$ ($0.47$) |
| $\mathrm{IP}_0$ ($0 \to +1$) | $+0.60$ | NIST compiled first IPs | 25 | $+0.59$ ($0.24$) | $-0.01$ ($0.24$) |
| $\mathrm{IP}_{+1}$ ($+1 \to +2$) | $+0.33$ | Cation $\to$ dication appearance energies ({cite:t}`pi-Zhen2016`, {cite:t}`pi-Wenzel2020`) | 9 | $+0.33$ ($0.16$) | $0.00$ ($0.16$) |
| $\mathrm{IP}_{+2}$ ($+2 \to +3$) and higher | $+0.64$ | Dication $\to$ trication appearance energies ({cite:t}`pi-Wenzel2020`, {cite:t}`pi-Zhen2016`) | 4 | $+0.99$ ($0.35$) | $+0.35$ ($0.35$) |

:::

Formula matching selects the isomer whose DFT $\mathrm{IP}_0$ lies closest to the
compiled adiabatic value.

:::{admonition} Choice: Direct cation appearance energies (+0.33 eV) vs. double-ionisation onsets (+0.64 eV) for IP₊₁, and ovalene anchoring for IP₊₂
:class: calima-choice

Unlike earlier compilations that inferred $\mathrm{IP}_{+1}$ by subtracting
$\mathrm{IP}_0$ from neutral $\to$ dication double-ionisation onsets ({cite:t}`pi-Tobita1994`),
CALIMA calibrates the $+1 \to +2$ step directly against trapped-cation appearance energies
$\mathrm{AE}^{2+}$ from {cite:t}`pi-Zhen2016` and {cite:t}`pi-Wenzel2020` ($+0.33\,\mathrm{eV}$
shift vs. $+0.64\,\mathrm{eV}$ in the legacy `"measured_v1"` option). Neutral-onset values
overestimate adiabatic $\mathrm{IP}_{+1}$ because of Franck–Condon barriers and slow Wannier
threshold rises (e.g., $11.5\,\mathrm{eV}$ vs. $\mathrm{AE}^{2+} = 10.95\,\mathrm{eV}$ on
coronene; {cite:t}`pi-Malloci2007` vertical$-$adiabatic median $0.17\,\mathrm{eV}$ bounds the
adiabatic shift to $+0.16\text{ to }+0.33\,\mathrm{eV}$).

For the $+2 \to +3$ step ($\mathrm{IP}_{+2}$), CALIMA adopts $+0.64\,\mathrm{eV}$ anchored
to ovalene's unambiguous $\mathrm{AE}^{3+} = 13.9\,\mathrm{eV}$ ({cite:t}`pi-Wenzel2020`,
where raw DFT sits $+0.70\,\mathrm{eV}$ low) rather than raising the global shift to the
nine-isomer median of $+0.99\,\mathrm{eV}$ (which is skewed by unidentified isomers scattering
by $\pm 0.5\,\mathrm{eV}$ and leaves a $+0.35\,\mathrm{eV}$ median residual in
{numref}`tbl-pi-shifts`). Notably, the measured third step $\mathrm{IP}_{+2} - \mathrm{IP}_{+1}$
exceeds $\mathrm{IP}_{+1} - \mathrm{IP}_0$ by $0.2\text{–}0.6\,\mathrm{eV}$, whereas DFT
ladders predict nearly constant steps ({numref}`fig-pi-thresholds`, {doc}`open-questions`).
:::

**Extending ladders above computed PAHdb states.** PAHdb v4.00 tabulates charge states up to
$Z = +1\text{ to }+3$ depending on the molecule. Above the highest computed charge
$Z_{\rm lib}$, CALIMA continues the *uncalibrated* DFT ladder with constant Coulomb step
$\Delta_{\rm DFT}(Z) = \mathrm{IP}_{{\rm DFT},Z} - \mathrm{IP}_{{\rm DFT},Z-1}$—like a
conducting disk adding identical $e^2/C_{\rm cap}$ increments per charge (here $C_{\rm cap}$
is the molecular capacitance)—using a fit across 683 post-QC even-$N_{\rm H,0}$ PAHdb v4.00
dications (`population.LADDER_STEP_FIT`, RMS $0.16\,\mathrm{eV}$):

$$
\Delta_{\rm fit}(N_{\rm C}) = a_{\rm L} + \frac{b_{\rm L}}{\sqrt{N_{\rm C}}}, \qquad (a_{\rm L}, b_{\rm L}) = (0.5785,\ 16.0541)\,\mathrm{eV},
$$ (eq-pi-step)

evaluating to $3.86$, $2.76$, and $2.22\,\mathrm{eV}$ at $N_{\rm C} = 24$, $54$, and $96$.
A molecule adopts its own computed $\Delta_{\rm DFT}(Z_{\rm lib}-1)$ whenever it lies
within $25\%$ of {eq}`eq-pi-step`, and falls back to $\Delta_{\rm fit}$ otherwise (covering
molecules without a computed dication and $38\%$ [$21/55$] of post-QC odd-hydrogen
radicals where PAHdb mixes RB3LYP and UB3LYP charge solutions). Each extended threshold
above $Z_{\rm lib}$ then receives $\Delta_{\rm cal}(\min(Z, 2))$ ($+0.64\,\mathrm{eV}$ for
all $Z \ge +2$), yielding $\mathrm{IP}_{+2} = 13.84\,\mathrm{eV}$ for ovalene against the
measured $13.9\,\mathrm{eV}$. Higher charge states above $Z_{\rm lib}$ inherit the
vibrational modes of $Z_{\rm lib}$ (a choice motivated by cation-like mid-IR band
similarity in {cite:t}`pi-Bakes2001` and {cite:t}`pi-Malloci2007`, since no prescription for
$Z \ge +3$ mode evolution is published) and the $Z=+2$ UV cross section up to the
cold-molecule Coulomb disruption limit (`impact.coulomb_limit`; {doc}`destruction`).

:::{figure} ../../_static/pah_photophysics/03-photoionisation/thresholds.png
:name: fig-pi-thresholds
:width: 82%
:alt: Ionisation thresholds of the first three steps against carbon count for DFT, calibrated model, and laboratory points.

Median DFT (dashed) and empirically calibrated CALIMA (solid) ionisation thresholds for
the first three charge steps across $24 \le N_{\rm C} \le 216$, compared with NIST
first IPs and trapped-cation appearance energies (open circles; {cite:t}`pi-Zhen2016`,
{cite:t}`pi-Wenzel2020`).
:::

## Ionisation yields

Each charge state begins ionising at its threshold $\mathrm{IP}_Z$ from {numref}`tbl-pi-shifts`
and {eq}`eq-pi-step`.

**Neutrals and uncoupled valence ramps (`Jochims1996`).** By default, neutrals ($Z = 0$) and
all states not governed by dedicated anion/cation prescriptions follow the linear ramp of
{cite:t}`pi-Jochims1996` (eqs. 4–5), reaching unity $9.2\,\mathrm{eV}$ above threshold:

$$
Y_{\rm Jochims}(E_{\rm ph}; \mathrm{IP}_Z) = \mathrm{clip}\!\left(\frac{E_{\rm ph} - \mathrm{IP}_Z}{9.2\,\mathrm{eV}},\ 0,\ 1\right).
$$ (eq-pi-jochims)

This relation rests on synchrotron measurements of six small neutrals ($\mathrm{C_6}$ to
$\mathrm{C_{18}}$, $5\text{–}25\,\mathrm{eV}$); extrapolating it to $N_{\rm C} \ge 50$ was
noted by its authors as a conjecture and lies below {cite:t}`pi-Verstraete1990`'s coronene
measurement ($0.40$ vs. $0.625$ at $11\,\mathrm{eV}$; {numref}`fig-pi-yield-models`).

**Singly charged cations ($Z = +1$, `Wenzel2020`).** Where laboratory trapped-ion data apply
($N_{\rm C} \ge 32$ and calibrated $\mathrm{IP}_{+1} < 11.3\,\mathrm{eV}$; otherwise falling
back to {eq}`eq-pi-jochims`), cations follow {cite:t}`pi-Wenzel2020` (eqs. 4–5;
{numref}`tbl-pi-wenzel`), calibrated on $\mathrm{C_{30}H_{14}^+}\text{–}\mathrm{C_{48}H_{20}^+}$
up to $20\,\mathrm{eV}$:

$$
Y_{\rm Wenzel}(E_{\rm ph}) = \begin{cases}
0, & E_{\rm ph} < \mathrm{IP}_{+1}, \\
\alpha_{\rm W}\,\dfrac{E_{\rm ph} - \mathrm{IP}_{+1}}{11.3\,\mathrm{eV} - \mathrm{IP}_{+1}}, & \mathrm{IP}_{+1} \le E_{\rm ph} < 11.3\,\mathrm{eV}, \\
\alpha_{\rm W}, & 11.3 \le E_{\rm ph} < 12.9\,\mathrm{eV}, \\
\alpha_{\rm W} + (\beta_{\rm W} - \alpha_{\rm W})\,\dfrac{E_{\rm ph} - 12.9\,\mathrm{eV}}{2.1\,\mathrm{eV}}, & 12.9 \le E_{\rm ph} < 15.0\,\mathrm{eV}, \\
\beta_{\rm W}(N_{\rm C}), & E_{\rm ph} \ge 15.0\,\mathrm{eV},
\end{cases}
$$ (eq-pi-wenzel)

where $\alpha_{\rm W} = 0.3$ is the intermediate superexcited-state plateau and
$\beta_{\rm W}(N_{\rm C}) = 0.59 + 8.1\times 10^{-3}\,N_{\rm C}$ for $32 \le N_{\rm C} < 50$
($1.0$ for $N_{\rm C} \ge 50$) is the measured $20\,\mathrm{eV}$ branching limit. In those
trapped-ion experiments, $\beta_{\rm W}$ measures the ionisation *branching ratio* relative to
total fragmenting channels—excluding any undetected non-dissociative radiative relaxation—so
it represents an upper bound on the absolute ionisation yield ($0.87\text{–}0.98$ at
$20\,\mathrm{eV}$ in {cite:t}`pi-Wenzel2020`; $0.8\text{–}0.9$ at $18\,\mathrm{eV}$ in
{cite:t}`pi-Zhen2016`), applied here at CALIMA's calibrated $\mathrm{IP}_{+1}$ rather than
raw $\mathrm{AE}^{2+}$.

:::{table} Piecewise definition of the {cite:t}`pi-Wenzel2020` cation-to-dication yield ({eq}`eq-pi-wenzel`), applied when $N_{\rm C} \ge 32$ and $\mathrm{IP}_{+1} < 11.3\,\mathrm{eV}$ up to $20\,\mathrm{eV}$.
:name: tbl-pi-wenzel

| Photon energy interval | Value / Slope | Physical origin |
|---|---|---|
| $E_{\rm ph} < \mathrm{IP}_{+1}$ | $0$ | Below calibrated second ionisation threshold |
| $\mathrm{IP}_{+1} \le E_{\rm ph} < 11.3\,\mathrm{eV}$ | Linear rise to $\alpha_{\rm W} = 0.3$ | Direct threshold onset across electronic states |
| $11.3 \le E_{\rm ph} < 12.9\,\mathrm{eV}$ | Plateau $\alpha_{\rm W} = 0.3$ | Neutral-core $\pi\text{–}\sigma$ autoionisation competition |
| $12.9 \le E_{\rm ph} < 15.0\,\mathrm{eV}$ | Linear rise to $\beta_{\rm W}(N_{\rm C})$ | High-lying skeletal autoionisation activation |
| $15.0 \le E_{\rm ph} < 20.0\,\mathrm{eV}$ | $0.59 + 8.1\times 10^{-3}\,N_{\rm C}$ ($32\le N_{\rm C}<50$); $1$ ($N_{\rm C}\ge 50$) | Measured $20\,\mathrm{eV}$ ionisation branching limit |

:::

**Unit EUV/X-ray floor above $20\,\mathrm{eV}$ (`yield_euv = "unity20"`).** Above
$E_{\rm ph} = \max(20\,\mathrm{eV}, \mathrm{IP}_Z)$, CALIMA's default sets
$Y_{\rm ion} = 1$ for every charge state (including the top state of the ladder, whose
ionisations remove molecules via chain overflow; {doc}`charge-balance`).

:::{admonition} Choice: Adopting `yield_euv="unity20"` instead of continuing Wenzel β and Jochims ramps into X-rays
:class: calima-choice

Continuing {cite:t}`pi-Wenzel2020`'s $20\,\mathrm{eV}$ branching ratio $\beta_{\rm W} < 1$
and low-$N_{\rm C}$ {cite:t}`pi-Jochims1996` ramps unchanged into EUV and X-ray regimes
(`yield_euv="continued"`) creates two artefacts ({numref}`fig-pi-yields`):
1. For intermediate cations ($32 \le N_{\rm C} \le 49$, $\beta_{\rm W} = 0.85\text{–}0.99$),
   a flat $\beta_{\rm W}$ forces $1\text{–}15\%$ of soft X-ray valence absorptions to deposit
   $300\text{–}500\,\mathrm{eV}$ directly as vibrational heat without ionising—nearly
   guaranteed instantaneous fragmentation with no experimental support above $20\,\mathrm{eV}$.
2. Because the top state's extrapolated threshold lies below $13.6\,\mathrm{eV}$ for
   1,382 of the 1,417 molecules in library mode (`charge_ladder="library"`), running
   {eq}`eq-pi-jochims` from the top threshold allows far-UV fields to push molecules
   artificially off the top of the charge ladder.

Switching to `"continued"` lowers extreme-EUV ionisation rates of highly charged ions to
$0.2\text{–}0.4\times$ ($40{,}000\,\mathrm{K}$ star cut at $100\,\mathrm{eV}$) and
$0.6\text{–}0.75\times$ ($\alpha_{\rm PL}=1.2$ power law), dropping mean charge by $1\text{–}2$
units ($\mathrm{C_{54}}$ from $+6.9$ to $+5.7$; $\mathrm{C_{216}}$ from $+12.7$ to $+10.9$).
:::

:::{admonition} Open question: Unmeasured EUV/X-ray yields and multiply charged ions ($Z \ge +2$)
:class: calima-open

No laboratory photoionisation yield has been measured for any PAH dication or higher charge
state ($Z \ge +2$) at any photon energy, nor for any cation above $20\,\mathrm{eV}$. Adopting
{eq}`eq-pi-jochims` below $20\,\mathrm{eV}$ and $Y_{\rm ion} = 1$ above $\max(20\,\mathrm{eV},
\mathrm{IP}_Z)$ is therefore an explicit uncalibrated ansatz (the hard $20\,\mathrm{eV}$ step
also produces a discontinuity on high-IP states where {eq}`eq-pi-jochims` has reached only
$\sim 0.65$). Synchrotron action/yield measurements for $\mathrm{PAH}^{2+}$ and $>20\,\mathrm{eV}$
cations remain needed ({doc}`open-questions`).
:::

:::{figure} ../../_static/pah_photophysics/03-photoionisation/yields.png
:name: fig-pi-yields
:width: 100%
:alt: Ionisation yield against photon energy for C54H18 charges 0 to +10 under unity20 and continued options.

Valence photoionisation yield $Y_{\rm ion}(E_{\rm ph})$ of $\mathrm{C_{54}H_{18}}$ across
six charge states from neutral ($Z = 0$) to top-of-chain ($Z = +10$). Left: default
`yield_euv="unity20"` forcing unity above $\max(20\,\mathrm{eV}, \mathrm{IP}_Z)$. Right:
opt-in `yield_euv="continued"`. Dotted line marks $13.6\,\mathrm{eV}$.
:::

**Alternative yield prescriptions and Coulomb-escape bounds.** All selectable `Params`
yield options are compared in {numref}`fig-pi-yield-models` and summarised in
{numref}`tbl-pi-yield-opts`. In particular:

1. **Quartic exponential alternative (`yield_model = "lepage"`):** Adopts
   {cite:t}`pi-LePage2001` (eq. 14) in the $\mathrm{eV}$-unit transcription of
   {cite:t}`pi-Montillaud2013` (eq. 1), joined above $13.6\,\mathrm{eV}$ by a linear ramp to
   unity at $20\,\mathrm{eV}$ (states with $\mathrm{IP}_Z \ge 13.6\,\mathrm{eV}$ under
   `"continued"` use {eq}`eq-pi-jochims`):

   $$
   Y_{\rm LP}(E_{\rm ph}) = 0.8\,\exp\!\left\{-b_{\rm LP}\left[c_{\rm LP}\left(E_{\rm ph} - E_{\rm LP}\right)\right]^4\right\}, \qquad c_{\rm LP} = \frac{E_{\rm LP} - \mathrm{IP}_{\rm cor}}{E_{\rm LP} - \mathrm{IP}_Z},
   $$ (eq-pi-lepage)

   with $b_{\rm LP} = 0.00128\,\mathrm{eV^{-4}}$, $E_{\rm LP} = 14.89\,\mathrm{eV}$, and
   $\mathrm{IP}_{\rm cor} = 7.02\,\mathrm{eV}$. Because {cite:t}`pi-LePage2001` originally
   defined $b_{\rm LP} = 0.00128\,\mu\mathrm{m^4}$ in wavenumber units ($12\,\mu\mathrm{m^{-1}}
   \approx 14.88\,\mathrm{eV}$), keeping $b_{\rm LP}$ while converting $E_{\rm ph}$ to
   $\mathrm{eV}$ makes Montillaud's transcription fit {cite:t}`pi-Verstraete1990`'s coronene
   data closely ($0.12, 0.57, 0.80$ vs. $0.10, 0.625, 0.78$ at $8.9, 11.0, 13.6\,\mathrm{eV}$),
   whereas the literal $\mu\mathrm{m^{-1}}$ formula (`photo.yield_lepage2001(..., form="lepage01")`)
   runs up to $9.1\times$ higher at $7.5\,\mathrm{eV}$ ({numref}`fig-pi-yield-models`a).

2. **Coulomb-field escape bounds (`coulomb_escape = "window"` / `"y2"`):** For $Z \ge +2$,
   {cite:t}`pi-WeingartnerDraine2001` (eqs. 10–11; retained for grain radius
   $a \le 6\,\text{Å}$ in {cite:t}`pi-WeingartnerDraine2006` eq. 15) assume a parabolic
   distribution of final electron energies on $[-\Delta_{\rm C}, E_{\rm ex}]$ above
   $E_{\rm ex} = E_{\rm ph} - \mathrm{IP}_Z$. In CALIMA's valence implementation
   (`population._coulomb_escape`), the Coulomb well depth uses the step *below* $Z$,
   $\Delta_{\rm C}(Z) = (Z+1)\,[\mathrm{IP}_Z - \mathrm{IP}_{Z-1}]$. Electrons with $E' > 0$
   escape immediately (fraction $y_2$, option `"y2"`), while bound superexcited states at
   fractional depth $u = -E' / \Delta_{\rm C} \in (0, 1]$ autoionise with probability
   $p_{\rm auto}(u) = [1 + (u_c/u)^{1.5}]^{-1}$ against vibrational relaxation before escaping
   (`"window"`):

   $$
   Y_{\rm C}(E_{\rm ex}; \Delta_{\rm C}, u_c) = \frac{E_{\rm ex}^2(E_{\rm ex} + 3\Delta_{\rm C}) + 6\Delta_{\rm C}^2\left(E_{\rm ex} I_1 + \Delta_{\rm C} I_2\right)}{(E_{\rm ex} + \Delta_{\rm C})^3}, \qquad I_k(u_c) = \int_0^1 u^{k-1}(1-u)\,p_{\rm auto}(u)\,{\rm d}u,
   $$ (eq-pi-window)

   where $u_c = 0.357$ is calibrated to match the lowest measured cation yield
   ({cite:t}`pi-Wenzel2020`: $0.83$ at $15\,\mathrm{eV}$ for $\mathrm{C_{30}H_{14}^+}$, allowing
   $21\%$ error down to $0.66$). Both options remain strictly opt-in lower bounds.

3. **Knock-out double photoionisation (`double_ionisation = "knockout"`):** Above
   $\mathrm{IP}_Z + \mathrm{IP}_{Z+1}$ ($Z \ge 0$), an opt-in saturating curve removes two
   electrons simultaneously in a fraction $P_2(\Delta E_{\rm dbl})$ of ionisations:

   $$
   P_2(\Delta E_{\rm dbl}) = 0.25\,\frac{\Delta E_{\rm dbl}^2}{\Delta E_{\rm dbl}^2 + (22\,\mathrm{eV})^2}, \qquad \Delta E_{\rm dbl} = E_{\rm ph} - \mathrm{IP}_Z - \mathrm{IP}_{Z+1}.
   $$ (eq-pi-double)

   The two outgoing electrons share total kinetic energy given by {eq}`eq-pi-ek` evaluated
   over the double-ionisation excess $\Delta E_{\rm dbl}$, leaving the doubly charged product
   with the remaining internal energy. As shown in {numref}`fig-pi-double`, {eq}`eq-pi-double`
   matches {cite:t}`pi-Hartman2013`'s coronene parent lower limits to $\pm 0.008$
   ($0.95\text{–}1.05\times$) over $\Delta E_{\rm dbl} = 5\text{–}30\,\mathrm{eV}$, sits
   $1.31\times$ above {cite:t}`pi-Baral2016`'s $\mathrm{C_{60}^+}$ data at $4.8\,\mathrm{eV}$
   ($1.04\text{–}1.59\times$ across $35\text{–}110\,\mathrm{eV}$), and sits $0.48\text{–}0.58\times$
   below {cite:t}`pi-Kafle2008`'s $\mathrm{C_{60}}$ yields ($41\text{–}101\,\mathrm{eV}$) and
   $0.43\times$ below pentacene limits at $10\,\mathrm{eV}$ ($0.88\text{–}1.00\times$ at
   $50\text{–}200\,\mathrm{eV}$); real PAHs also show isolated two-electron $\pi$-pair resonances
   near $\Delta E_{\rm dbl} \approx 10\,\mathrm{eV}$ ({cite:t}`pi-HuberWehlitz2019`).

:::{figure} ../../_static/pah_photophysics/03-photoionisation/yield_models_comparison.png
:name: fig-pi-yield-models
:width: 100%
:alt: Side-by-side comparison of CALIMA photoionisation yield prescriptions across neutral, cation, and dication states.

Comparison of ionisation yield prescriptions across charge states: (a) neutral
$\mathrm{C_{24}H_{12}}$ comparing default {cite:t}`pi-Jochims1996` against
{cite:t}`pi-Montillaud2013`'s $\mathrm{eV}$ form (`yield_model="lepage"`), the literal
$\mu\mathrm{m^{-1}}$ form of {cite:t}`pi-LePage2001`, and {cite:t}`pi-Verstraete1990`'s
coronene data; (b) cation $\mathrm{C_{32}H_{14}^+}$ contrasting {cite:t}`pi-Wenzel2020`
under `unity20` vs. `continued` ($\beta_{\rm W}=0.849$), {cite:t}`pi-Jochims1996`, and
{cite:t}`pi-Montillaud2013`; (c) dication $\mathrm{C_{54}H_{18}^{2+}}$ comparing
`unity20` vs. `continued` and the Coulomb-escape bounds `window` ($u_c=0.357$) and `y2`
({eq}`eq-pi-window`). Vertical lines mark $13.6$ and $20\,\mathrm{eV}$.
:::

:::{table} Summary of selectable photoionisation yield options in `Params`.
:name: tbl-pi-yield-opts

| Parameter / value | Behaviour | Empirical basis & limitations |
|---|---|---|
| `yield_model="jochims"` (**default**) | {eq}`eq-pi-jochims` up to $20\,\mathrm{eV}$ | 6 small neutrals ($\mathrm{C_6}\text{–}\mathrm{C_{18}}$); conjecture for $N_{\rm C} \ge 50$ |
| `yield_model="lepage"` | {eq}`eq-pi-lepage` ($<13.6\,\mathrm{eV}$) + ramp to 1 at $20\,\mathrm{eV}$ | Matches coronene ({cite:t}`pi-Verstraete1990`) via {cite:t}`pi-Montillaud2013` $\mathrm{eV}$ transcription |
| `yield_cation="wenzel"` (**default**) | {eq}`eq-pi-wenzel` for $N_{\rm C}\ge 32$, $\mathrm{IP}_{+1}<11.3\,\mathrm{eV}$ | Fitted to $\mathrm{C_{30}H_{14}^+}\text{–}\mathrm{C_{48}H_{20}^+}$ up to $20\,\mathrm{eV}$ |
| `yield_euv="unity20"` (**default**) | $Y_{\rm ion} = 1$ above $\max(20\,\mathrm{eV}, \mathrm{IP}_Z)$ | Unmeasured above $20\,\mathrm{eV}$ & for $Z\ge +2$; avoids unphysical X-ray heat |
| `coulomb_escape="window"` | {eq}`eq-pi-window` ($u_c=0.357$) capping $Z\ge +2$ & C $1s$ | Single calibration point ($\mathrm{C_{30}H_{14}^+}$); unvalidated bound |
| `coulomb_escape="y2"` | {eq}`eq-pi-window` with $I_1=I_2=0$ ($y_2$) | Strict lower bound (ruled out at $Z=+1$ by lab data) |
| `double_ionisation="knockout"` | {eq}`eq-pi-double` removing $2e^-$ above $\mathrm{IP}_Z+\mathrm{IP}_{Z+1}$ | Smooth fit averaging disagreeing $\mathrm{C_{60}}$ / PAH data (lab data only for $Z\le +1$; applied to all $Z\ge 0$) |

:::

:::{figure} ../../_static/pah_photophysics/03-photoionisation/double_ionisation.png
:name: fig-pi-double
:width: 72%
:alt: Measured double-to-total ionisation shares of coronene, pentacene, C60 and C60+ against excess energy with opt-in curve.

Opt-in double-photoionisation branching curve {eq}`eq-pi-double` compared with measured
$\sigma^{2+}/(\sigma^{+} + \sigma^{2+})$ ratios for coronene and pentacene parent lower
limits ({cite:t}`pi-Hartman2013`), $\mathrm{C_{60}}$ ({cite:t}`pi-Kafle2008`), and
$\mathrm{C_{60}^+}$ ({cite:t}`pi-Baral2016`).
:::

## Photoelectron energy partition

When an ionisation out of threshold $\mathrm{IP}_Z$ absorbs $E_{\rm ph}$, the outgoing
photoelectron carries mean kinetic energy $\langle E_{\rm pe} \rangle$ into gas heating and
leaves $E_{\rm int} = E_{\rm ph} - \mathrm{IP}_Z - \langle E_{\rm pe} \rangle$ as vibrational
and electronic excitation in the product ion (followed down its cascade when
`Params.ionisation_heating = True`, or kept on the parent with legacy option
`ionising_photons_heat = True`; both modes close absorbed power identically).

Because laboratory PAH photoelectron spectra are measured almost exclusively on **neutrals**
at photon energy $E_{\rm ph}$—and TD-LDA eigenvalues of $\mathrm{C_{24}}\text{–}\mathrm{C_{216}}$
show all occupied valence levels shifting rigidly with charge to within $\pm 0.05\,\mathrm{eV}$—CALIMA
by default (`Params.photoelectron_reference = "neutral"`) evaluates neutral partition shares
at the shifted photon energy $E_{\rm ref} = E_{\rm ph} - (\mathrm{IP}_Z - \mathrm{IP}_0)$
using reference threshold $\mathrm{IP}_{\rm ref} = \mathrm{IP}_0$, where the neutral
experiences the same excess energy $E_{\rm ph} - \mathrm{IP}_Z$ (option `"photon"` sets
$E_{\rm ref} = E_{\rm ph}$ and $\mathrm{IP}_{\rm ref} = \mathrm{IP}_Z$). Across
photon-energy regimes, the default partition (`Params.photoelectron_partition = 0.46`,
written $\gamma_{\rm pe,0}$ for any scalar float choice below $13.6\,\mathrm{eV}$) obeys:

$$
\langle E_{\rm pe} \rangle(E_{\rm ph}; Z) = \begin{cases}
\gamma_{\rm pe,0}\,(E_{\rm ph} - \mathrm{IP}_Z), & E_{\rm ref} \le 13.6\,\mathrm{eV}, \\
\min\!\left[\gamma_{\rm pe}(E_{\rm ref})\,(\gamma_{\rm pe,0}/0.46),\ 1\right]\,(E_{\rm ph} - \mathrm{IP}_Z), & 13.6 < E_{\rm ref} \le 21.9\,\mathrm{eV}, \\
\max\!\left[0,\ E_{\rm ph} - \mathrm{IP}_Z - E_{\rm hole}\right], & E_{\rm ref} > 21.9\,\mathrm{eV},
\end{cases}
$$ (eq-pi-ek)

where $\gamma_{\rm pe}(E_{\rm ref})$ interpolates linearly across the five SOLEIL PEPICO
mean nodes from {cite:t}`pi-Hrodmarsson2025` ({numref}`tbl-pi-partition-nodes`; the
$13.6\,\mathrm{eV}$ anchor is set to $0.46$ vs. the nine-molecule raw mean $0.473$ for
continuity). Above $21.9\,\mathrm{eV}$, CALIMA holds the ion's residual hole excitation
constant at its $21.9\,\mathrm{eV}$ value,
$E_{\rm hole} = \left\{1 - \min\!\left[\gamma_{\rm pe}(21.9)\,(\gamma_{\rm pe,0}/0.46),\ 1\right]\right\}\max(21.9\,\mathrm{eV} - \mathrm{IP}_{\rm ref},\ 0) \approx 6\,\mathrm{eV}$
(for $\mathrm{IP}_{\rm ref} \approx 7.3\,\mathrm{eV}$), so higher photons approach the
molecular orbital binding limit ($\langle E_{\rm pe}\rangle = E_{\rm ph} - \mathrm{IP}_Z - E_{\rm hole}$).

`Params.photoelectron_partition` propagates consistently across **every** collision module
in CALIMA—including C $1s$ outgoing-electron escape (`escape_table`), cosmic-ray passages
(`cr_passages`), and hot-gas electron/ion impacts (`hot_passages`,
{doc}`energetic-particles`)—under the same `photoelectron_reference`. Quantitatively,
switching from $0.46$ to `"hrodmarsson25"` changes $\mathrm{C_{54}H_{18}}$ C $1s$
outgoing-electron kinetic power by $+0.05\%$ and product internal heating by $-0.57\%$ in the
$\alpha_{\rm PL}=1.2$ power law, because hard-collision kinematics are dominated by energy
transfers above $13.6\,\mathrm{eV}$ where both prescriptions share the same high-energy
nodes and $E_{\rm hole}$ cap.

:::{table} Photoelectron kinetic-energy share nodes $\gamma_{\rm pe}$ above $13.6\,\mathrm{eV}$ reduced from nine $\mathrm{C_{13}}\text{–}\mathrm{C_{20}}$ neutral PAHs ({cite:t}`pi-Hrodmarsson2025`), and excess-energy nodes for the opt-in `photoelectron_partition = "hrodmarsson25"` below $13.6\,\mathrm{eV}$.
:name: tbl-pi-partition-nodes

| High-energy grid ($E_{\rm ref}$, default above $13.6\,\mathrm{eV}$) | $\gamma_{\rm pe}$ | Opt-in excess grid ($E_{\rm ph}-\mathrm{IP}_Z$, `"hrodmarsson25"`) | $\gamma_{\rm pe}$ |
|---:|---:|---:|---:|
| $13.6\,\mathrm{eV}$ | 0.46 (data mean 0.47) | $0.5\text{ / }1.0\,\mathrm{eV}$ | 0.860 / 0.777 |
| $15.0\,\mathrm{eV}$ | 0.49 | $1.5\text{ / }2.0\,\mathrm{eV}$ | 0.737 / 0.678 |
| $18.0\,\mathrm{eV}$ | 0.56 | $3.0\text{ / }4.0\,\mathrm{eV}$ | 0.650 / 0.565 |
| $20.0\,\mathrm{eV}$ | 0.58 | $5.0\text{ / }6.0\,\mathrm{eV}$ | 0.530 / 0.483 |
| $21.9\,\mathrm{eV}$ | 0.58 (capped $E_{\rm hole}$ above) | — | — |

:::

:::{admonition} Choice: Constant coronene share (0.46) below 13.6 eV vs. Hrodmarsson+25 (C₁₃–C₂₀) & untested >22 eV rule
:class: calima-choice

CALIMA keeps $\gamma_{\rm pe,0} = 0.46$ below $13.6\,\mathrm{eV}$ from {cite:t}`pi-Berne2022`
(Appendix C.4: the unweighted mean of {cite:t}`pi-Brechignac2014`'s coronene photoelectron
spectra over $7.3\text{–}10.5\,\mathrm{eV}$, $0.46 \pm 0.06$), rather than adopting the
higher small-PAH curve `"hrodmarsson25"` ({numref}`fig-pi-share`, {numref}`tbl-pi-partition-nodes`),
because coronene ($\mathrm{C_{24}H_{12}}$) is the only molecule inside CALIMA's PAH library
size range: the nine $\mathrm{C_{13}}\text{–}\mathrm{C_{20}}$ PAHs in
{cite:t}`pi-Hrodmarsson2025` exhibit lower electronic state densities and give $0.64\text{–}0.86$
over the same $0.1\text{–}3.2\,\mathrm{eV}$ excess window (raising far-UV gas heating by up to
$\sim 1.9\times$). Above $21.9\,\mathrm{eV}$, no energy-resolved PAH photoelectron partition
exists, leaving the constant-hole assumption untested against deeper $\sigma$-shell ionisation.
:::

:::{figure} ../../_static/pah_photophysics/03-photoionisation/photoelectron_share.png
:name: fig-pi-share
:width: 100%
:alt: Photoelectron kinetic energy share against photon energy and excess energy comparing default, Hrodmarsson+25, and coronene data.

Photoelectron kinetic-energy fraction $\langle E_{\rm pe} \rangle / (E_{\rm ph} - \mathrm{IP}_0)$
for a neutral of $\mathrm{IP}_0 = 7.3\,\mathrm{eV}$: CALIMA default (red solid, $0.46$ joined
to {numref}`tbl-pi-partition-nodes`), opt-in `"hrodmarsson25"` (blue dashed), individual
$\mathrm{C_{13}}\text{–}\mathrm{C_{20}}$ spectra ({cite:t}`pi-Hrodmarsson2025`, grey), and
coronene's $0.46 \pm 0.06$ window ({cite:t}`pi-Berne2022`, {cite:t}`pi-Brechignac2014`, shaded orange).
:::

## Anion photodetachment

Under the default `Params.detachment = "valence"`, a PAH anion ($Z = -1$) detaches via three
competing channels summed below $13.6\,\mathrm{eV}$ (`population.statistical_detachment`):

1. **Prompt threshold photodetachment ($y_{\rm p}$):** Direct removal of the weakly bound
   extra electron follows {cite:t}`pi-WeingartnerDraine2001` (eq. 20; fitted roughly to
   measured $\mathrm{C_6F_6^-}$ cross sections of {cite:t}`pi-Christophorou1994`),

   $$
   \sigma_{\rm pdt}(E_{\rm ph}) = 1.2\times 10^{-17}\,\frac{\xi_{\rm pdt}}{(1 + \xi_{\rm pdt}^2/3)^2}\ \mathrm{cm^2}, \qquad \xi_{\rm pdt} = \frac{E_{\rm ph} - \mathrm{EA}}{3\,\mathrm{eV}} \quad (E_{\rm ph} > \mathrm{EA}),
   $$ (eq-pi-pdt)

   giving prompt probability $y_{\rm p} = \sigma_{\rm pdt} / \sigma$ and electron energy
   $E_{\rm ph} - \mathrm{EA}$. Because {eq}`eq-pi-pdt` is part of total absorption, CALIMA
   enforces $\sigma \ge \sigma_{\rm pdt}$ (`population.absorption_sigma`; the WD01 floor)
   over the library cross section $\sigma_{\rm lib}$.

2. **Valence photoionisation ($y_{\rm v}$):** Absorptions not detaching promptly can eject a
   tighter valence electron above the anion's valence threshold
   $\mathrm{IP}_{\rm val} = \max(\mathrm{EA},\ \mathrm{IP}_0 - \Delta_{\rm mol})$,
   one Coulomb step below the neutral IP (`population.anion_valence_threshold` uses the
   molecule's own uncalibrated DFT step $\mathrm{IP}_{{\rm DFT},+1} - \mathrm{IP}_{{\rm DFT},0}$
   whenever it exists within $25\%$ of {eq}`eq-pi-step`, falling back to $\Delta_{\rm fit}$
   otherwise; yielding $3.55$, $3.75$, and $3.88\,\mathrm{eV}$ for $\mathrm{C_{24}H_{12}^-}$,
   $\mathrm{C_{54}H_{18}^-}$, and $\mathrm{C_{96}H_{24}^-}$), using {eq}`eq-pi-jochims`
   and {eq}`eq-pi-ek`. Excluding this channel (`"statistical"`) leaves large diffuse-cloud
   anions like $\mathrm{C_{96}H_{24}^-}$ at $0.75$ abundance vs. $0.13$ in
   {cite:t}`pi-Tielens2005` because delayed detachment loses to IR cooling.

3. **Delayed thermionic autodetachment ($P_{\rm det}$):** Remaining absorptions convert
   internally and detach thermally with microcanonical detailed-balance probability
   $P_{\rm det}(E_{\rm ph})$ before IR cooling drops energy below $\mathrm{EA}$
   ({cite:t}`pi-Bull2015`, {cite:t}`pi-Iida2021`; {doc}`charge-balance`), ejecting slow
   electrons of mean energy $\sim 0.1\text{–}0.3\,\mathrm{eV}$.

Combining all three below $13.6\,\mathrm{eV}$ gives total anion detachment yield

$$
Y_{\rm ion}^{(-1)}(E_{\rm ph}) = y_{\rm p} + (1 - y_{\rm p})\,y_{\rm v} + (1 - y_{\rm p})(1 - y_{\rm v})\,P_{\rm det},
$$ (eq-pi-anion-yield)

with electron kinetic energy equal to their yield-weighted mean ({numref}`fig-pi-anion`).
Above $13.6\,\mathrm{eV}$, $Y_{\rm ion}^{(-1)}$ ramps linearly to unity at $20\,\mathrm{eV}$;
under `"valence"` electrons follow {eq}`eq-pi-ek` above $\mathrm{IP}_{\rm val}$ continuously
($5.49$ vs. $5.46\,\mathrm{eV}$ across $13.6\,\mathrm{eV}$ for $\mathrm{C_{24}H_{12}^-}$).
Under `"statistical"`, the probability share $Y_{\rm ion}^{(-1)}(13.6)$ already accounted for
at $13.6\,\mathrm{eV}$ preserves its $13.6\,\mathrm{eV}$ mixture's mean product internal
energy $E_{\rm int}(13.6) = 13.6\,\mathrm{eV} - \mathrm{EA} - \langle E_{\rm pe}\rangle(13.6)$,
and only the ramp increment above $13.6\,\mathrm{eV}$ draws from {eq}`eq-pi-ek` so that
$\langle E_{\rm pe}\rangle$ stays strictly continuous across the Lyman limit. Two simpler
benchmark modes—`"jochims"` ({eq}`eq-pi-jochims` from $\mathrm{EA}$) and `"unity"` ($Y_{\rm ion}^{(-1)} = 1$
above $\mathrm{EA}$)—give the outgoing electron all of $E_{\rm ph} - \mathrm{EA}$.

:::{figure} ../../_static/pah_photophysics/03-photoionisation/anion_detachment.png
:name: fig-pi-anion
:width: 100%
:alt: Detachment yield and mean electron energy of C24-, C54-, and C96- under valence and statistical modes.

Anion photodetachment yield $Y_{\rm ion}^{(-1)}$ (left) and mean electron kinetic energy
(right, plotted for $Y_{\rm ion}^{(-1)} \ge 0.1$) for $\mathrm{C_{24}H_{12}^-}$,
$\mathrm{C_{54}H_{18}^-}$, and $\mathrm{C_{96}H_{24}^-}$ under default `detachment="valence"`
(solid) vs. `detachment="statistical"` (dashed).
:::

**Sub-1 eV photodetachment and the WD01 absorption floor.** Because small and medium PAH
anions have $\mathrm{EA} < 1\,\mathrm{eV}$ ($\mathrm{C_{16}H_{10}^-}$ $0.37\,\mathrm{eV}$,
$\mathrm{C_{24}H_{12}^-}$ $0.48\,\mathrm{eV}$ on CALIMA's calibrated ladder), visible
and NIR photons between $\mathrm{EA}$ and $1\,\mathrm{eV}$ actively detach them under
`Draine + old stars` ({numref}`tbl-pi-sub1ev-anion`). The WD01 floor exceeds the Octopus
TD-LDA absorption cross section ($\sigma_{\rm pdt} > \sigma_{\rm lib}$) only for anions
smaller than ovalene ($\mathrm{C_{32}H_{14}^-}$), boosting total detachment by $+22.6\%$ on
pyrene⁻ and $+2.2\%$ on coronene⁻ while leaving $N_{\rm C} \ge 32$ untouched.

:::{table} Sub-1 eV anion photodetachment shares and impact of enforcing the {eq}`eq-pi-pdt` absorption floor ($\sigma \ge \sigma_{\rm pdt}$) over the library cross section $\sigma_{\rm lib}$ under `Draine + old stars` ($G_0 = 1$, default `"valence"` detachment).
:name: tbl-pi-sub1ev-anion

| Anion | Calibrated $\mathrm{EA}$ ($\mathrm{eV}$) | $< 1\,\mathrm{eV}$ share of total detachment | Prompt fraction within $< 1\,\mathrm{eV}$ | Energy span where $\sigma_{\rm pdt} > \sigma_{\rm lib}$ | Total rate boost from WD01 floor |
|---|---:|---:|---:|---|---:|
| $\mathrm{C_{16}H_{10}^-}$ | 0.37 | 10.5 % | 100.0 % | $0.60\text{–}3.70\,\mathrm{eV}$ | $+22.6\%$ |
| $\mathrm{C_{24}H_{12}^-}$ | 0.48 | 9.1 % | 52.9 % | $0.58\text{–}2.43\,\mathrm{eV}$ ($\le 2.94\times$) | $+2.2\%$ |
| $\mathrm{C_{32}H_{14}^-}$ | 1.21 | 0.0 % | — | None (max $0.61\times$) | $0.0\%$ |
| $\mathrm{C_{54}H_{18}^-}$ | 1.52 | 0.0 % | — | None (max $0.07\times$) | $0.0\%$ |

:::

:::{admonition} Open question: Ab initio DFT photodetachment cross sections and near-threshold resonances
:class: calima-open

Every prompt photodetachment rate in CALIMA—including the $\sigma \ge \sigma_{\rm pdt}$
sub-1 eV floor—rests on a single rough fit to $\mathrm{C_6F_6^-}$ ({eq}`eq-pi-pdt`),
since no absolute PAH-anion photodetachment cross section is measured. Cryogenic action
spectroscopy also shows sharp autoionising resonances just above threshold (e.g., $0.37$
and $0.47\,\mathrm{eV}$ above tetracene⁻'s $1.0402\,\mathrm{eV}$ EA; {cite:t}`pi-Sagan2022`),
missing from any smooth curve. CALIMA's ground-state TD-LDA Octopus library
({doc}`octopus-library`) uses Perdew–Zunger LDA in a compact $5\,\text{Å}$ box, which
suffers from self-interaction error on diffuse anion HOMOs and mixes bound excitations
with box-discretised continuum states. Replacing {eq}`eq-pi-pdt` with molecule-specific
ab initio calculations therefore requires either (i) Dyson-orbital norms with
orthogonalised plane-wave continuum states from range-separated hybrid DFT
({cite:t}`pi-Gozem2015`, e.g., $\omega\text{B97X-D}/\text{aug-cc-pVDZ}$ on pyrene⁻,
coronene⁻, ovalene⁻), or (ii) real-time TD-DFT with average-density self-interaction
correction (`ADSIC`) and photoelectron mask / t-SURFF momentum flux extraction in a wide
box ({cite:t}`pi-DeGiovannini2012`; {doc}`open-questions`).
:::

## Inner-shell (C 1s) ionisation and Auger cascades

Above $\sim 282\,\mathrm{eV}$, carbon $1s$ excitation and photoionisation follow
`population.kshell_branching` and `population.kshell_rates` up to $10\,\mathrm{keV}$
(under `Params.kshell = "auger"`). The free core-ionisation edge shifts rigidly with net
charge just as the valence levels do ({cite:t}`pi-Huo2022`):

$$
E_{\rm K}(Z) = 291.0\,\mathrm{eV} + \mathrm{IP}_Z - \mathrm{IP}_0,
$$ (eq-pi-kedge)

anchored to {cite:t}`pi-Verner1996`'s atomic C $1s$ threshold ($291.0\,\mathrm{eV}$, vs.
gas-phase benzene at $290.42\,\mathrm{eV}$), with an unescaped Coulomb-window depth

$$
\Delta_{\rm K}(Z) = (Z+1)\,\left(\mathrm{IP}_{Z+1} - \mathrm{IP}_Z\right).
$$ (eq-pi-window-depth)

At $Z = +2$, the valence window step $\Delta_{\rm C}(Z)$ in {eq}`eq-pi-window` uses the step
*below* $Z$ (including the $+0.64 - 0.33 = +0.31\,\mathrm{eV}$ calibration jump, making
$\Delta_{\rm C}$ about $0.9\,\mathrm{eV}$ deeper than $\Delta_{\rm K}$), whereas for
$Z \ge +3$ on the uniform extended ladder $\Delta_{\rm C}(Z) = \Delta_{\rm K}(Z)$.

Depending on photon energy, each K-shell absorption follows one of three branches
({numref}`tbl-pi-kshell-branches`, {numref}`fig-pi-kshell`): the core hole either relaxes
by X-ray fluorescence (probability $\omega_{\rm K} = 2.8\times 10^{-3}$; {cite:t}`pi-Krause1979`)
or by KVV Auger decay ejecting one electron ($1 - f_{\rm DA}$) or two electrons
($f_{\rm DA} = 0.09$; {cite:t}`pi-HultRoos2018` hydrocarbon range $7\text{–}12\%$). Every
escaping electron then passes through `impact.escape_outcomes` ({doc}`energetic-particles`),
depositing additional collisional heating $E_{\rm int}^{\rm coll}$ and potentially knocking
out secondary electrons before leaving the molecule.

:::{table} Carbon $1s$ core-hole branches per absorption (`population.kshell_rates`), where $E_{A1} = E_{\rm K}(Z) - \mathrm{IP}_Z - \mathrm{IP}_{Z+1} - E_{\rm Aug}^*$ is the baseline single-Auger kinetic energy. Product ions retain Auger excitation $E_{\rm Aug}^* = 17.3\,\mathrm{eV}$ ({cite:t}`pi-Carniato2020`, {cite:t}`pi-Huo2023`) plus secondary collisional heating $E_{\rm int}^{\rm coll}$.
:name: tbl-pi-kshell-branches

| Branch | Photon energy range | Primary photoelectron fate | Auger electron(s) energy (before outgoing collisions) |
|---|---|---|---|
| `free` | $E_{\rm ph} \ge E_{\rm K}(Z)$ | Escapes with $E_{\rm ph} - E_{\rm K}(Z)$ | Single: $E_{A1}$; Double: shares $E_{A1} - \mathrm{IP}_{Z+2}$ |
| `window` | $E_{\rm K}(Z) - \Delta_{\rm K}(Z) \le E_{\rm ph} < E_{\rm K}(Z)$ | Bound in Coulomb well; escapes ($\sim 0\,\mathrm{eV}$) per `coulomb_escape` | Single: $E_{A1} - (E_{\rm K}(Z) - E_{\rm ph})$; Double: shares less $\mathrm{IP}_{Z+2}$ |
| `stay` | $E_{\rm ph} < E_{\rm K}(Z) - \Delta_{\rm K}(Z)$ ($1s \to \pi^*$, $\ge 282.1\,\mathrm{eV}$) | Remains bound (one charge fewer than the `free` branch) | Single: $E_{\rm ph} - \mathrm{IP}_Z - E_{\rm Aug}^*$; Double: shares less $\mathrm{IP}_{Z+1}$ |

:::

Each branch preserves the full energy budget to machine round-off: the photoelectron, Auger
electrons, fluorescence photons, ladder-priced ionisation work, and product internal energy
sum to $E_{\rm ph}$ within $\le 1.7\times 10^{-16}$ across all states and `coulomb_escape`
options. The tiny radiative fluorescence loss ($\omega_{\rm K} = 0.28\%$ of core vacancies)
is subtracted cleanly from outgoing electron kinetic power in the charge and heating solver,
whereas the emitted $\sim 277\,\mathrm{eV}$ C $\mathrm{K\alpha}$ X-ray photon is **not**
added to CALIMA's infrared emission spectra ({doc}`emission`); giving that $0.28\%$ branch
$E_{\rm Aug}^*$ over-allocates at most $0.2\%$ of K-shell power.

:::{figure} ../../_static/pah_photophysics/03-photoionisation/kshell.png
:name: fig-pi-kshell
:width: 100%
:alt: Charge-change probabilities and electron kinetic energy across the C 1s edge of C54H18 at Z = +3.

Carbon $1s$ absorption of $\mathrm{C_{54}H_{18}^{3+}}$ ({eq}`eq-pi-kedge` gives
$E_{\rm K} = 299.4\,\mathrm{eV}$, shaded Coulomb window depth {eq}`eq-pi-window-depth`
$\Delta_{\rm K} = 11.2\,\mathrm{eV}$). Left: pre-collision charge-change probabilities
($\Delta Z = 0\text{ to }+3$). Right: mean electron energy per absorption compared against
the exact photon energy budget left after work, fluorescence, and $E_{\rm Aug}^* = 17.3\,\mathrm{eV}$
product excitation (agreeing to $3\times 10^{-14}\,\mathrm{eV}$).
:::

## Where the absorbed energy goes

Every absorbed photon partitions identically into **outgoing electron kinetic energy** (which
heats the gas), **ionisation work** along the charge ladder, and **internal excitation** of
the molecule—which subsequently exits through infrared vibrational emission, recurrent
fluorescence (when active; {doc}`molecules-cascade`), $\mathrm{H}$ and $\mathrm{H_2}$ loss
({doc}`hydrogenation`), carbon-skeleton ($\mathrm{C_2H_2}$) loss, or Coulomb fission /
proton emission ({doc}`destruction`). {numref}`tbl-pi-budget` evaluates this partition
for $\mathrm{C_{54}H_{18}}$ across six astrophysical radiation environments.

:::{table} Absorbed photon energy budget of $\mathrm{C_{54}H_{18}}$ across charge states $Z = 0\text{ to }+3$ and six radiation environments ($G_0 = 1$ unless unscaled old stars enter). The three fractional energy columns sum to $1$ to $\le 2.2\times 10^{-16}$.
:name: tbl-pi-budget

| Radiation field | $Z$ | $\langle E_{\rm abs}\rangle$ ($\mathrm{eV}$) | Ionisations / abs. | Electron KE | Ionisation work | Internal energy |
|---|---:|---:|---:|---:|---:|---:|
| Mathis+83 ISRF ($0.5\text{–}13.6\,\mathrm{eV}$) | $0$ | 4.82 | 0.069 | 0.030 | 0.093 | 0.877 |
|  | $+1$ | 2.71 | 0.011 | 0.006 | 0.037 | 0.957 |
|  | $+2$ | 2.39 | 0.001 | 0.000 | 0.004 | 0.995 |
|  | $+3$ | 2.39 | 0.000 | 0.000 | 0.000 | 1.000 |
| Draine $+$ old stars ($0.5\text{–}13.6\,\mathrm{eV}$) | $0$ | 4.63 | 0.061 | 0.026 | 0.086 | 0.888 |
|  | $+1$ | 2.58 | 0.009 | 0.004 | 0.032 | 0.963 |
|  | $+2$ | 2.28 | 0.001 | 0.000 | 0.003 | 0.997 |
|  | $+3$ | 2.28 | 0.000 | 0.000 | 0.000 | 1.000 |
| Draine FUV only ($5.0\text{–}13.6\,\mathrm{eV}$) | $0$ | 8.13 | 0.206 | 0.051 | 0.165 | 0.785 |
|  | $+1$ | 8.13 | 0.087 | 0.013 | 0.096 | 0.891 |
|  | $+2$ | 8.10 | 0.007 | 0.000 | 0.010 | 0.989 |
|  | $+3$ | 8.10 | 0.000 | 0.000 | 0.000 | 1.000 |
| Kurucz $15{,}000\,\mathrm{K}$ ($0.5\text{–}13.6\,\mathrm{eV}$) | $0$ | 5.87 | 0.077 | 0.023 | 0.086 | 0.891 |
|  | $+1$ | 5.29 | 0.023 | 0.005 | 0.038 | 0.957 |
|  | $+2$ | 5.12 | 0.001 | 0.000 | 0.002 | 0.997 |
|  | $+3$ | 5.12 | 0.000 | 0.000 | 0.000 | 1.000 |
| Kurucz $40{,}000\,\mathrm{K}$ ($0.5\text{–}100\,\mathrm{eV}$) | $0$ | 12.28 | 0.556 | 0.228 | 0.295 | 0.477 |
|  | $+1$ | 12.34 | 0.460 | 0.155 | 0.334 | 0.511 |
|  | $+2$ | 12.45 | 0.244 | 0.071 | 0.237 | 0.692 |
|  | $+3$ | 12.45 | 0.142 | 0.037 | 0.170 | 0.793 |
| AGN power law ($\alpha_{\rm PL}=1.2$, $1\text{–}500\,\mathrm{eV}$) | $0$ | 10.25 | 0.359 | 0.273 | 0.228 | 0.498 |
|  | $+1$ | 8.81 | 0.264 | 0.207 | 0.270 | 0.523 |
|  | $+2$ | 8.13 | 0.151 | 0.134 | 0.226 | 0.640 |
|  | $+3$ | 8.13 | 0.104 | 0.098 | 0.192 | 0.710 |

:::

For the AGN power-law field ($\alpha_{\rm PL}=1.2$), carbon $1s$ K-shell absorption
contributes $0.7\%$ of total absorbed power when truncated at $500\,\mathrm{eV}$ and
$0.9\%$ when extended to $10\,\mathrm{keV}$ (with $\sim 1.5\text{–}1.75\times 10^{-5}$
lost to C $\mathrm{K\alpha}$ X-ray fluorescence).

## Parameters

{numref}`tbl-pi-params` lists all configurable `Params` fields controlling charge ladders,
photoionisation yields, anion detachment, photoelectron energy sharing, and C $1s$ K-shell
treatment.

:::{table} Photoionisation, detachment, photoelectron, and inner-shell parameters in `Params`.
:name: tbl-pi-params

| Parameter | Default | Alternatives | Summary & source |
|---|---|---|---|
| `Params.threshold_calibration` | `"measured"` | `"measured_v1"`, `"none"` | Per-step shifts ({numref}`tbl-pi-shifts`) & DFT ladder extension ({eq}`eq-pi-step`) |
| `Params.charge_ladder` | `"cold_limit"` | `"library"` | Extends ladder to cold Coulomb disruption limit; `"library"` stops at $Z_{\rm lib}$ |
| `Params.yield_model` | `"jochims"` | `"lepage"` | {eq}`eq-pi-jochims` ({cite:t}`pi-Jochims1996`); `"lepage"` uses {eq}`eq-pi-lepage` ({cite:t}`pi-Montillaud2013` $\mathrm{eV}$ form) |
| `Params.yield_cation` | `"wenzel"` | `"jochims"` | {eq}`eq-pi-wenzel` ({cite:t}`pi-Wenzel2020`) where $N_{\rm C}\ge 32$ and $\mathrm{IP}_{+1}<11.3\,\mathrm{eV}$ |
| `Params.yield_euv` | `"unity20"` | `"continued"` | Forces $Y_{\rm ion}=1$ above $\max(20\,\mathrm{eV}, \mathrm{IP}_Z)$ |
| `Params.coulomb_escape` | `"none"` | `"window"`, `"y2"` | Bound-electron escape fraction ({eq}`eq-pi-window`) for $Z\ge +2$ & C $1s$ window |
| `Params.double_ionisation` | `"none"` | `"knockout"` | Double-ionisation branching curve {eq}`eq-pi-double` |
| `Params.detachment` | `"valence"` | `"statistical"`, `"jochims"`, `"unity"` | Prompt WD01 ({eq}`eq-pi-pdt`), valence, & delayed detachment ({eq}`eq-pi-anion-yield`) |
| `Params.photoelectron_partition` | `0.46` | float, `"hrodmarsson25"` | $<13.6\,\mathrm{eV}$ share ({cite:t}`pi-Berne2022`), joined to {numref}`tbl-pi-partition-nodes`; reaches collisions |
| `Params.photoelectron_reference` | `"neutral"` | `"photon"` | Neutral-excess energy mapping for charged PAHs |
| `Params.ionisation_heating` | `True` | `False` | Routes residual $E_{\rm int}$ to product ion cascade |
| `Params.ionising_photons_heat` | `False` | `True` | Legacy baseline convention keeping $E_{\rm int}$ on absorbing molecule |
| `Params.kshell` | `"auger"` | `"single"` | Tracks C $1s$ Auger cascades & outgoing collisions to $10\,\mathrm{keV}$ |

:::

## Validation

Every threshold fit, yield join, photoelectron energy closure, anion detachment branch, and
K-shell cascade is checked continuously by `tests/test_pahchem_photoion_invariants.py`,
`tests/test_pahchem_kshell.py`, `tests/test_pahchem_coulomb_escape.py`,
`tests/test_pahchem_double_ionisation.py`, `tests/test_pahchem_hrodmarsson2025.py`,
`tests/test_pahchem_lepage01.py`, and `tests/test_pahchem_wenzel2020.py`, alongside Topic 3
audit scripts ({numref}`tbl-pi-validation`):

:::{table} Summary of automated Topic R3 verification gates and numerical invariants. Here $A_{\rm ion}$ is absorbed ionising photon power, $G_{\rm pe}$ is outgoing electron kinetic power, $W_{\rm ion}$ is summed ladder ionisation work, and $E_{\rm int}$ is product internal heating power.
:name: tbl-pi-validation

| Check | Measured accuracy / behaviour | Scope |
|---|---|---|
| Per-step IP calibration (`G-IP`) | Median residual $\le 0.02\,\mathrm{eV}$ ($\mathrm{EA}, \mathrm{IP}_0, \mathrm{IP}_{+1}$); $0.35\,\mathrm{eV}$ ($\mathrm{IP}_{+2}$) | Coronene/ovalene anchors & DFT extension tested continuously (`test_pahchem_photoion_invariants.py`); full 1,417-molecule audit monotonic (`c03_ladder_v400`) |
| Valence energy closure (`c02`) | $|A_{\rm ion} - G_{\rm pe} - W_{\rm ion} - E_{\rm int}| / A_{\rm ion} \le 2.2\times 10^{-16}$ | Default, `knockout`, `0.5` partition; all 6 fields in {numref}`tbl-pi-budget` |
| C $1s$ K-shell energy closure (`G-E`) | Worst relative residual $1.67\times 10^{-16}$ | $\mathrm{C_{24}}$, $\mathrm{C_{54}}$, $\mathrm{C_{96}}$, all $Z$, all `coulomb_escape` modes |
| Statistical detachment continuity (`D-2`) | Smooth $\langle E_{\rm pe} \rangle$ across $13.6\,\mathrm{eV}$ ($0.329\,\mathrm{eV}$ on both sides for $\mathrm{C_{24}^-}$) | $\mathrm{C_{24}^-}$, $\mathrm{C_{54}^-}$, $\mathrm{C_{96}^-}$, $\mathrm{C_{43}H_{17}^-}$ ($\le 1.1\times 10^{-4}$ grid closure) |
| {cite:t}`pi-Hrodmarsson2025` Zenodo reduction | Code `PARTITION_NODES` match reduced $\mathrm{C_{13}}\text{–}\mathrm{C_{20}}$ means to $\le 0.015$ | SOLEIL DELICIOUS III PEPICO matrices ($15\text{–}21.9\,\mathrm{eV}$) |

:::

## References

:::{bibliography}
:filter: docname in docnames
:keyprefix: pi-
:labelprefix: pi-
:::
