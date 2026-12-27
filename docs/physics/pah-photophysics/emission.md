(pah-photophysics-emission)=
# IR emission and observables

How CALIMA turns the energy a PAH takes in into an infrared spectrum: what each absorbed photon, captured electron or particle passage does to a molecule, how the vibrational cascade radiates it, which band positions and widths the lines get, how the states of a population are added up, where the energy goes, and which observable band fluxes and ratios come out. The code is in `pycalima.pahchem.emission`, `band_conventions`, `energy_me`, `family_emission`, `spectral_fit` and `pycalima.pahchem.population`.

## What emits, and when

A PAH in a radiation field is repeatedly given a lump of internal energy by one of four events: it absorbs a photon ({doc}`absorption`), it captures an electron or exchanges charge with an ion ({doc}`charge-balance`), a cosmic ray or hot-gas particle passes through it ({doc}`energetic-particles`), or it is left excited by the loss of an H atom ({doc}`hydrogenation`). CALIMA calls the lump a **deposit** of energy $E_0$. A hot molecule can then do three things with it, and these are the three ways out of the cascade:

1. **Radiate in the infrared (IR).** Each vibrational mode $i$ emits photons at the rate $k_i^{\rm IR}(E)$ ({eq}`eq-mc-kir` in {doc}`molecules-cascade`).
2. **Radiate in the visible or near-IR by recurrent fluorescence (RF)**, through a low-lying electronic state ({doc}`molecules-cascade`).
3. **Lose an atom or a molecule** (H, $\mathrm{H_2}$, $\mathrm{C_2H_2}$, a proton), which carries away the bond energy $E_0^{\rm loss}$ and a kinetic energy release (KER), and leaves a product that can itself radiate or lose more ({doc}`hydrogenation`, {doc}`destruction`).

Whatever is left in a molecule that can no longer emit (a floor of the energy grid, or a state with no emitting modes) is booked separately. Photoelectrons, and the energy stored as ionisation, are the other exits of the energy a molecule takes in. {numref}`tbl-em-symbols` lists the symbols.

::::{table} Notation used on this page.
:name: tbl-em-symbols

| Symbol | Meaning | Units |
|---|---|---|
| $E_0$, $E$ | Energy of a deposit, internal energy during the cascade | $\mathrm{eV}$ |
| $\tilde\nu_i$, $A_i$ | Wavenumber and Einstein coefficient of mode $i$ | $\mathrm{cm^{-1}}$, $\mathrm{s^{-1}}$ |
| $X_i(E_0)$ | Energy radiated by mode $i$ in the cascade that starts at $E_0$ | $\mathrm{cm^{-1}}$ |
| $W_{s,Z,k}$ | Share of molecule $s$ in charge $Z$ and hydrogenation $N_{\rm H,0} - k$ | dimensionless |
| $P_s(\tilde\nu)$ | IR power per molecule, per $\mathrm{cm^{-1}}$ | $\mathrm{s^{-1}}$ |
| $F_b$ | Power in the band window $b$ | $\mathrm{cm^{-1}\,s^{-1}}$ |
| $T_{\rm cl}$, $\chi'_c$ | Classical temperature of equal energy; slope of the position of class $c$ | $\mathrm{K}$, $\mathrm{cm^{-1}\,K^{-1}}$ |
| $\mathrm{IP}_Z$, $d$ | Ionisation potential of charge $Z$; its shift for hydrogenation state $N_{\rm H}$ | $\mathrm{eV}$ |

IR powers are in units of $\mathrm{cm^{-1}\,s^{-1}}$ per molecule (energy in wavenumbers, $1\,\mathrm{cm^{-1}} = 1.986\times 10^{-23}\,\mathrm{J}$), the unit of the cascade code.
::::

## The choices at a glance

{numref}`tbl-em-defaults` gives the default of every choice of the emission model and the alternatives kept as brackets or opt-ins. The sections below explain each.

::::{table} Choices of the emission model (fields of `Params`, constructor arguments of `Population`, and `band_conventions`).
:name: tbl-em-defaults

| Choice | Default | Brackets and opt-ins |
|---|---|---|
| What a loss leaves (`loss_products`) | `"sequential"`: the bases book the loss energy as sinks and the product radiates on (Klots KER), on both hydrogenation chains | `"cold"`: the product restarts cold, no sinks |
| Band positions and profiles (`band_convention`) | `"sourced_tdep"`: laboratory laws at each photon's own emission temperature | `"legacy"`, `"sourced"`, `"pahdb400"` |
| C–H shift slope factor | $1.0$ | $0.75$, labelled ad hoc |
| C–H stretch intensity (`stretch_scale`) | $1$ (PAHdb v4.00 as released) | gas phase $10^{-0.17}$, matrix $10^{-0.29}$ |
| Ion absorption below $1.8\,\mathrm{eV}$ (`nir_ions`) | `"octopus"`: the Octopus TD-DFT library | `"dl07"`, `"cut_1p1"` |
| States below the ladder (`deep_emission`) | silent: they absorb but emit nothing | `Population(deep_emission=True)` |
| Super-hydrogenated states (`superh_emission`) | `"parent"`: the parent's modes | `"ch_split"` |
| Recurrent fluorescence | off in `Population`; the books carry an RF term | `rf_levels = "uvlib"` |
| Hydrogenation chain (`hydrogen_chain`) | `"charge_averaged"` | `"joint"`: every $(Z, N_{\rm H})$ state emits at its own threshold |
| IR rate sensitivity (`ir_scale`) | $1$ | $3$, ad hoc |
::::

## From a deposit to lines

### The cascade, its sinks and products

For a deposit $E_0$, the cascade ({doc}`molecules-cascade`) gives the expected number of photons $\bar n_i(E_0)$ that mode $i$ emits before the molecule is cold or has lost an atom. The energy that mode radiates is $X_i = h c\,\tilde\nu_i\,\bar n_i$, and the books of one deposit close:

$$
E_0 = \sum_i X_i(E_0) + E_{\rm RF} + E_{\rm sink} + E_{\rm prod} + E_{\rm floor},
$$ (eq-em-deposit)

where $E_{\rm RF}$ is the RF energy, $E_{\rm sink}$ the bond energy plus KER of the losses, $E_{\rm prod}$ the energy that the products radiate or lose in turn (zero if they are not followed), and $E_{\rm floor}$ the energy stuck in bins that cannot emit (the lowest modes of some small PAHs are IR-inactive; this is $0.07\text{–}0.3\,\%$ of a deposit for $\mathrm{C_{24}H_{12}}$ in charges $0$ and $+2$).

:::{admonition} CALIMA modelling choice: loss sinks in the emission bases, with products that radiate on
:class: calima-choice

An H or $\mathrm{H_2}$ loss removes energy from the molecule that no longer comes out as IR from it. With `loss_products = "sequential"` (the default on both chains) CALIMA books $E_0^{\rm loss} + \mathrm{KER}$ of every loss as a sink in the emission cascade of each state and each deposit, and the product starts from the residual energy $E - E_0^{\rm loss} - \mathrm{KER}$ ({eq}`eq-hy-seq-ker` in {doc}`hydrogenation`), cascades on its own modes and may lose again. The KER is statistical, $k_{\rm B}T$ of the product (Klots). The only measured PAH values are those of pyrene cations at microseconds and high excess energy ({cite:t}`em-Ling1995`); {cite:t}`em-Hansen2024` show that the KER follows the product temperature with a finite-heat-capacity correction. No measurement near threshold exists for $N_{\rm C} > 16$, so the choice rests on the physics, not on data. `"cold"` is kept: its bases are sink-free and the product restarts cold.

The emission side is where the choice shows. In the translucent cell, $\mathrm{C_{24}H_{12}}$ books $2.2\,\%$ of the absorbed power as loss sinks, and its $3.3/(11.0+11.2)$ ratio falls by $4.5\,\%$; where the molecule is nearly dehydrogenated, the ratio of the states that remain on the ladder falls by $23\text{–}29\,\%$ because they now emit what the products leave. The hydrogenation distribution $f(N_{\rm H,0})$ moves by at most $0.014$ ({doc}`hydrogenation`).
:::

### Recurrent fluorescence

RF competes with IR emission at high internal energies ({doc}`molecules-cascade`). The molecules of `Population` carry no RF levels by default, so the RF terms of the books are zero; `Params.rf_levels = "uvlib"` supplies cation and dication levels from the Octopus library, and the books then report the RF power separately (`rf_bases`, `rf_deposits`, `rf_deep`). No RF datum exists for $N_{\rm C} \ge 24$; the measurements are for small cations ({cite:t}`em-Borja2026`, {cite:t}`em-Stockett2023`).

## Band positions and profiles

The cascade gives power per vibrational mode. A band convention turns every mode, with its scaled PAHdb v4.00 wavenumber, into a line with a shift from the DFT position, a width and a profile. {numref}`tbl-em-conventions` lists the four conventions.

::::{table} The band conventions of `pycalima.pahchem.band_conventions`.
:name: tbl-em-conventions

| Convention | Shift | Width and profile | Role |
|---|---|---|---|
| `sourced_tdep` | Laboratory laws, at the emission temperature of the cascade bin that emits each photon | Laws of width against $T$; pseudo-Voigt for C–H, Lorentzian for the rest | **Default** |
| `sourced` | The same laws at one typical temperature per class ($840\,\mathrm{K}$ C–H, $720\,\mathrm{K}$ C–C, $690$ or $550\,\mathrm{K}$ out-of-plane) | The same | Bracket; no cascade temperature needed |
| `legacy` | $-15\,\mathrm{cm^{-1}}$ for every mode | Lorentzian, $15\,\mathrm{cm^{-1}}$ | Bracket; the former default |
| `pahdb400` | None | Gaussian, $20$ ($<10\,\mu\mathrm{m}$), $15$ ($10\text{–}15\,\mu\mathrm{m}$), $10\,\mathrm{cm^{-1}}$ ($>15\,\mu\mathrm{m}$) | Bracket; PAHdb v4.00's own ({cite:t}`em-Ricca2025`) |
::::

The shift of a mode of class $c$ (C–H stretch, the 6.2, 7.7 and $8.6\,\mu\mathrm{m}$ C–C bands, solo, duo and trio–quartet out-of-plane) and its width at emission temperature $T$ follow

$$
\tilde\nu_i(T) = \tilde\nu_i^{(0)} + \chi'_c\,T_{\rm cl}(T), \qquad
T_{\rm cl}(T) = \frac{E_{\rm vib}(T)}{s\,k_{\rm B}}, \qquad
w_c(T) = w_{0,c} + w_{1,c}\,T,
$$ (eq-em-laws)

where $\tilde\nu_i^{(0)}$ is the cold position, $\chi'_c$ the classical slope of the class, $E_{\rm vib}(T)$ the vibrational energy of the $s$ modes at temperature $T$ (so $T_{\rm cl}$ is the classical temperature of equal energy: *energy matching*), and $w_{0,c}$, $w_{1,c}$ the width intercept and slope. The width laws are quantum-$T$ laws with the rotation removed. In `sourced_tdep` each photon takes {eq}`eq-em-laws` at the microcanonical temperature of the cascade bin it leaves; CALIMA tabulates, per class, the share of the emission in $25\,\mathrm{K}$ temperature bins and builds the lines from those shares.

The sources are the following. The C–C widths and the 7.7 and $8.6\,\mu\mathrm{m}$ slopes are those of {cite:t}`em-Pech2002` Table 2 (coronene), the slopes divided by the factor $0.70$ of energy matching; the $6.2\,\mu\mathrm{m}$ slope is a CALIMA fit to the classical molecular-dynamics spectra of {cite:t}`em-Mai2025` (coronene laboratory slope $-0.038$, {cite:t}`em-Joblin1995` Table 1). The C–H width is the pyrene law of {cite:t}`em-Demyk2026` Table 4 ($10.0 + 0.0159\,T\,\mathrm{cm^{-1}}$, measured at $423\text{–}673\,\mathrm{K}$ and applied from $840\,\mathrm{K}$, so extrapolated). The out-of-plane and C–H slopes by class and $N_{\rm C}$ are CALIMA's own fits to the public spectra of {cite:t}`em-Mai2025` at $50$, $300$ and $600\,\mathrm{K}$; that paper publishes no slopes. Solo out-of-plane modes are moved $+3\,\mathrm{cm^{-1}}$ at zero temperature (jet-cooled ovalene $884.0\,\mathrm{cm^{-1}}$, {cite:t}`em-Lemmens2021` Table A1, against $881.0$ in v4.00).

:::{figure} ../../_static/pah_photophysics/08-emission/conventions.png
:name: fig-em-conventions
:width: 80%
:alt: IR spectra of C24H12, its cation and C54H18 after one 10 eV photon under four band conventions, with the 11.2 micron region enlarged.

IR spectrum of one $10\,\mathrm{eV}$ photon, absorbed by $\mathrm{C_{24}H_{12}}$, $\mathrm{C_{24}H_{12}^+}$ and $\mathrm{C_{54}H_{18}}$, under the four band conventions (each peak-normalised). Insets: $10.5\text{–}11.8\,\mu\mathrm{m}$, with $11.207\,\mu\mathrm{m}$ (solid) and $11.195\,\mu\mathrm{m}$ (dotted) marked. Coronene has no solo hydrogens, so its out-of-plane band is the duo band near $11.6\,\mu\mathrm{m}$; only $\mathrm{C_{54}H_{18}}$ has a solo band near $11.2\,\mu\mathrm{m}$, which `legacy` puts at $11.4\,\mu\mathrm{m}$ and the others at $11.22\text{–}11.27\,\mu\mathrm{m}$. `pahdb400` has almost no wings.
:::

:::{figure} ../../_static/pah_photophysics/08-emission/positions.png
:name: fig-em-positions
:width: 100%
:alt: Shift of the C-H stretch, the 6.2 micron band and the solo out-of-plane band of coronene and ovalene against emission temperature, with laboratory points.

Shift of three band classes against emission temperature (classical temperature by energy matching; coronene's for both molecules). Left: C–H stretch with the default slope factor $1.0$ and the ad hoc $0.75$ bracket. Middle: the $6.2\,\mu\mathrm{m}$ band against the coronene laboratory slope $-0.038\,\mathrm{cm^{-1}\,K^{-1}}$ ({cite:t}`em-Joblin1995`). Right: the solo out-of-plane band of ovalene against the gas ($877\,\mathrm{cm^{-1}}$ at $820\,\mathrm{K}$) and matrix points of {cite:t}`em-Joblin1994` Table 3, the jet-cooled $884.0\,\mathrm{cm^{-1}}$ and the slope $-0.0114$ of {cite:t}`em-CandianSarre2015`. The curves are flat at low $T$ (the plateau below $\sim 200\text{–}300\,\mathrm{K}$) and lie above the laboratory slope below $\sim 1000\,\mathrm{K}$.
:::

:::{admonition} CALIMA modelling choice: temperature-dependent laboratory laws as the default band convention
:class: calima-choice

`legacy` (a $15\,\mathrm{cm^{-1}}$ redshift and a $15\,\mathrm{cm^{-1}}$ Lorentzian) is not what PAHdb uses: the redshift is a correction of a smaller basis set, tested on molecules up to $N_{\rm C} = 32$, and PAHdb v4.00 applies none ({cite:t}`em-Ricca2025`). Whether a cascade shifts a band at all is disputed: {cite:t}`em-Mackie2018` find unshifted peaks with low-energy wings, while the laboratory laws of {cite:t}`em-Joblin1995` and {cite:t}`em-Pech2002` show a linear shift with temperature. The published practice for a photo-excited molecule is those laws at the microcanonical temperature $T(E)$ of the isolated molecule; CALIMA follows it in `sourced_tdep`. Energy matching is CALIMA's own device, used only to convert the classical slopes of {cite:t}`em-Mai2025` into quantum temperatures.

On the Orion Bar's atomic-PDR template (provisional, see the fitting section) the default puts the $11.2\,\mu\mathrm{m}$ peak at $11.218\,\mu\mathrm{m}$, within the gate of $0.02\,\mu\mathrm{m}$ of the observed $11.207\,\mu\mathrm{m}$ ({cite:t}`em-Chown2024`), with a residual rms of $0.25$ against $0.34$ for `legacy`, whose peak is at $11.39\,\mu\mathrm{m}$. `sourced` also passes ($11.216\,\mu\mathrm{m}$); `pahdb400` fails the position ($11.244\,\mu\mathrm{m}$) at the lowest residual ($0.22$). The literature does not decide between `sourced` and `sourced_tdep`; the position of the observed band does.
:::

:::{admonition} Open question: band positions of large, hot PAHs
:class: calima-open

The laboratory laws rest on four molecules up to $N_{\rm C} = 32$ and are linear only above $\sim 200\text{–}300\,\mathrm{K}$; the size dependence of the slopes beyond $N_{\rm C} = 32$ comes from classical dynamics, and the size extrapolation goes in opposite directions in the two sources. Band strengths also change with temperature (the C–H stretch loses $\sim 37\,\%$ between $0$ and $523\,\mathrm{K}$ in an anharmonic calculation for pyrene), which no convention models. The C–H slope factor is bracketed at $0.75\text{–}1.0$ because the peak and half-maximum slopes of the laboratory data differ by up to $25\,\%$; the $3.3\,\mu\mathrm{m}$ window does not see it. See {doc}`open-questions`.
:::

## Intensities

The mode intensities are those of PAHdb v4.00 (B3LYP/6-31G\*), converted to Einstein coefficients ({doc}`molecules-cascade`). Three knobs act on them, all through one function so that every cascade of every model sees the same coefficients.

- **`stretch_scale`** multiplies the Einstein coefficient of the C–H stretches (the modes at $2600\text{–}3200\,\mathrm{cm^{-1}}$, aliphatic included). PAHdb's stretch is too strong against laboratory spectra in every comparison: by $\sim 1.5$ in the gas phase ({cite:t}`em-Lemmens2023`, on v3.20), by $\sim 2$ against the out-of-plane bands ({cite:t}`em-Mackie2022`), and by $+11$ to $+60\,\%$ in absolute intensity for four neutrals ({cite:t}`em-Yang2017`). The default is $1$ nonetheless (see the box).
- **`ir_scale`** multiplies every coefficient. It is a rate sensitivity, not a model of anharmonic emission: in a closed cascade the radiated energy is fixed by the deposit, so the factor changes the temperature history and the competition with losses and RF, not the energy radiated. Harmonic cooling rates agree with storage-ring data within a factor $\sim 2$ ({cite:t}`em-Stockett2023`, {cite:t}`em-Stockett2025`); the anharmonic enhancement is positive and not quantified.
- **`nir_ions`** sets the ions' absorption below $1.8\,\mathrm{eV}$, which heats them and so enters their IR.

::::{table} The C–H stretch scales and their effect on the Orion Bar $3.3/(11.0+11.2)$ ratio (provisional).
:name: tbl-em-stretch

| `stretch_scale` | Value | Source | Model $3.3/(11.0+11.2)$ over observed |
|---|---:|---|---|
| $1$ (default) | $1$ | PAHdb v4.00 as released | $0.70$ (`sourced_tdep`); $0.56\text{–}0.80$ across conventions |
| gas | $10^{-0.17} = 0.68$ | median of $\log_{10}[1/(1+x)]$ for four neutrals, $x = +45, +11, +54, +60\,\%$ ({cite:t}`em-Yang2017`) | $0.5\text{–}0.6$ |
| matrix | $10^{-0.29} = 0.51$ | median stretch/out-of-plane ratio of 35 matrix-isolation neutrals | $0.5\text{–}0.6$ |
::::

:::{admonition} CALIMA modelling choice: `stretch_scale = 1`, with the deficit left open
:class: calima-choice

The model already falls short of the observed $3.3\,\mu\mathrm{m}$ strength at scale $1$, and the gas-phase and matrix scales make the deficit worse (for a $2\text{–}4\,\%$ lower fit residual). The literature scales rest on a doubtful assumption: {cite:t}`em-Yang2017` compare absolute stretch intensities, so $-0.17$ dex holds only if the out-of-plane intensities are right in absolute terms, which no source tests. The matrix ratio should not be applied to gas-phase emission, as matrix and gas ratios disagree ({cite:t}`em-Lemmens2023`). CALIMA therefore keeps the PAHdb values, and keeps both scales as brackets.
:::

:::{admonition} Open question: the $3.3\,\mu\mathrm{m}$ deficit
:class: calima-open

The model's $3.3/(11.0+11.2)$ falls short of the Orion Bar's by a factor $\sim 0.7$ in the current fits, while every laboratory comparison says the stretch is, if anything, too strong. Gas-phase intensities of stretch and out-of-plane bands at PAHdb v4.00's level of theory would test it; the fits are being redone, so the number is provisional. See {doc}`open-questions`.
:::

### Near-infrared absorption of ions

Ions absorb below $1.8\,\mathrm{eV}$ in electronic bands, and each photon heats the ion by that energy. The Octopus library ({doc}`octopus-library`) puts the oscillator strength of the strongest ($1.65\text{–}1.69\,\mathrm{eV}$) transitions of coronene cations at $0.055$ and $0.023$, in line with the TD-DFT of {cite:t}`em-Hirata2003`, but the matrix measurements ({cite:t}`em-Mattioda2005a`, {cite:t}`em-Ehrenfreund1992`) put the whole $1.12\text{–}1.80\,\mathrm{eV}$ complex at $\sim 10^{-2}$. {numref}`tbl-em-nir` compares them.

::::{table} Integrated oscillator strength $f$ per ion over $1.12\text{–}1.80\,\mathrm{eV}$.
:name: tbl-em-nir

| Ion | Measured (best-supported, range) | Mattioda et al. (lowest transitions only) | `octopus` (default) | `dl07` | TD-DFT |
|---|---|---|---|---|---|
| $\mathrm{C_{24}H_{12}^+}$ | $1\times 10^{-2}$ ($6\times 10^{-3}\text{–}3\times 10^{-2}$) | $6.1\times 10^{-3}$ | $6.1\times 10^{-2}$ | $1.2\times 10^{-2}$ | $0.086$ |
| $\mathrm{C_{16}H_{10}^+}$ | $8\times 10^{-3}$ ($4\times 10^{-3}\text{–}1.5\times 10^{-2}$) | $3.8\times 10^{-3}$ | $1.4\times 10^{-2}$ | $8.2\times 10^{-3}$ | $0.015$ |
::::

No gas-phase absolute measurement exists for either ion; the matrix values are lower limits by construction (the ion count is an upper limit), by a few at most for coronene, where an independent gas-phase cross section at $457\,\mathrm{nm}$ agrees within $1.5\times$. Ions with $N_{\rm C} = 34\text{–}50$ are measured over $0.5\text{–}1.8\,\mathrm{eV}$ and lie between the two laws.

:::{admonition} CALIMA modelling choice: Octopus near-infrared absorption stays the default, with two brackets
:class: calima-choice

For coronene cations `octopus` is $2\text{–}10\times$ above the measured range and `dl07` ({cite:t}`em-DraineLi2007`'s Mattioda-based Drude law) inside it; for pyrene cations `octopus` is at the top of the range. For $N_{\rm C} \ge 34$ `dl07` falls below the measurements and `octopus` above them, so neither law fits every size. CALIMA keeps `octopus`, which is consistent with the UV model, and offers `"dl07"` and `"cut_1p1"` (no ion absorption below $1.12\,\mathrm{eV}$) as brackets. Switching to `"dl07"` lowers the power an ion absorbs by $10\text{–}25\,\%$ (for $\mathrm{C_{24}^+}$ and $\mathrm{C_{54}^+}$ in the diffuse and translucent cells) and raises $6.2/11.2$ by $12\text{–}29\,\%$; `"cut_1p1"` lowers it by $1.5\text{–}10\,\%$. The brackets act only on ions; neutrals are unchanged.
:::

:::{admonition} Open question: near-infrared absorption of ions
:class: calima-open

Nothing measures the absorption of PAH cations below $1.1\,\mathrm{eV}$ for $N_{\rm C} \le 24$, and nothing in the gas phase anywhere in this range for coronene or pyrene cations. A size-resolved law anchored to measurements is not yet built. See {doc}`open-questions`.
:::

## From states to a population spectrum

A molecule in a cell is a mixture of charge states, hydrogenation states and the deposits it receives. The IR power per molecule is the sum of the emission of each, weighted by how often it occurs:

$$
P_s(\tilde\nu) = G_0\sum_{Z,k} W_{s,Z,k}\,S_{Z,k}(\tilde\nu)
+ \sum_{\rm dep} r_{\rm dep}\,S_{\rm dep}(\tilde\nu),
$$ (eq-em-spectrum)

where $S_{Z,k}$ is the IR power per $\mathrm{cm^{-1}}$ of the single-photon cascades of the state at $G_0 = 1$ (the *basis* of the state), added linearly in $G_0$; $S_{\rm dep}$ is the spectrum of one deposit that is not a photon of the field (an electron capture, charge transfer, a cosmic-ray or hot-gas passage, the Auger excitation after a K-shell ionisation) and $r_{\rm dep}$ its rate. Only the weights differ between the two hydrogenation chains:

- **Charge-averaged chain (default):** $W_{s,Z,0} = f(Z)\,f(N_{\rm H,0})$ for the intact molecule, and $W_{s,Z,k} = f_{\rm deh}(Z)\,f(N_{\rm H,0} - k)$ for the three levels below it ({eq}`eq-hy-eweights` in {doc}`hydrogenation`). Super-hydrogenation does not exist on this chain.
- **Joint chain:** $W_{s,Z,k} = F(Z, N_{\rm H,0} - k)$, the joint steady state, with the super-hydrogenated states folded into $k = 0$ (`superh_emission = "parent"`).

States below the ladder ($N_{\rm H} < N_{\rm H,0} - 3$) absorb starlight but emit nothing by default.

### The joint chain emits every state at its own threshold

Under `hydrogen_chain = "joint"` the thresholds of each hydrogenation state are shifted by $d(N_{\rm H}, Z)$ from the intact parent's ({doc}`hydrogenation`, default `threshold_shifts = "dft_ladder"`): for $\mathrm{C_{24}H_{12}}$ at $Z = 0$, from $+0.2\,\mathrm{eV}$ for the states just below the ladder to $-1.45\,\mathrm{eV}$ for the super-hydrogenated ones. A state with its own threshold ionises a different share of the photons it absorbs, so its heating differs. CALIMA therefore builds the emission basis of every member at its own threshold:

$$
\mathrm{IP}_{Z,N_{\rm H}} = \mathrm{IP}_Z + d(N_{\rm H}, Z),
$$ (eq-em-joint-threshold)

with the ionisation yield moved rigidly by $d$, the recombination energy of a capture into the state at $\mathrm{IP}_{Z,N_{\rm H}}$, and (for anions) the electron affinity shifted accordingly. The sinks, products and temperature shares of each member are those of its own basis. Super-hydrogenated states with $d \ne 0$ leave the parent's share and emit their own basis, so the energy books close: the energy that would otherwise be left unbooked because the intact basis was used at a shifted threshold is zero, and the closure is $\lesssim 10^{-10}$ of the absorbed power in every test cell (that unbooked energy was $5.6\text{–}6.4\,\%$ for $\mathrm{C_{24}H_{12}}$ when the shifts acted only in the chain). The charge-averaged chain never calls this machinery and is unchanged bit for bit.

:::{admonition} CALIMA modelling choice: exact shifted bases, at a cost
:class: calima-choice

The alternative was to keep the intact basis and add a correction deposit for the energy that the two yields split differently. That would be cheaper, but it cannot give each member its own sinks, products and temperature shares. The exact shifted bases cost, for $\mathrm{C_{24}H_{12}}$ and $\mathrm{C_{54}H_{18}}$ in the NGC 7023 cell (joint chain, default products), **$3.8\times$ the time and $9.7\times$ the disk** of the same chain without shifts. For the whole PAHdb v4.00 library the number of bases grows $\sim 7.75\times$ (about $147\,000$ shifted against $21\,800$ intact), so expect $\sim 4\text{–}8\times$ in time and $\sim 8\text{–}10\times$ in disk. The joint chain is an opt-in for small libraries; the default builds none of the shifted bases.
:::

### States below the ladder and super-hydrogenated states

:::{admonition} Open question: emission of deeply dehydrogenated states
:class: calima-open

`Population(deep_emission=True)` emits the states $1 \le N_{\rm H} < N_{\rm H,0} - 3$ on their stripped modes (the C–H modes of the missing hydrogens removed) and the bare skeleton on bare-carbon modes (19 PAHdb skeletons; otherwise a size law). It is opt-in because the result is not credible yet: where $\mathrm{C_{24}H_{12}}$ sits below its ladder it is $87\text{–}100\,\%$ bare skeleton, and the bare C$_{24}$ modes put most of the power in a $6.7\,\mu\mathrm{m}$ band ({numref}`fig-em-hydrogenation`a), so $6.2/11.2$ reaches $9\text{–}32$, far outside any observed ratio. The states are also sink-free (an upper bound on their IR). Computed vibrational modes along the dehydrogenation ladder would settle it. By default these states are booked as non-emitting ({numref}`fig-em-budget`). See {doc}`open-questions`.
:::

Super-hydrogenated states (joint chain) emit on the parent's modes by default, which preserves the total power but not the split between the aromatic ($3.3\,\mu\mathrm{m}$) and aliphatic ($3.4\,\mu\mathrm{m}$) stretches. The opt-in `superh_emission = "ch_split"` gives a state with $j$ extra hydrogens its own cascade on the parent's modes with the aromatic stretches' coefficients scaled by $(N_{\rm H,0} - j)/N_{\rm H,0}$ and $2j$ aliphatic stretches spread over $2850\text{–}2950\,\mathrm{cm^{-1}}$, each with $r_Z$ times the parent's mean aromatic intensity per bond:

$$
A_{\rm ar} \to A_{\rm ar}\,\frac{N_{\rm H,0} - j}{N_{\rm H,0}}, \qquad
\frac{I_{\rm ali}}{I_{\rm ar}}\bigg|_{\rm per\ bond} = r_Z, \qquad
r_{Z \le 0} = 1.98, \quad r_{Z \ge 1} = 7.73,
$$ (eq-em-superh)

the means of the per-molecule ratios of {cite:t}`em-Yang2020` (Table 9; DFT). The 3 other modes that a C–H bond adds are not modelled.

:::{figure} ../../_static/pah_photophysics/08-emission/hydrogenation.png
:name: fig-em-hydrogenation
:width: 100%
:alt: Left, IR spectrum of C24H12 in a diffuse cell with and without the deep states; right, the 3.3 and 3.4 micron bands of super-hydrogenated coronene under the parent's modes and under ch_split.

(a) Spectrum of $\mathrm{C_{24}H_{12}}$ in the diffuse-ISM cell ($G_0 = 1.7$) with the default ladder alone (flat) and with the deep states (`deep_emission`): the bare skeleton dominates and puts most of the power at $6.7\,\mu\mathrm{m}$. (b) The $3.15\text{–}3.65\,\mu\mathrm{m}$ region of coronene with $N_{\rm H,0} + 2$ and $+4$ hydrogens (neutral and cation) after one $10\,\mathrm{eV}$ photon, under `ch_split` (solid) and the parent's modes (dashed), each normalised to the parent's peak. The aromatic band weakens and an aliphatic band appears at $3.4\text{–}3.5\,\mu\mathrm{m}$, much stronger for cations.
:::

:::{admonition} Open question: the aliphatic to aromatic ratio of super-hydrogenated ions
:class: calima-open

Jet-cooled super-hydrogenated PAHs give a measured aliphatic/aromatic C–H stretch strength of $1.57\text{–}1.58$ per bond for neutrals ({cite:t}`em-Maltseva2018`), against $1.98$ in the DFT of {cite:t}`em-Yang2020`; no cation has been measured, so $7.73$ is purely computed. Per-molecule ratios spread by $2\text{–}5\times$, and no spectra of super-hydrogenated coronene or ovalene exist. The PAHdb records of super-hydrogenated molecules give their extra H the aromatic loss energies, a mapping onto the parent's states is missing, and the GSD PAH kernels still give the super-hydrogenated states the parent's power. See {doc}`open-questions`.
:::

## The energy budget

`Population.energy_budget` books, per molecule and cell, where the energy goes. In are the photons absorbed ($A$), the kinetic energy of captured electrons ($K_{\rm cap}$) and the deposits that are not photons ($H_{\rm in}$: charge transfer of thermal ions, cosmic-ray and hot-gas passages). Out are:

$$
A + K_{\rm cap} + H_{\rm in} = E_{\rm IR} + E_{\rm RF} + E_{\rm loss} + E_{\rm pe}
+ E_{\rm floor} + E_{\rm non} + E_{\rm ion},
$$ (eq-em-budget)

with $E_{\rm IR}$ the IR of the bases, deposits and (if enabled) deep states, $E_{\rm RF}$ the RF, $E_{\rm loss}$ the bond energy and KER of the losses, $E_{\rm pe}$ the photoelectrons' kinetic energy, $E_{\rm floor}$ the energy stuck in bins that cannot emit, $E_{\rm non}$ what the states that no member emits absorb, and $E_{\rm ion}$ the ionisation energy stored in the charge, less what captures, charge transfer and mutual neutralisation release (negative where they release more than the photoionisations store). Each is a share of the input. The residual closes to $\le 5\times 10^{-8}$ of $A$ on the default chain and to $\le 10^{-10}$ on the joint chain in the four test cells.

:::{figure} ../../_static/pah_photophysics/08-emission/budget.png
:name: fig-em-budget
:width: 100%
:alt: Stacked bars of the shares of the absorbed energy that leave as IR, photoelectrons, losses and other terms for C24H12 and C54H18 in four cells and four model variants.

Where the energy of $\mathrm{C_{24}H_{12}}$ (top) and $\mathrm{C_{54}H_{18}}$ (bottom) goes, as a share of the input, in four cells (diffuse ISM, NGC 7023 PDR, translucent gas, a transition cell at $G_0 = 2\times 10^3$) and four variants: `cold` and `sequential` products, `sequential` with the deep states (`deep`), and the joint chain with shifted thresholds (`joint`). Hatched bars below zero are the signed stored-ionisation term. Every bar sums to $1$ (black ticks).
:::

::::{table} Where the energy goes (default products, `sequential`; shares of the input). "Non-emitting" is energy absorbed by states that no member emits (the states below the ladder, by default).
:name: tbl-em-budget

| Cell | Molecule | IR | Photoelectrons | Loss sinks | Non-emitting | Stored ionisation |
|---|---|---:|---:|---:|---:|---:|
| Diffuse ISM ($G_0$ 1.7) | $\mathrm{C_{24}H_{12}}$ | $0$ | $0.025$ | $0$ | $0.975$ | $-0.001$ |
| | $\mathrm{C_{54}H_{18}}$ | $0.962$ | $0.038$ | $0$ | $0$ | $-0.001$ |
| NGC 7023 PDR | $\mathrm{C_{24}H_{12}}$ | $0$ | $0.024$ | $0$ | $0.976$ | $-0.0001$ |
| | $\mathrm{C_{54}H_{18}}$ | $0.958$ | $0.042$ | $0$ | $0$ | $-0.0001$ |
| Translucent | $\mathrm{C_{24}H_{12}}$ | $1.001$ | $0.010$ | $0.022$ | $0$ | $-0.035$ |
| | $\mathrm{C_{54}H_{18}}$ | $1.009$ | $0.018$ | $0$ | $0$ | $-0.027$ |
| Transition ($G_0$ $2\times 10^3$) | $\mathrm{C_{24}H_{12}}$ | $0$ | $0.028$ | $0$ | $0.972$ | $0$ |
| | $\mathrm{C_{54}H_{18}}$ | $0.632$ | $0.053$ | $0$ | $0.314$ | $0$ |
::::

Three things stand out. First, $\mathrm{C_{54}H_{18}}$ in photon-dominated gas returns $\sim 96\,\%$ of the input as IR and $\sim 4\,\%$ to photoelectrons, with no losses (its single-photon dissociation probability is below $10^{-5}$). Second, $\mathrm{C_{24}H_{12}}$ is, in every cell with a strong field, almost fully dehydrogenated: $97\text{–}98\,\%$ of its absorbed power lands in states below the ladder that the default does not let emit, and `deep_emission` moves it to IR ($0.94$ of the input in the diffuse cell), with the caveats above. Third, the translucent cell is where losses matter: $\mathrm{C_{24}H_{12}}$ books $2.2\,\%$ as sinks, and the stored-ionisation term is negative ($-3\,\%$) because charge transfer and mutual neutralisation release more energy in the molecule than the photoionisations store. Recurrent fluorescence is zero here because `Population` loads no RF levels by default. The multiphoton term, the loss energy of multiphoton events outside the single-photon bases, is $-5\times 10^{-4}$ of $A$ with sequential products (it is $0.049$ with sink-free `"cold"` bases).

## Observables: band fluxes and ratios

`Population.band_fluxes` integrates the weighted spectrum {eq}`eq-em-spectrum` over band windows,

$$
F_b = \int_{\tilde\nu_b^{\rm lo}}^{\tilde\nu_b^{\rm hi}} P_s(\tilde\nu)\,d\tilde\nu,
\qquad
R_X = \frac{F_X}{F_{11.0} + F_{11.2}},
$$ (eq-em-ratio)

where $F_b$ is the power in window $b$ and $R_X$ is the ratio of band $X$ to the sum of the $11.0$ and $11.2\,\mu\mathrm{m}$ windows. Windows are an input (`windows_um`); a band can take off a linear baseline across its window (`local`), as an observer does. {numref}`tbl-em-windows` gives the windows of the comparisons with the Orion Bar.

::::{table} Band windows used for the comparisons with PDRs4All spectra, and those of two published studies.
:name: tbl-em-windows

| Band | CALIMA window ($\mu\mathrm{m}$) | {cite:t}`em-Maragkoudakis2020` | {cite:t}`em-Khan2026` Table B.1 |
|---|---|---|---|
| $3.3$ (aromatic) | $3.20\text{–}3.36$ | $3.1\text{–}3.5$ | |
| $3.4$ (aliphatic) | $3.36\text{–}3.48$ | | |
| $6.2$ | $6.0\text{–}6.6$ | $6.1\text{–}6.8$ | $6.0\text{–}6.6$ |
| $7.7$ | $7.05\text{–}8.15$ | $7.0\text{–}8.2$ | $7.05\text{–}8.15$ |
| $11.0$ | $10.9\text{–}11.1$ | one window $10.5\text{–}11.6$ for $11.0 + 11.2$ | $10.9\text{–}11.1$ |
| $11.2$ | $11.1\text{–}11.8$ | | $11.1\text{–}11.8$ |
::::

:::{figure} ../../_static/pah_photophysics/08-emission/ratios.png
:name: fig-em-ratios
:width: 100%
:alt: Band ratios 6.2, 7.7 and 3.3 over 11.0 plus 11.2, and 11.0 over 11.2, against charge for C24H12 and C54H18 under four band conventions and three stretch scales.

Band ratios against charge $Z$ for $\mathrm{C_{24}H_{12}}$ (top) and $\mathrm{C_{54}H_{18}}$ (bottom) in the diffuse-ISM cell, under the four band conventions (colours) and three stretch scales (solid: $1$; dashed: gas; dotted: matrix). From the left: $6.2/(11.0+11.2)$, $7.7/(11.0+11.2)$, $3.3/(11.0+11.2)$ and $11.0/11.2$.
:::

{numref}`fig-em-ratios` shows which ratios the choice of convention can move.

- **The ratios to $11.0 + 11.2$ are mostly robust.** $6.2$ and $7.7$ over $(11.0 + 11.2)$ change little between conventions for each charge state, except where `legacy` differs from the rest for the highly charged $\mathrm{C_{54}H_{18}}$ and `pahdb400` for the $\mathrm{C_{24}H_{12}}$ dication. This is why {cite:t}`em-Maragkoudakis2020` sum the two bands in one window: positions of the neutral and cation out-of-plane bands move between molecules, and the sum does not care. {cite:t}`em-Andrews2015` find class fractions change by less than $10\,\%$ between profile and width choices, and {cite:t}`em-ShannonBoersma2019` that a Lorentzian against a Gaussian matters little except through a broad continuum component in the Lorentzian case. The $6.2$ strength per carbon of cations is $\sim 8\times$ that of neutrals, but the $11.2$ per hydrogen is equal ({cite:t}`em-DraineLi2007`, Table 1), which is what makes $6.2/11.2$ a charge diagnostic.
- **The stretch scale moves only $3.3/(11.0+11.2)$**, by its own factor (dashed and dotted lines).
- **$11.0/11.2$ is fragile.** It depends on the red edge of the $11.0$ window and on the wings of the lines: under `pahdb400`, which has almost none, it falls to $10^{-9}$ for neutral coronene and reaches $\sim 600$ for the $\mathrm{C_{54}H_{18}}$ dication, far from the other conventions. Observationally, the ratio follows the $11.207$ against $11.25\,\mu\mathrm{m}$ profile class ({cite:t}`em-Chown2024`) and may carry nitrogen-substituted or cluster emission ({cite:t}`em-Khan2026`). Use the sums, and treat $11.0/11.2$ as a test of the convention.

:::{admonition} Open question: the $11.0/11.2$ ratio
:class: calima-open

Under every convention the model's $11.0/11.2$ is $4\text{–}15\times$ the Orion Bar's (provisional). No paper quantifies how much this ratio moves between conventions, and the observed $11.2$ band has two components ($11.207$ and $11.25\,\mu\mathrm{m}$) that straddle the $11.1\,\mu\mathrm{m}$ window edge. Whether a second carrier belongs in the model is a question for the observations. See {doc}`open-questions`.
:::

## Fitting observed spectra

`pycalima.pahchem.spectral_fit` fits an observed spectrum with model spectra of a population and a smooth continuum together,

$$
I(\tilde\nu) = \sum_s w_s\,P_s(\tilde\nu;\ \text{conditions}) + \sum_k c_k\,B_k(\tilde\nu), \qquad w_s \ge 0,\ c_k \ge 0,
$$ (eq-em-fit)

by one non-negative least squares. $P_s$ is the spectrum of molecule $s$ at stated conditions (from {eq}`eq-em-spectrum`, under any band convention) and $B_k$ are cubic B-splines in wavelength with knots no closer than $1.5\,\mu\mathrm{m}$, set separately in the fitted segments ($3.1\text{–}3.65$ and $5\text{–}15\,\mu\mathrm{m}$). Data are binned to a uniform wavenumber grid ($2.5\,\mathrm{cm^{-1}}$), and gas lines and instrument artefacts are masked. The reason to fit the continuum with the PAH spectrum is that a spline through fixed anchors, as observers draw, removes part of the model's own wings as well, so band ratios over such a continuum cannot be compared with model bands. Band fluxes of the fitted PAH component are derived quantities.

The limits are those of any decomposition. The weights are degenerate: single molecules can replace one another, and results are reported as classes ({cite:t}`em-Andrews2015`). The continuum recipe (knot spacing) is a systematic. The fit carries no parameter uncertainty (no Monte Carlo or leave-top-out test), the PAH-only model has no cluster or very-small-grain component for the $11.25\,\mu\mathrm{m}$ emission, and the optional `BandShape` profile is fit-only (one global shift and width per class, no temperature dependence). On the joint chain the fit scripts do not yet include the spectra of super-hydrogenated states. Fitting is being redesigned, so no fit result on this page should be read as settled.

:::{admonition} Open question: Orion Bar comparison (provisional)
:class: calima-open

With the PDRs4All Orion Bar templates ({cite:t}`em-Chown2024`, {cite:t}`em-Peeters2024`), the current fits put the atomic-PDR $11.2\,\mu\mathrm{m}$ peak of the default convention within $0.02\,\mu\mathrm{m}$ of the observed one, give $3.3/(11.0+11.2)$ at $\sim 0.7$ of the observed, and $11.0/11.2$ high by the factor quoted above. These numbers come from fits that are being redone and may move; the comparison is a check on the conventions, not a calibration of the model. See {doc}`open-questions`.
:::

## Validation

- **Energy closure.** The books of every deposit, state and cell close ({eq}`eq-em-deposit`, {eq}`eq-em-budget`) to round-off for the deposits and to $5\times 10^{-8}$ (default chain) and $10^{-10}$ (joint chain, with its shifted thresholds) of the absorbed power in the four test cells ({numref}`fig-em-budget`); bases and deposits are checked for both `loss_products`. The default chain's budget and band fluxes were checked bitwise against the model before the joint chain's shifted bases were added.
- **Band positions against the laboratory.** The ovalene solo out-of-plane band is $-7\,\mathrm{cm^{-1}}$ at $820\,\mathrm{K}$, as measured ({cite:t}`em-Joblin1994`; slope $-0.0095$ against $-0.0114$ of {cite:t}`em-CandianSarre2015`, $17\,\%$ low); the coronene $6.2\,\mu\mathrm{m}$ slope is $-0.040$ against $-0.038$ at high temperature ({numref}`fig-em-positions`).
- **Profile normalisation.** The window matrix of each convention sums to one over an infinite window ($\ge 0.995$ for `legacy`, whose Lorentzian wings reach beyond the windows; $\ge 0.996$ for the others at $\ge 500\,\mathrm{cm^{-1}}$), and `pahdb400` equals the Gaussian profile of the fit layer.
- **Super-hydrogenated emission.** Under `ch_split` the per-bond aliphatic/aromatic intensity equals $r_Z$ to $10^{-12}$; against measurement, the neutral value is bracketed by $1.58\text{–}1.98$.
- **Near-infrared absorption.** The `dl07` and `cut_1p1` brackets are bitwise the default above $1.8$ and $1.12\,\mathrm{eV}$, and equal on neutrals; the default is $2\text{–}10\times$ above the matrix measurements for coronene cations ({numref}`tbl-em-nir`).
- **The $11.2\,\mu\mathrm{m}$ band against the Orion Bar** and the ratios of {numref}`fig-em-ratios` are provisional; see the fitting section.

## Open questions

The open items of this page are collected in {doc}`open-questions`: the band conventions and their size dependence, the $3.3\,\mu\mathrm{m}$ deficit, the $11.0/11.2$ ratio, the emission of deeply dehydrogenated states, the aliphatic strengths of super-hydrogenated ions, near-infrared absorption of ions, recurrent fluorescence beyond $N_{\rm C} = 16$, and the KER of losses near threshold.

## References

```{bibliography}
:filter: docname in docnames
:style: plain
:keyprefix: em-
:labelprefix: em-
```
