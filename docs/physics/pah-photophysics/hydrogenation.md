(pah-photophysics-hydrogenation)=
# Hydrogenation and H/H₂ loss

The unimolecular loss of H and $\mathrm{H_2}$, the gas-phase addition and abstraction of hydrogen on dehydrogenated, intact, and super-hydrogenated PAHs, the resulting hydrogenation distribution $f(N_{\rm H})$ or joint state distribution $f(Z, N_{\rm H})$, quantitative comparisons with published PDR models, and CALIMA's tiered equilibrium vs. time-dependent strategy.

## What sets a PAH's hydrogenation

A PAH molecule illuminated by far-ultraviolet (FUV) photons converts absorbed photon energy into vibrational excitation ({doc}`molecules-cascade`). Before cooling completely by infrared emission, a hot molecule can eject an atomic hydrogen ($\mathrm{H}$), a molecular hydrogen ($\mathrm{H_2}$), or—from hot multiply charged cations—a proton ({doc}`destruction`). Simultaneously, gas-phase $\mathrm{H}$ atoms add back onto dehydrogenated edge sites (restoring aromatic $\mathrm{C\text{--}H}$ bonds) and onto already-intact PAHs (forming aliphatic $\mathrm{CH_2}$ super-hydrogenated groups over small activation barriers). In super-hydrogenated molecules, incoming gas-phase $\mathrm{H}$ atoms can also abstract an extra H to form $\mathrm{H_2}$ via Eley–Rideal reactions.

The steady-state competition between unimolecular dissociation and collisional addition establishes each molecule's hydrogen-count distribution $f(N_{\rm H})$. This distribution governs the aromatic-to-aliphatic band structure of the IR spectrum (dehydrogenated PAHs lose $\mathrm{C\text{--}H}$ modes while extra H atoms create $3.4\,\mu\mathrm{m}$ $\mathrm{CH_2}$ stretches; {doc}`emission`), the photolytic and Eley–Rideal $\mathrm{H_2}$ production rates, the net atomic hydrogen sink from the gas, and—through $N_{\rm H}$-dependent carbon-loss barriers—the survival of the carbon skeleton ({doc}`destruction`).

CALIMA provides two hydrogenation solvers selected by `Params.hydrogen_chain`, summarised in {numref}`tbl-hy-solvers`. The gas conditions ($G_0$, spectral shape, neutral atomic hydrogen density $n({\rm H})$, free-electron density $n_e$, gas temperature $T$, and optional ions) are passed via `Environment`.

:::{table} Architecture of CALIMA's two PAH hydrogenation solvers in `pycalima.pahchem.population`.
:name: tbl-hy-solvers

| Feature | Default (`"charge_averaged"`, 1D) | Opt-in (`"joint"`, 2D) |
|---|---|---|
| State space per molecule | $N_{\rm H} \in \{0, \dots, N_{\rm H,0}\}$ ($Z$ decoupled) | $(Z, N_{\rm H})$ with $N_{\rm H} \in \{0, \dots, N_{\rm H,0} + K\}$ (default $K = 4$) |
| Charge coupling | Two 1D solves: intact $f(Z)$ and dehydrogenated $f_{\rm deh}(Z)$ (with associative detachment) | Exact coupled 2D steady state via banded Grassmann–Taksar–Heyman (GTH) elimination |
| $N_{\rm H}$-dependent thresholds | Fixed at intact molecule's IP/EA | `threshold_shifts = "dft_ladder"` (B3LYP $\Delta$SCF scaling laws) |
| Super-hydrogenated states | None (capped at $N_{\rm H,0}$) | Included ($N_{\rm H} > N_{\rm H,0}$): addition barriers, ER $\mathrm{H_2}$, lower-$E_0$ loss |
| Sequential multi-H losses | Default (`loss_products = "sequential"`, since clean-up topic 8; `"cold"` the alternative) | Default too (`"sequential"`, as the charge-averaged chain; multi-H photo-loss of the super-hydrogenated states under `superh_chemistry = "deep"`) |
| `gas_rates` / IR emission | Full IR spectral synthesis + `gas_rates` on $f_{\rm mix}(Z)$ | `hydrogenation_summary`, `joint_fractions`, `emission_weights`; `gas_rates` raises |
| Primary role | Galaxy-scale hydrodynamical coupling and rapid multi-molecule sweeps | Detailed PDR fronts, shielded clouds, and $3.4/3.3\,\mu\mathrm{m}$ diagnostics |

:::

:::{admonition} CALIMA modelling choice: Why `"charge_averaged"` is default and `"joint"` (super-H) is opt-in
:class: calima-choice

When super-hydrogenation is disabled ($K = 0$), threshold shifts are off (`threshold_shifts = "none"`), and anions take associative detachment without spurious neutral-rate capture (`anion_h_addition = "none"`), the 2D `"joint"` solver agrees with the default 1D `"charge_averaged"` chain to $|\Delta f(N_{\rm H,0})| \le 2\times 10^{-4}$ across benchmark ISM cells (and to $\le 1.4\times 10^{-14}$ in $\ln f$ against 200-digit `mpmath` reference solves). Keeping `"charge_averaged"` as default avoids three poorly constrained ingredients on production runs while keeping computational cost modest:

1. **Large shielded-gas uncertainties in super-hydrogenation:** Super-H loss entropies vary by $\times 65$ across literature choices ($\Delta S^\ddagger = 55.6$ vs. $20.9\,\mathrm{J\,K^{-1}\,mol^{-1}}$), extra-H binding energies span $1.4\text{–}3.6\,\mathrm{eV}$, and anion H-addition rates above $N_{\rm H,0}$ are completely unmeasured (moving shielded-gas super-H shares from $0.03$ to $0.85$ for $\mathrm{C_{54}H_{18}}$).
2. **Tight observational bounds in UIE-emitting gas:** Analysis of the $3.4/3.3\,\mu\mathrm{m}$ band ratio by {cite:t}`hy-Yang2020` and JWST/PDRs4All observations ({cite:t}`hy-Peeters2024`, {cite:t}`hy-Schroetter2024`) restrict aliphatic CH additions in IR-emitting gas to $\lesssim 2\%$ of carbon atoms ($\langle N_{\rm H}\rangle / N_{\rm H,0} - 1 \lesssim 0.04\text{–}0.09$), which default `"joint"` predicts only weakly ($+0.006\text{–}0.009$ in NGC 7023).
3. **Missing coupled emission bases and memory/runtime cost:** Because super-hydrogenated molecules in CALIMA emit with their parent's normal-mode spectrum (preserving total IR power rather than the $3.3$ vs. $3.4\,\mu\mathrm{m}$ band partition) and because `"joint"` builds full 2D $(Z, N_{\rm H})$ transition matrices, `"charge_averaged"` remains the safer, calibrated default for general ISM applications while `"joint"` provides full 2D $(Z, N_{\rm H})$ microphysics when studying $3.4\,\mu\mathrm{m}$ bands, Eley–Rideal $\mathrm{H_2}$ formation, or $N_{\rm H}$-dependent thresholds.

:::

## Unimolecular H and H₂ loss

### RRKM rate formulation and channels

CALIMA computes every unimolecular dissociation rate coefficient $k_c(E)$ ($\mathrm{s^{-1}}$) on an explicit vibrational internal-energy grid $E$ ({doc}`molecules-cascade`) using Rice–Ramsperger–Kassel–Marcus (RRKM) theory in `pycalima.pahchem.rates.rrkm`:

$$
k_c(E) = g_{\rm rxn}\,\frac{N^\ddagger_c(E - E_0)}{h\,\rho(E)} \qquad [\mathrm{s^{-1}}],
$$ (eq-hy-rrkm)

where $g_{\rm rxn}$ is the dimensionless reaction-path degeneracy (number of symmetry-equivalent reactive pathways), $h$ is Planck's constant ($\mathrm{eV\,s}$), $\rho(E)$ is the reactant's Beyer–Swinehart harmonic vibrational density of states ($\mathrm{eV^{-1}}$; evaluated internally in wavenumber units via $k_c = g_{\rm rxn}\,c_{\rm light}\,N^\ddagger_c / \tilde\rho$ with $c_{\rm light}$ in $\mathrm{cm\,s^{-1}}$ and $\tilde\rho$ in $(\mathrm{cm^{-1}})^{-1}$), and $N^\ddagger_c(E - E_0)$ is the dimensionless transition-state sum of states at excess energy above the zero-point-corrected barrier $E_0$ ($\mathrm{eV}$). Following the imaging photoelectron–photoion coincidence (iPEPICO) fitting convention of {cite:t}`hy-West2018` (`rates.transition_state_for_entropy`), CALIMA constructs the transition state by deleting the reaction coordinate ($\mathrm{C\text{--}H}$ stretch at $3050\,\mathrm{cm^{-1}}$) from the reactant's normal modes and uniformly scaling the five lowest remaining frequencies so that the harmonic vibrational activation entropy $\Delta S^\ddagger = S^\ddagger - S$ at $1000\,\mathrm{K}$ matches the fitted value. When $\rho(E)$ overflows IEEE float64 at high internal energy, CALIMA uses an exponential Beyer–Swinehart tilt $\beta$ that cancels identically between numerator and denominator ({eq}`eq-mc-bs-tilt` in {doc}`molecules-cascade`).

:::{admonition} Extra: RRKM theory vs. inverse-Laplace, effective-temperature, and classical RRK forms
:class: calima-extra

Microcanonical statistical unimolecular dissociation assumes fast intramolecular vibrational energy redistribution (IVR, typically $\sim 10^{12}\text{–}10^{13}\,\mathrm{s^{-1}}$) prior to bond cleavage. {eq}`eq-hy-rrkm` is the exact microcanonical transition-state result for harmonic oscillators, whose Laplace-transformed canonical thermal average reduces in the rigid-rotor harmonic limit to the transition-state expression $\langle k(T)\rangle_{\rm can} \approx (g_{\rm rxn} k_{\rm B} T / h) \exp(\Delta S^\ddagger / R_{\rm gas}) \exp(-E_0 / k_{\rm B} T)$ (within $< 0.3\%$ due to small thermal vibrational-enthalpy differences). Three simplified approximations appear widely in the astrophysical PAH literature and are implemented alongside `rates.rrkm` in `pycalima.pahchem.rates` for benchmarking:

- **Inverse-Laplace Arrhenius** (`rates.inverse_laplace_arrhenius`, used by {cite:t}`hy-Leger1989` and {cite:t}`hy-Montillaud2013`): Replaces $N^\ddagger(E - E_0)$ by inverting a single $T$-independent Arrhenius pre-exponential $A_{\rm IL}$: $k_{\rm IL}(E) = A_{\rm IL}\,\rho(E - E_0)/\rho(E)$ (the exact Laplace inverse of a canonical Arrhenius law with constant pre-factor $A_{\rm IL}$; CALIMA matches $A_{\rm IL} = A_{\rm TST} \equiv g_{\rm rxn}\,e\,(k_{\rm B} T_{\rm ref}/h)\exp(\Delta S^\ddagger/R_{\rm gas})$ at $T_{\rm ref} = 1000\,\mathrm{K}$, giving $2.878\times 10^{15}\,\mathrm{s^{-1}}$ for $\mathrm{C_{24}H_{12}^+}$).
- **Effective-temperature Arrhenius** (`rates.arrhenius_effective_temperature`, {cite:t}`hy-Tielens2005` Eqs. 6.73–6.80; {cite:t}`hy-Andrews2016`; {cite:t}`hy-Murga2020`): Evaluates $k_{T_{\rm eff}}(E) = g_{\rm rxn}\,e\,(k_{\rm B} T_{\rm eff} / h)\exp(\Delta S^\ddagger/R_{\rm gas})\exp(-E_0 / k_{\rm B} T_{\rm eff})$ at $T_{\rm eff} = T_{\rm can}(E)(1 - 0.2 E_0 / E)$ without explicit $\rho(E)$ (`rates.arrhenius_effective_temperature` sets $g_{\rm rxn} = 1$, matching {cite:t}`hy-Andrews2016`, whereas the comparison table displays both $g_{\rm rxn}=1$ and $g_{\rm rxn}=12$). {cite:t}`hy-Tielens2005` explicitly warns of order-of-magnitude errors at low energy.
- **Classical RRK** (`rates.rrk`, {cite:t}`hy-Jochims1994`): $k_{\rm RRK}(E) = A_{\rm RRK}\,(1 - E_0/E)^{N_{\rm vib}-1}$ treats all $N_{\rm vib}$ vibrational oscillators in the high-temperature classical limit $h\nu_s \ll k_{\rm B} T$, severely underpredicting rates when matched to physical $E_0$ (requiring artificially low empirical barriers such as $E_0 = 2.8\,\mathrm{eV}$, $A_{\rm RRK} = 10^{16}\,\mathrm{s^{-1}}$ in {cite:t}`hy-Jochims1994`).

| Energy $E$ ($\mathrm{eV}$) | `rrkm` (default, $\mathrm{s^{-1}}$) | Inverse Laplace (matched $A_{\rm TST}$) | Effective-$T_{\rm eff}$ ($g_{\rm rxn}=12$) | Effective-$T_{\rm eff}$ ($g_{\rm rxn}=1$) | Classical RRK (matched $A_{\rm TST}$) | {cite:t}`hy-Montillaud2013` ($E_0=4.8$) | {cite:t}`hy-Andrews2016` ($E_0=4.6$) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8.0 | $9.53\times 10^{-4}$ | $2.89\times 10^{-3}$ ($3.04\times$) | $2.21\times 10^{-1}$ ($232\times$) | $1.84\times 10^{-2}$ ($19.3\times$) | $2.05\times 10^{-20}$ | $4.95\times 10^{-3}$ | $1.53\times 10^{-1}$ |
| 10.0 | $2.34$ | $5.41$ ($2.31\times$) | $1.15\times 10^{2}$ ($49.1\times$) | $9.57$ ($4.09\times$) | $8.86\times 10^{-11}$ | $3.01\times 10^{1}$ | $1.11\times 10^{2}$ |
| 12.0 | $4.17\times 10^{2}$ | $8.00\times 10^{2}$ ($1.92\times$) | $9.26\times 10^{3}$ ($22.2\times$) | $7.72\times 10^{2}$ ($1.85\times$) | $2.33\times 10^{-5}$ | $8.82\times 10^{3}$ | $1.12\times 10^{4}$ |
| 13.6 | $9.13\times 10^{3}$ | $1.56\times 10^{4}$ ($1.71\times$) | $1.37\times 10^{5}$ ($15.0\times$) | $1.14\times 10^{4}$ ($1.25\times$) | $1.85\times 10^{-2}$ | $2.51\times 10^{5}$ | $1.90\times 10^{5}$ |
| 16.0 | $3.14\times 10^{5}$ | $4.70\times 10^{5}$ ($1.50\times$) | $3.25\times 10^{6}$ ($10.3\times$) | $2.70\times 10^{5}$ ($0.86\times$) | $2.07\times 10^{1}$ | $1.14\times 10^{7}$ | $5.22\times 10^{6}$ |
| 20.0 | $1.96\times 10^{7}$ | $2.50\times 10^{7}$ ($1.28\times$) | $1.44\times 10^{8}$ ($7.38\times$) | $1.20\times 10^{7}$ ($0.61\times$) | $3.41\times 10^{4}$ | $9.50\times 10^{8}$ | $2.77\times 10^{8}$ |

:::

Which $\mathrm{C\text{--}H}$ bond breaks depends on the parity of hydrogen loss. Removing the first H from a closed-shell aromatic edge breaks a full covalent in-plane $\sigma$-type bond, leaving an open-shell $\sigma$-type radical, whereas removing a second adjacent H pairs the two $\sigma$-type radical electrons at $\sim 1.25\,\mathrm{eV}$ lower energy ({cite:t}`hy-Castellanos2018`, {cite:t}`hy-West2018`). CALIMA therefore defines two parity-selected H-loss channels and one direct $\mathrm{H_2}$-loss channel ({numref}`tbl-hy-channels`).

:::{table} Unimolecular H and $\mathrm{H_2}$ dissociation channels in `pycalima.pahchem.population` (measured on cations, applied to all charges and sizes).
:name: tbl-hy-channels

| Channel | Applied states | $E_0$ ($\mathrm{eV}$) | $\Delta S^\ddagger_{1000\,\mathrm{K}}$ ($\mathrm{J\,K^{-1}\,mol^{-1}}$) | Degeneracy $g_{\rm rxn}$ | Laboratory source and uncertainty |
|---|---|---:|---:|---|---|
| `h_even` | Even number of H lost from parent ($N_{\rm H,0} - N_{\rm H}$ even) | $4.41$ | $12.0$ | $N_{\rm H}$ | {cite:t}`hy-West2018` R20 ($\mathrm{C_{24}H_{12}^+}$): $4.41 \pm 0.83\,\mathrm{eV}$, $12 \pm 44$ |
| `h_odd` | Odd number of H lost from parent (radical step) | $3.16$ | $10.0$ | $1$ | $E_0$: {cite:t}`hy-West2018` second-H $\mathrm{sp^2}$ mean; $\Delta S^\ddagger$: chosen mean of their eight second-H fits ($10.6 \pm 28$) |
| `h2` | Direct $\mathrm{H_2}$ loss ($N_{\rm H,0} - N_{\rm H}$ even and $N_{\rm H} > N_{\rm solo}$) | $4.58$ | $40.0$ | $2$ | {cite:t}`hy-West2018` R15 (perylene$^+$): $4.58 \pm 1.3\,\mathrm{eV}$, $40 \pm 69$ |

:::

For parents with odd $N_{\rm H,0}$ (native $\pi$-type radicals in PAHdb v4.00), parity is counted from the parent so the first loss uses `h_even` ($N_{\rm H,0} - N_{\rm H}$ even), verified against `C27H13`. A "solo" H is an isolated edge $\mathrm{C\text{--}H}$ with no adjacent H on the same hexagon ($N_{\rm solo}$ read per PAHdb molecule); once $N_{\rm H} \le N_{\rm solo}$, adjacent pairs are exhausted and direct $\mathrm{H_2}$ loss ceases. Note also an important unit trap in the literature: {cite:t}`hy-West2018`'s Table 1 reproduces {cite:t}`hy-Ling1995`'s values ($10.7, 12.1, 14.4\,\mathrm{eu} = \mathrm{cal\,K^{-1}\,mol^{-1}}$, corresponding to $44.8, 50.6, 60.3\,\mathrm{J\,K^{-1}\,mol^{-1}}$) without converting from entropy units, whereas {cite:t}`hy-Andrews2016` Table 2 properly multiplies {cite:t}`hy-Ling1995`'s three pyrene$^+$ channels ($10.7, 13.3, -12.7\,\mathrm{eu}$ for first H, second H, and $\mathrm{H_2}$) by $4.184$ to obtain $44.8, 55.6, -53.1\,\mathrm{J\,K^{-1}\,mol^{-1}}$ (and CALIMA converts `c2h2_loss` properly via $12.8 \times 4.184 = 53.6\,\mathrm{J\,K^{-1}\,mol^{-1}}$, {cite:t}`hy-Ling1998`).

:::{admonition} Open question: Charge/size transferability and missing H-roaming $\mathrm{H_2}$ loss
:class: calima-open

Four physical approximations underlie {numref}`tbl-hy-channels`:

1. **Cation-only measurements applied to neutrals, anions, and multiply charged ions:** {cite:t}`hy-West2018`'s iPEPICO data span cations only up to $N_{\rm C} = 24$, establishing a nearly size-independent first-H barrier ($\sim 4.4\,\mathrm{eV}$) from naphthalene to coronene. DFT calculations compute higher cation barriers ($4.86\text{–}5.2\,\mathrm{eV}$; {cite:t}`hy-Holm2011`, {cite:t}`hy-Paris2014`, {cite:t}`hy-Castellanos2018`), with neutrals $0.1\text{–}0.5\,\mathrm{eV}$ below cations ({cite:t}`hy-Paris2014`, {cite:t}`hy-Trinquier2017`) and dication signs disputed. No gas-phase $k(E)$ exists for PAH anions.
2. **Site-by-site degeneracy vs. global $g_{\rm rxn} = N_{\rm H}$:** Against {cite:t}`hy-West2018`'s supporting ESI $k(E)$ curves, $g_{\rm rxn} = N_{\rm H} = 12$ reproduces coronene$^+$ vibrationally ($E_{k=10^4} = 13.65\,\mathrm{eV}$ in CALIMA vs. $13.28\,\mathrm{eV}$ in ESI, where $+0.28\,\mathrm{eV}$ comes from their rounded $E_0 = 4.41$ vs. $4.34\,\mathrm{eV}$ and $+0.10\,\mathrm{eV}$ from PAHdb vs. their B3LYP modes). For larger or non-equivalent molecules, {cite:t}`hy-West2018`'s ESI and {cite:t}`hy-Castellanos2018` assign degeneracies site by site ($g_{\rm rxn} = 2$ for reaction pathway R24, $5$ for pathway R10) and find non-adjacent second-H losses lie $\sim 1\,\mathrm{eV}$ higher.
3. **Uncorrelated `h_odd` parameter scatter:** West et al.'s eight second-H fits span $E_0 = 2.35\text{–}4.40\,\mathrm{eV}$ and $\Delta S^\ddagger = -4$ to $+66\,\mathrm{J\,K^{-1}\,mol^{-1}}$, giving $1000\,\mathrm{K}$ thermal rates spanning $10^{-5}\text{–}20\,\mathrm{s^{-1}}$; CALIMA's $(3.16\,\mathrm{eV}, 10\,\mathrm{J\,K^{-1}\,mol^{-1}})$ lies at $8\times 10^{-3}\,\mathrm{s^{-1}}$.
4. **Omission of H-roaming (isomer-mediated) $\mathrm{H_2}$ loss:** {cite:t}`hy-Castellanos2018` and {cite:t}`hy-Castellanos2018b` demonstrate that direct aromatic $\mathrm{H_2}$ elimination from coronene$^+$ has a $5.42\,\mathrm{eV}$ DFT barrier, whereas H migration to form $\mathrm{CH_2}$ aliphatic intermediates lowers $\mathrm{H_2}$ elimination so strongly that for $N_{\rm C} \ge 32$ (ovalene, HBC, circumcoronene) $\mathrm{H_2}$ loss through aliphatic isomers dominates over sequential H loss, persisting as even-$N_{\rm H}$ cascades down to solo-only skeletons. Incorporating an isomer-mediated branching fraction from {cite:t}`hy-Castellanos2018` Table 2–3 requires a calibrated H-roaming channel; while missing for $N_{\rm C} \ge 32$, note that CALIMA's measured perylene$^+$ threshold $E_0 = 4.58\,\mathrm{eV}$ lies well below the $5.42\,\mathrm{eV}$ direct DFT barrier on coronene$^+$, suggesting isomer-assisted elimination may already contribute in the experiment itself ({doc}`open-questions`).

:::

### Competition with IR cooling and multiphoton fields

Dissociation only occurs when $k_c(E)$ competes with infrared vibrational cooling $k_{\rm IR}(E) = \sum_s k_{{\rm IR},s}(E)$. For $\mathrm{C_{24}H_{12}^+}$, first-H loss overtakes IR photon emission ($182\,\mathrm{s^{-1}}$) above $11.63\,\mathrm{eV}$, while radical H loss from $\mathrm{C_{24}H_{11}^+}$ already exceeds IR cooling near $8\,\mathrm{eV}$ ({numref}`fig-hy-loss-rates`a). In a single-photon cascade from energy $E$, the cumulative probability $Y_c(E)$ that the cooling molecule ends by breaking via channel $c \in \{\mathrm{H}, \mathrm{H_2}, \mathrm{H^+}, \mathrm{C_2H_2}\}$ satisfies

$$
Y_c(E) = \frac{k_c(E) + \sum_s k_{{\rm IR},s}(E)\,Y_c(E - h\nu_s)}{\sum_{c'} k_{c'}(E) + \sum_s k_{{\rm IR},s}(E)},
$$ (eq-hy-yield)

where $\nu_s$ ($\mathrm{Hz}$) are the IR-active mode frequencies ({eq}`eq-mc-kir` in {doc}`molecules-cascade`). Half of all $\mathrm{C_{24}H_{12}^+}$ ions dissociate before cooling at $E_{1/2} = 10.8\,\mathrm{eV}$; for $\mathrm{C_{54}H_{18}^+}$ and $\mathrm{C_{96}H_{24}^+}$, the added vibrational heat capacity raises $E_{1/2}$ to $20.3\,\mathrm{eV}$ and $33.2\,\mathrm{eV}$ ({numref}`fig-hy-loss-rates`b). Below the Lyman limit ($13.6\,\mathrm{eV}$), single-photon dissociation probabilities are $1.0$, $4.4\times 10^{-6}$, and $1.34\times 10^{-13}$ for $\mathrm{C_{24}H_{12}^+}$, $\mathrm{C_{54}H_{18}^+}$, and $\mathrm{C_{96}H_{24}^+}$—so molecules of $N_{\rm C} \ge 54$ shed H in normal PDRs only when multiphoton absorption pushes their steady-state energy distribution $P(E; G_0)$ above threshold, with the single-photon crossover falling between $\mathrm{C_{32}H_{14}}$ ($E_{1/2} = 13.2\,\mathrm{eV}$) and $\mathrm{C_{54}H_{18}}$ ($20.3\,\mathrm{eV}$).

:::{figure} ../../_static/pah_photophysics/05a-hydrogenation/loss_rates.png
:name: fig-hy-loss-rates
:width: 100%
:alt: Left, H loss, radical H loss, H2 loss and IR emission rates of C24H12+ against internal energy; right, probability of losing H or H2 vs absorbed energy for C24H12+, C54H18+, and C96H24+.

(a) Microcanonical RRKM rates of first H loss ($g_{\rm rxn} = N_{\rm H}$), radical H loss ($g_{\rm rxn} = 1$ on $\mathrm{C_{24}H_{11}^+}$ modes), $\mathrm{H_2}$ loss ($g_{\rm rxn} = 2$), and IR emission for $\mathrm{C_{24}H_{12}^+}$. (b) Total single-photon dissociation probability $Y_{\rm H} + Y_{\rm H_2}$ (solid) and the $\mathrm{H_2}$ subset $Y_{\rm H_2}$ (dotted) for intact $\mathrm{C_{24}H_{12}^+}$, $\mathrm{C_{54}H_{18}^+}$, and $\mathrm{C_{96}H_{24}^+}$.
:::

For continuous fields, CALIMA solves the full multiphoton cascade steady state $P(E; G_0)$ and tabulates the thermalised loss rate $k_c(G_0) = \sum_E P(E; G_0)\,k_c(E)$ across 13 logarithmic nodes $G_0 \in [1, 10^6]$ (interpolated in $\ln G_0$ and extrapolated below $G_0 = 1$). Additional heating deposits from electron recombination, ion collisions, and cosmic-ray/hot-gas passages ({doc}`charge-balance`, {doc}`energetic-particles`) are passed through the same single-event yield kernel {eq}`eq-hy-yield` (`Population._deposit_losses`) and added linearly to $k_c(G_0)$.

### Stripped modes and the deeper-state mapping

CALIMA computes explicit vibrational cascades on stripped modes (removing C–H stretches and in-plane/out-of-plane bends for missing hydrogens; {doc}`molecules-cascade`) only for the four top states $N_{\rm H} = N_{\rm H,0}, \dots, N_{\rm H,0} - 3$. Deeper dehydrogenated states ($N_{\rm H} \le N_{\rm H,0} - 4$) map onto those tables by parity:

$$
k_{\rm H}(N_{\rm H}) =
\begin{cases}
k_{\rm H}(N_{\rm H,0} - 2)\,\dfrac{N_{\rm H}}{N_{\rm H,0} - 2}, & (N_{\rm H,0} - N_{\rm H})\ \text{even}, \\[8pt]
k_{\rm H}(N_{\rm H,0} - 3), & (N_{\rm H,0} - N_{\rm H})\ \text{odd},
\end{cases}
\qquad
k_{\rm H_2}(N_{\rm H}) =
\begin{cases}
k_{\rm H_2}(N_{\rm H,0} - 2), & (N_{\rm H,0} - N_{\rm H})\ \text{even and } N_{\rm H} > N_{\rm solo}, \\
0, & \text{otherwise},
\end{cases}
$$ (eq-hy-deepmap)

plus uniform overflow proton-emission ($r_{\rm top}$, one per charge above an emission-limited ceiling) and thermal-ion H knock-out ($N_{\rm H}\,r_{\rm ko}$ per H atom) terms for all $N_{\rm H} \ge 1$, and zero H-loss at the bare skeleton $N_{\rm H} = 0$ ({doc}`destruction`).

:::{admonition} CALIMA modelling choice: Ad hoc deeper-state mapping and full-mode bracket
:class: calima-choice

{eq}`eq-hy-deepmap` is explicitly **ad hoc**: removing more than $\sim 3$ H atoms without recomputing DFT normal modes misses new skeletal $\mathrm{C\text{--}C}$ bands (e.g. a $5.1\,\mu\mathrm{m}$ ring mode and a strong $5.2\text{–}5.3\,\mu\mathrm{m}$ bare-flake band that simple mode stripping misses by a factor of $6\text{–}12$ at $N_{\rm H} = 0$; {cite:t}`hy-BauschlicherRicca2013`). A full stripped-mode bracket computing an independent multiphoton table at every $N_{\rm H} = 1 \dots N_{\rm H,0}$ (benchmarked prior to enabling associative detachment on dehydrogenated anions) shifts $G_{0,1/2}$ downward (faster dissociation from fewer oscillators) by $\times 0.91$ ($\mathrm{C_{24}H_{12}}$, $0.351 \to 0.318$), $\times 0.54$ ($\mathrm{C_{54}H_{18}}$, $1.56\times 10^3 \to 844$), and $\times 0.65$ ($\mathrm{C_{96}H_{24}}$, $1.30\times 10^5 \to 8.45\times 10^4$), compared with the current defaults ($0.361$, $2.00\times 10^3$, $1.36\times 10^5$). Even better: interpolating skeletal $\rho(E)$ and $k_{\rm IR}(E)$ smoothly toward {cite:t}`hy-BauschlicherRicca2013` dehydrogenated DFT modes would remove both the deeper-rate bias and the missing IR-emission problem noted below.

:::

## H addition

Atomic hydrogen adds both **below $N_{\rm H,0}$** (barrierless restoration onto dehydrogenated radical and closed-shell aromatic sites) and **at or above $N_{\rm H,0}$** (super-hydrogenation converting aromatic $\mathrm{C\text{--}H}$ into aliphatic $\mathrm{CH_2}$ edge groups over small entrance barriers, covered under `Super-hydrogenated states`). Below $N_{\rm H,0}$, `Population._addition_rates` applies the three charge-dependent channels in {numref}`tbl-hy-add`.

:::{table} Hydrogen-addition rate coefficients $\kappa_{\rm add}(Z)$ below $N_{\rm H,0}$ ($k_{\rm add} = \kappa_{\rm add}\,n({\rm H})$) in CALIMA.
:name: tbl-hy-add

| Charge state $Z$ | Bimolecular rate coefficient $\kappa_{\rm add}$ ($\mathrm{cm^3\,s^{-1}}$) | Laboratory / literature basis | Evidence status |
|---|---|---|---|
| Cations ($Z \ge +1$) | `Params.addition_cation` $= 1.4\times 10^{-10}$ (constant in $T$, $N_{\rm C}$, $N_{\rm H}$) | {cite:t}`hy-Betts2006` ($\mathrm{C_{24}H_{12}^+}$ at $298\,\mathrm{K}$, $\pm 50\%$); {cite:t}`hy-LePage1997`, {cite:t}`hy-LePage1999a`, {cite:t}`hy-LePage1999b` ($1.4\text{–}1.9\times 10^{-10}$ for $N_{\rm C} = 10\text{–}24$) | **Measured** at $298\,\mathrm{K}$; size, parity, and $T$ constancy assumed |
| Neutrals ($Z = 0$) | $0.07\,\eta_{\rm neut}\,\sigma_{\rm geo}\,\bar v_{\rm H}(T)$ ({eq}`eq-hy-add-neut`) | {cite:t}`hy-Andrews2016` Sect. 2.4.4 ($0.07$ borrowed from coronene$^+$ Langevin ratio in {cite:t}`hy-Betts2006`) | **Assumption**: zero gas-phase neutral measurements exist |
| Anions ($Z = -1$) | Associative detachment $\kappa_{\rm AD} = 7.8\times 10^{-10}$ ($[\mathrm{PAH}-\mathrm{H}]^- + \mathrm{H} \to \mathrm{PAH} + e^-$) | {cite:t}`hy-Demarais2012` ($\mathrm{C_6H_5^-}, \mathrm{C_{10}H_7^-}, \mathrm{C_{14}H_9^-}$: $7.8\text{–}10\times 10^{-10}$, $\pm 50\%$, zero pure association) | **Measured** on dehydrogenated anions |

:::

For neutrals below $N_{\rm H,0}$, CALIMA adopts the geometric collision cross section scaled linearly by carbon count from coronene's $\sigma_{\rm geo,24} = 35.7\,\text{\AA}^2$ (`CORONENE_GEOMETRIC_A2`), multiplied by the thermal H-atom speed $\bar v_{\rm H}(T) = \sqrt{8 k_{\rm B} T / (\pi m_{\rm H})}$ ($\mathrm{cm\,s^{-1}}$) and a dimensionless scale $\eta_{\rm neut} =$ `Params.addition_neutral_scale` (default $1$):

$$
k_{\rm add}(Z = 0) = 0.07\,\eta_{\rm neut}\,\sigma_{\rm geo}\,\bar v_{\rm H}(T)\,n({\rm H}),
\qquad \sigma_{\rm geo} = 35.7\,\text{\AA}^2\,\left(\frac{N_{\rm C}}{24}\right) \qquad [\mathrm{s^{-1}}].
$$ (eq-hy-add-neut)

At $T = 100\,\mathrm{K}$, {eq}`eq-hy-add-neut` yields $\kappa_{\rm add}(0) = 3.6\times 10^{-11}\,\mathrm{cm^3\,s^{-1}}$ for $\mathrm{C_{24}H_{12}}$ (effective cross section $2.5\,\text{\AA}^2$).

:::{admonition} CALIMA modelling choice: Neutral $0.07\,\sigma_{\rm geo}$ mismatch and spin- vs. parity-dependent cation addition
:class: calima-choice

{eq}`eq-hy-add-neut` rests on a subtle reference-rate mismatch in {cite:t}`hy-Andrews2016`: for coronene$^+$, the measured {cite:t}`hy-Betts2006` capture rate corresponds to a $7\%$ ratio relative to the *ion-induced-dipole Langevin* rate ($1.4\times 10^{-10} / 1.9\times 10^{-9}\,\mathrm{cm^3\,s^{-1}}$), whereas {cite:t}`hy-Andrews2016` applied $0.07$ to the *geometric* cross section $\sigma_{\rm geo}$ with a $\sqrt{T}$ scaling. Experimentally, coronene film D-addition yields $1.1 \pm 0.2\,\text{\AA}^2$ per site ($\sim 13\,\text{\AA}^2$ per molecule; {cite:t}`hy-Mennella2012`) vs. $0.7 \pm 0.4\,\text{\AA}^2$ per molecule ({cite:t}`hy-Thrower2012`), spanning a factor $\sim 19$ around CALIMA's $2.5\,\text{\AA}^2$ (and {cite:t}`hy-Montillaud2013` adopt $0$ or $3\times 10^{-13}$ for even neutrals and $3\times 10^{-11}$ for odd radicals). `Params.addition_neutral_scale` brackets this factor-of-$10$ uncertainty. For cations, {cite:t}`hy-LePage1999a` and {cite:t}`hy-LePage1999b` measured $\le 5\times 10^{-11}\,\mathrm{cm^3\,s^{-1}}$ on closed-shell $\mathrm{C_{10}H_7^+}$ vs. $1.6\times 10^{-10}$ on triplet $\mathrm{C_{16}H_9^+}$—establishing spin-state rather than simple $N_{\rm H}$-parity dependence—so CALIMA retains a uniform $1.4\times 10^{-10}\,\mathrm{cm^3\,s^{-1}}$ across all $N_{\rm H} < N_{\rm H,0}$ (moving $G_{0,1/2}$ by $\le 12\%$ when tested in the sensitivity bracket below).

:::

### Reactivity with molecular hydrogen ($\mathrm{H_2}$) in cold gas

In shielded molecular clouds and deep PDRs where gas is predominantly molecular ($n({\rm H_2}) \gg n({\rm H})$), hydrogen chemistry depends critically on whether PAHs react with $\mathrm{H_2}$. Experimentally, intact closed-shell PAH cations do **not** react detectably with $\mathrm{H_2}$ ($\kappa < 5\times 10^{-13}\text{–}10^{-12}\,\mathrm{cm^3\,s^{-1}}$; {cite:t}`hy-Betts2006`, {cite:t}`hy-Snow1998`, {cite:t}`hy-LePage1999a`, {cite:t}`hy-LePage1999b`), nor do dehydrogenated PAH anions ($\mathrm{C_6H_5^-}$, $\mathrm{C_{10}H_7^-}$, $\mathrm{C_{14}H_9^-}$; {cite:t}`hy-Demarais2012`), and $\mathrm{H_2}$ chemisorption onto neutral PAHs faces $\sim 2\text{–}3\,\mathrm{eV}$ barriers ({cite:t}`hy-RaulsHornekaer2008`). By contrast, singly dehydrogenated $[\mathrm{PAH}-\mathrm{H}]^+$ radicals (which lie in open-shell reactive configurations after losing an H) *can* abstract an H atom from $\mathrm{H_2}$ ($[\mathrm{PAH}-\mathrm{H}]^+ + \mathrm{H_2} \to \mathrm{PAH^+} + \mathrm{H}$), observed slowly for small cations ($\sim 5\times 10^{-13}\,\mathrm{cm^3\,s^{-1}}$; {cite:t}`hy-LePage1999a`, {cite:t}`hy-Snow1998`, adopted in {cite:t}`hy-Montillaud2013` and {cite:t}`hy-Murga2020` Eq. 11) though absent for $\mathrm{C_{24}H_{11}^+}$ upper limits in {cite:t}`hy-Betts2006`.

:::{admonition} Open question: Omission of $[\mathrm{PAH}-\mathrm{H}]^+ + \mathrm{H_2}$ reactions in cold molecular gas
:class: calima-open

CALIMA currently sets **all** $\mathrm{H_2}$-addition channels to zero in both `"charge_averaged"` and `"joint"`. At the ion rate $\kappa_{\rm H_2,ion} = 5\times 10^{-13}\,\mathrm{cm^3\,s^{-1}}$, reaction with $\mathrm{H_2}$ matches atomic cation addition ($\kappa_{\rm add} = 1.4\times 10^{-10}\,\mathrm{cm^3\,s^{-1}}$) once

$$
\frac{n({\rm H_2})}{n({\rm H})} = \frac{1.4\times 10^{-10}}{5\times 10^{-13}} = 280.
$$ (eq-hy-h2ratio)

In cold cloud interiors and deep PDR zones ($A_V \gtrsim 2$, where e.g. $n({\rm H_2})/n({\rm H}) \approx 450$ in the Horsehead/Orion shielded layers), {eq}`eq-hy-h2ratio` implies $\mathrm{H_2}$ could dominate cation re-hydrogenation by factors of $\sim 1.6\text{–}100$ whenever cations retain nonzero abundance (e.g. cosmic-ray-ionised dark gas), though in diffuse and lit PDR gas ($n({\rm H_2}) \ll 280\,n({\rm H})$) and on intact/super-hydrogenated PAHs ($\kappa_{\rm H_2} \approx 0$) the omission is negligible ({cite:t}`hy-Murga2022` Sect. 4.3.4). Implementing an opt-in $\kappa_{\rm H_2,ion}$ channel restricted strictly to dehydrogenated cations ($N_{\rm H} < N_{\rm H,0}$) is a straightforward extension for cold dense clouds ({doc}`open-questions`).

:::

## The hydrogenation distribution

### Charge-averaged chain solution and $f_{\rm deh}$

Each molecule in `"charge_averaged"` forms a linear Markov chain over $N_{\rm H} = 0 \dots N_{\rm H,0}$ with one upward addition step ($+1$) and two downward loss steps ($-1$ for H + protons + knock-outs, $-2$ for $\mathrm{H_2}$). In steady state, zero net flux crosses any cut between $N_{\rm H}$ and $N_{\rm H} + 1$:

$$
f(N_{\rm H})\,k_{\rm add} = f(N_{\rm H} + 1)\,\bigl[k_{\rm H}(N_{\rm H} + 1) + k_{\rm H_2}(N_{\rm H} + 1)\bigr] + f(N_{\rm H} + 2)\,k_{\rm H_2}(N_{\rm H} + 2),
$$ (eq-hy-cut)

which CALIMA evaluates downwards from $f(N_{\rm H,0})$ in log-space (`_chain_exact`, agreeing with a dense 60-digit `mpmath` solve to $\le 3.5\times 10^{-12}$ in $\ln f$ down to $f = 10^{-300}$, avoiding float64 underflow where least squares stalls near $10^{-16}$).

Two distinct charge distributions average the rates in {eq}`eq-hy-cut`. Intact molecules ($N_{\rm H} = N_{\rm H,0}$) take the baseline charge distribution $f(Z)$ from {doc}`charge-balance`, which excludes associative detachment by default (`Params.associative_detachment = "dehydrogenated"`). Dehydrogenated molecules ($N_{\rm H} < N_{\rm H,0}$) take a second self-consistent charge distribution $f_{\rm deh}(Z)$ (`Population._charge_deh`) that adds $\kappa_{\rm AD}\,n({\rm H}) = 7.8\times 10^{-10}\,n({\rm H})$ to the $Z = -1 \to 0$ channel and recomputes collisional deposits on $f_{\rm deh}(Z)$. The resulting effective addition rate is

$$
k_{\rm add} = \sum_{Z \ge 0} f_{\rm deh}(Z)\,\kappa_{\rm add}(Z)\,n({\rm H}) + f_{\rm deh}(-1)\,\kappa_{\rm AD}\,n({\rm H}) \qquad [\mathrm{s^{-1}}],
$$ (eq-hy-kadd-deh)

ensuring exact agreement between the 1D chain and the 2D `"joint"` chain when super-H and threshold shifts are turned off.

:::{figure} ../../_static/pah_photophysics/05a-hydrogenation/distribution_c24.png
:name: fig-hy-dist-c24
:width: 70%
:alt: Steady-state hydrogenation distribution f(NH) of C24H12 at G0 = 0.03, 0.1, 0.3, and 1.0 showing pronounced odd-even alternation.

Steady-state hydrogenation distribution $f(N_{\rm H})$ of $\mathrm{C_{24}H_{12}}$ at $G_0 = 0.03, 0.1, 0.3$, and $1.0$ (Draine field without old stars, $n({\rm H}) = 100\,\mathrm{cm^{-3}}$, $T = 100\,\mathrm{K}$, $n_e = 0.1\sqrt{G_0}\,\mathrm{cm^{-3}}$).
:::

Because odd-$N_{\rm H}$ radicals lose their next H via `h_odd` ($E_0 = 3.16\,\mathrm{eV}$) far more rapidly than even closed-shell states lose theirs via `h_even` ($4.41\,\mathrm{eV}$), the equilibrium distribution exhibits clear odd–even alternation ({numref}`fig-hy-dist-c24`): at $G_0 = 0.3$, $83\%$ of $\mathrm{C_{24}H_{12}}$ occupies even-$N_{\rm H}$ states ($f(11) = 0.12 < f(10) = 0.15$, with deeper odd radicals suppressed still further) before collapsing onto the bare carbon skeleton ($41\%$ at $N_{\rm H} = 0$ by $G_0 = 1$). Across PAH size, the dehydrogenation transition shifts rapidly toward higher $G_0$ and sharpens dramatically ({numref}`tbl-hy-transitions`, {numref}`fig-hy-intact`a), while associative detachment suppresses dehydrogenated $\mathrm{C_{24}H_{11}^-}$ anions by factors of $10\text{–}100$ relative to intact $\mathrm{C_{24}H_{12}^-}$ ({numref}`fig-hy-intact`b); for $N_{\rm C} \ge 54$, higher transition $G_0$ lets photodetachment outrun $\kappa_{\rm AD}\,n({\rm H})$ so $f_{\rm deh}$ and $f$ agree to within $1\%$.

:::{table} Critical Habing field $G_{0,1/2}$ ($f(N_{\rm H,0}) = 1/2$), transition width ($f = 0.9 \to 0.1$), and emitting share ($N_{\rm H,0} \dots N_{\rm H,0}-3$) at $n({\rm H}) = 100\,\mathrm{cm^{-3}}$, $T = 100\,\mathrm{K}$, $n_e = 0.1\sqrt{G_0}\,\mathrm{cm^{-3}}$, Draine field without old stars.
:name: tbl-hy-transitions

| Molecule | $G_{0,1/2}$ ($f(N_{\rm H,0})=0.5$) | Width ($f = 0.9 \to 0.1$) | Emitting share at $G_{0,1/2}$ |
|---|---:|---:|---:|
| $\mathrm{C_{24}H_{12}}$ (UID 18) | $0.36$ | factor $6.8$ | $0.84$ |
| $\mathrm{C_{54}H_{18}}$ (UID 37) | $2.0\times 10^{3}$ | factor $1.9$ | $0.68$ |
| $\mathrm{C_{96}H_{24}}$ (UID 108) | $1.4\times 10^{5}$ | factor $1.6$ | $0.71$ |

:::

:::{figure} ../../_static/pah_photophysics/05a-hydrogenation/intact_share.png
:name: fig-hy-intact
:width: 100%
:alt: Left, intact fraction f(NH0) and emitting share vs G0/G0_1/2 for three sizes; right, anion fractions f(Z=-1) of the intact and dehydrogenated charge solves.

(a) Intact fraction $f(N_{\rm H,0})$ (solid) and IR-emitting share $\sum_{q=0}^3 f(N_{\rm H,0}-q)$ (dashed) normalized to each molecule's $G_{0,1/2}$. (b) Anion fraction $f(Z = -1)$ from the intact ($f$) and dehydrogenated ($f_{\rm deh}$, dashed) charge solves; curves coincide to within $1\%$ for $\mathrm{C_{54}H_{18}}$ and $\mathrm{C_{96}H_{24}}$.
:::

## What the distribution feeds

### IR emission and energy loss in deeper states

In `Population.emission_weights`, a molecule's total IR spectrum is weighted across charge $Z$ and the four modelled hydrogenation deficit levels $q = N_{\rm H,0} - N_{\rm H} \in \{0, 1, 2, 3\}$:

$$
W(Z, q) =
\begin{cases}
f(Z)\,f(N_{\rm H,0}), & q = 0, \\[4pt]
f_{\rm deh}(Z)\,f(N_{\rm H,0} - q), & q \in \{1, 2, 3\},
\end{cases}
$$ (eq-hy-eweights)

under default `Population(dehydrogenated_emission=True)` (when `False`, all hydrogenation states emit with the intact parent's spectrum at $q = 0$, $W(Z, 0) = f(Z)$). All deeper states $N_{\rm H} \le N_{\rm H,0} - 4$ carry **zero** vibrational emission weight in {eq}`eq-hy-eweights` and are reported collectively as the residual `deeper` fraction.

:::{admonition} Open question: Silent IR emission below $N_{\rm H,0} - 3$ violates radiative energy conservation in stripped PAHs
:class: calima-open

Excluding $N_{\rm H} < N_{\rm H,0} - 3$ from `emission_weights` ({eq}`eq-hy-eweights`) creates an abrupt radiative cutoff whenever small PAHs dehydrogenate: already at $f(N_{\rm H,0}) = 0.5$ ({numref}`tbl-hy-transitions`), $16\text{–}32\%$ of the population radiates zero IR photons, and in all three benchmark ISM cells (diffuse ISM benchmark, `NGC 7023 PDR`, and `Orion Bar`) default CALIMA puts **100%** of $\mathrm{C_{24}H_{12}}$ into the un-emitted deeper/bare pool ($87.3\%, 91.4\%$, and $97.6\%$ bare at $N_{\rm H} = 0$, whereas $\mathrm{C_{54}H_{18}}$ and $\mathrm{C_{96}H_{24}}$ remain $\ge 99.6\%$ intact and emitting). Because `gas_rates` and `joint_state_observables` still count FUV photon absorption across the full population including those deeper states, silent IR below $N_{\rm H,0}-3$ genuinely drops absorbed starlight from the synthetic IR spectrum. Wiring {cite:t}`hy-BauschlicherRicca2013`'s bare-skeleton $\mathrm{C\text{--}C}$ IR templates (for $N_{\rm H} = 0$) and smooth skeletal/CH interpolation for $1 \le N_{\rm H} \le N_{\rm H,0} - 4$ into {eq}`eq-hy-eweights` would close radiative energy balance across all hydrogenation regimes ({doc}`open-questions`, {doc}`emission`).

:::

### Photolytic $\mathrm{H_2}$ release and gas hydrogen budget

For every cell, `Population.hydrogenation_summary` trackers define four per-molecule fluxes ($\mathrm{s^{-1}}$; returned per H nucleus in `Population.gas_rates` after weighting by molecular abundance): the photolytic $\mathrm{H_2}$ release $r_{\rm H_2}^{\rm phot} = \sum_{N_{\rm H}} f(N_{\rm H})\,k_{\rm H_2}(N_{\rm H})$ (`"h2"`), the H-atom uptake $r_{\rm up} = k_{\rm add}\sum_{N_{\rm H} < N_{\rm H,0}} f(N_{\rm H})$ (`"h_uptake"`), and the neutral H-atom and proton release rates $r_{\rm H}, r_{\rm H^+}$ (`"h_sink"` $= 2\,r_{\rm H_2}^{\rm phot} + r_{\rm H^+}$ in 1D steady state). Mass conservation in steady state demands

$$
r_{\rm up} = r_{\rm H} + r_{\rm H^+} + 2\,r_{\rm H_2}^{\rm phot},
$$ (eq-hy-hbudget)

which closes to $\le 3.7\times 10^{-15}\,r_{\rm up}$ across all test cells. Notice two essential caveats on `gas_rates["h2_source"]` and `gas_rates["h_sink"]`: (i) in `"charge_averaged"`, $r_{\rm H_2}^{\rm phot}$ captures direct photolytic $\mathrm{H_2}$ loss only—excluding Eley–Rideal abstraction and high-mass ($N_{\rm C} \ge 32$) H-roaming isomer loss; (ii) it must **never** be double-counted on top of an empirical grain-surface $\mathrm{H_2}$ formation rate $\mathcal{R}_{\rm grain}(\mathrm{H_2})$ that already integrates down into the PAH size range.

:::{figure} ../../_static/pah_photophysics/05a-hydrogenation/h2_release.png
:name: fig-hy-h2
:width: 100%
:alt: Left, photolytic H2 release rate per molecule vs G0/n(H) at n_H = 100 and 1e4 cm^-3; right, fraction of taken-up H released as H2.

(a) Photolytic $\mathrm{H_2}$ released per molecule ($r_{\rm H_2}^{\rm phot}$) and (b) fraction of captured H atoms returned as $\mathrm{H_2}$ ($2\,r_{\rm H_2}^{\rm phot} / r_{\rm up}$) vs. $G_0 / n({\rm H})$ at $n({\rm H}) = 10^2$ (solid) and $10^4\,\mathrm{cm^{-3}}$ (dashed), $T = 100\,\mathrm{K}$.
:::

Peak photolytic $\mathrm{H_2}$ production reaches $6\times 10^{-10}$ ($6\times 10^{-8}\,\mathrm{s^{-1}}$) for $\mathrm{C_{24}H_{12}}$ at $n({\rm H}) = 10^2$ ($10^4\,\mathrm{cm^{-3}}$) near $G_0/n({\rm H}) \approx 0.006$, and $9\times 10^{-11}$ ($2\times 10^{-8}\,\mathrm{s^{-1}}$) for $\mathrm{C_{54}H_{18}}$ near $G_0/n({\rm H}) \approx 25$ ($4$) ({numref}`fig-hy-h2`), converting $40\text{–}70\%$ of captured H atoms into $\mathrm{H_2}$ below the molecule's stripping transition before plunging as single-H radical detachment dominates at high $G_0/n({\rm H})$.

For photoelectric heating, recombination cooling, and electron conservation in `Population.gas_rates` ({doc}`charge-balance`), CALIMA averages intact and dehydrogenated charge distributions:

$$
f_{\rm mix}(Z) = f(N_{\rm H,0})\,f(Z) + \bigl[1 - f(N_{\rm H,0})\bigr]\,f_{\rm deh}(Z),
$$ (eq-hy-fmix)

accounting explicitly for the associative-detachment electrons from `f_deh(-1)` so the total electron budget closes identically to floating-point round-off ($\le 1.1\times 10^{-15}$).

## Sensitivity to dissociation and addition parameters

Replacing one parameter group at a time along {cite:t}`hy-West2018`'s fitted $(E_0, \Delta S^\ddagger)$ pairs (preserving each pair's anti-correlation) and experimental addition bounds reveals which laboratory uncertainties control $G_{0,1/2}$ ({numref}`tbl-hy-sensitivity`, {numref}`fig-hy-tornado`).

:::{table} Sensitivity of $G_{0,1/2}$ relative to CALIMA defaults ($0.36, 2.0\times 10^3, 1.4\times 10^5$ at $n({\rm H}) = 100\,\mathrm{cm^{-3}}$).
:name: tbl-hy-sensitivity

| Parameter swap | $\mathrm{C_{24}H_{12}}$ | $\mathrm{C_{54}H_{18}}$ | $\mathrm{C_{96}H_{24}}$ |
|---|---:|---:|---:|
| `h_odd`: each of {cite:t}`hy-West2018`'s eight second-H fits | $0.76\text{–}1.4$ | $0.35\text{–}5.5$ | $0.34\text{–}2.9$ |
| `h_even`: each of their six normal first-H fits | $0.99\text{–}1.05$ | $0.79\text{–}1.0$ | $0.75\text{–}1.0$ |
| `h2`: DB[a,e]P$^+$ instead of perylene$^+$ | $0.68\text{–}1.0$ | $0.69\text{–}1.0$ | $0.71\text{–}1.0$ |
| `addition_neutral_scale` $\times 0.1$ to $\times 5$ | $0.11\text{–}4.9$ | $0.66\text{–}2.2$ | $0.83\text{–}1.4$ |
| `addition_cation` $\times 0.5$ globally, and $\times 0.36$ on odd states | $1.0$ | $0.97\text{–}0.98$ | $0.88\text{–}0.92$ |

:::

:::{figure} ../../_static/pah_photophysics/05a-hydrogenation/tornado.png
:name: fig-hy-tornado
:width: 85%
:alt: Tornado chart showing log10 factor shift in transition G0 for five parameter groups across three PAH sizes.

Logarithmic shift $\log_{10}(G_{0,1/2} / G_{0,1/2}^{\rm default})$ across the five parameter sweeps of {numref}`tbl-hy-sensitivity`.
:::

For $\mathrm{C_{54}H_{18}}$ and $\mathrm{C_{96}H_{24}}$, the radical second-H fit uncertainty (`h_odd`) dominates by spanning a factor of $16$ ($0.35\text{–}5.5\times$), whereas for $\mathrm{C_{24}H_{12}}$ the unmeasured neutral H-addition cross section drives a factor-of-$45$ spread ($0.11\text{–}4.9\times$). Meanwhile, `h_even` ($4.16\text{–}4.86\,\mathrm{eV}$ across the six iPEPICO fits) moves $G_{0,1/2}$ by at most $25\%$, and cation addition by $\le 12\%$.

## Sequential losses (the default)

With `Params.loss_products = "cold"`, a PAH that emits an H or $\mathrm{H_2}$ restarts cold ($E' = 0$). The default, `loss_products = "sequential"` (since clean-up topic 8, on both chains: the joint chain takes the same events, charge by charge), lets the daughter retain the residual vibrational energy left after subtracting $E_0$ and the fragment's kinetic energy release ($\mathrm{KER}$):

$$
E' = \max\!\bigl(E - E_0 - \mathrm{KER},\ 0\bigr),
$$ (eq-hy-seq-ker)

where $\mathrm{KER}$ defaults to the statistical Klots product thermal energy $k_{\rm B} T^\ddagger(E - E_0)$ (`loss_ker = "klots"`), or `loss_ker = "zero"` as a theoretical upper bound (the only experimental PAH values are {cite:t}`hy-Ling1995` on metastable pyrene$^+$ microseconds after high-energy excitation: $0.35\,\mathrm{eV}$ for first H, $0.24\,\mathrm{eV}$ for second H, and $0.61\,\mathrm{eV}$ for $\mathrm{H_2}$, with nothing measured near threshold). CALIMA recursively folds {eq}`eq-hy-yield` to generate `-n_{\rm seq}` step jumps up to $n_{\rm seq} = 4$ (events with $n_{\rm seq} > 4$ are counted as $4$ and occur in $< 1.3\times 10^{-5}$ of events at $G_0 \le 10^4$).

{numref}`fig-hy-sequential` and {numref}`tbl-hy-seq` show why switching from `"cold"` to `"sequential"` shifts $f(N_{\rm H,0})$ only modestly across every PAH size ($0.938\times\text{–}0.995\times$ in $G_{0,1/2}$). The primary structural reason is that **the first-loss rate out of $N_{\rm H,0}$ is unchanged**—both `"cold"` and `"sequential"` remove $N_{\rm H,0}$ on every dissociation event, so sequential multi-step jumps only redistribute states below $N_{\rm H,0}$ and modestly slow re-supply back to $N_{\rm H,0}$. Three physical factors then keep that redistribution small: (i) for $\mathrm{C_{22}H_{12}^+}$ and $\mathrm{C_{24}H_{12}^+}$, although $13.6\,\mathrm{eV}$ photons trigger predominantly two-step events ($Y_{\rm seq}(n_{\rm seq} \ge 2 \mid 13.6\,\mathrm{eV}) = 1.00$ for both), at their transition $G_0 \approx 0.30\text{–}0.36$ most absorbed FUV photons lie below $12\,\mathrm{eV}$ where $E' < E_{\rm th}({\rm odd})$; (ii) for $N_{\rm C} \ge 54$, the multiphoton steady-state energy distribution $P(E; G_0)$ falls steeply above threshold, keeping excitations near $E_{\rm th}$; and (iii) **direct $\mathrm{H_2}$ elimination already removes two hydrogens ($47\text{–}48\%$ at $E_{1/2}$)** in the cold scheme, leaving limited additional leverage for two-step H cascades—even for the smallest library molecule $\mathrm{C_{22}H_{12}}$ ($G_{0,1/2}$ moves $-6.2\%$). Only where $N_{\rm C} \lesssim 24$ sees EUV photons or energetic particle hits ({doc}`energetic-particles`) does sequential stripping exceed a few per cent. Sequential loss is the default since clean-up topic 8: the IR emission bases deduct the absorbed power carried into dissociation sinks ($\sim 29\%$ for small $\mathrm{C_{24}H_{12}^+}$ ions) and re-emit the products' share ({doc}`emission`).

:::{table} Effect of `loss_products = "sequential"` across PAH sizes ($n({\rm H}) = 100\,\mathrm{cm^{-3}}$, $T = 100\,\mathrm{K}$, $n_e = 0.1\sqrt{G_0}$, Draine field without old stars). Single-event $\mathrm{H_2}$ and $n_{\rm seq} \ge 2$ probabilities refer to the $Z = +1$ intact cation.
:name: tbl-hy-seq

| Molecule (UID) | $E_{1/2}$ ($\mathrm{eV}$) | $G_{0,1/2}$ cold $\to$ seq. Klots / KER 0 | $f(N_{\rm H,0})$ at $G_{0,1/2}^{\rm cold}$ | $\langle N_{\rm H}\rangle$ cold $\to$ seq. | $Y_{\rm H_2}/(Y_{\rm H}+Y_{\rm H_2})$ at $E_{1/2}$ | $Y_{\rm seq}(n_{\rm seq} \ge 2 \mid 13.6\,\mathrm{eV})$ |
|---|---:|---|---|---|---|---:|
| $\mathrm{C_{22}H_{12}}$ (284) | $10.3$ | $0.301 \to 0.283$ ($0.938\times$) / $0.280$ | $0.500 \to 0.460 / 0.454$ | $10.51 \to 10.24 / 10.19$ | $0.477$ | $1.00$ |
| $\mathrm{C_{24}H_{12}}$ (18) | $10.8$ | $0.361 \to 0.341$ ($0.946\times$) / $0.339$ | $0.500 \to 0.464 / 0.459$ | $10.49 \to 10.25 / 10.22$ | $0.482$ | $1.00$ |
| $\mathrm{C_{32}H_{14}}$ (4) | $13.2$ | $2.76 \to 2.72$ ($0.988\times$) / $2.72$ | $0.500 \to 0.489 / 0.486$ | $12.06 \to 11.97 / 11.95$ | $0.470$ | $0.445$ |
| $\mathrm{C_{54}H_{18}}$ (37) | $20.3$ | $2.01\times 10^3 \to 1.99\times 10^3$ ($0.993\times$) / $1.99\times 10^3$ | $0.500 \to 0.486 / 0.484$ | $15.61 \to 15.48 / 15.46$ | $0.434$ | $1.3\times 10^{-6}$ |
| $\mathrm{C_{96}H_{24}}$ (108) | $33.2$ | $1.36\times 10^5 \to 1.36\times 10^5$ ($0.995\times$) / $1.36\times 10^5$ | $0.500 \to 0.484 / 0.484$ | $21.73 \to 21.59 / 21.59$ | $0.369$ | $1.7\times 10^{-14}$ |

:::

:::{figure} ../../_static/pah_photophysics/05a-hydrogenation/sequential.png
:name: fig-hy-sequential
:width: 100%
:alt: Left, probability of removing n = 1 to 4 H atoms in a single event for C24H12+; right, C24H12 f(NH) at G0 = 0.3 comparing cold and sequential cascades.

(a) Single-absorption probability of removing $n = 1 \dots 4$ (and $n > 4$, dashed) hydrogens from $\mathrm{C_{24}H_{12}^+}$ under `loss_products = "sequential"` (Klots KER) vs. total cold loss (black). (b) Resulting $f(N_{\rm H})$ of $\mathrm{C_{24}H_{12}}$ at $G_0 = 0.3$ for cold, sequential Klots, and sequential zero-KER cascades.
:::

## The joint $(Z, N_{\rm H})$ chain and threshold shifts

Enabling `Params.hydrogen_chain = "joint"` replaces the decoupled 1D charge and hydrogen solves with a full 2D continuous-time Markov network `PAHNetwork` over $(Z, N_{\rm H})$ spanning $N_{\rm H} = 0 \dots N_{\rm H,0} + K$ (`superh_levels` $= K = 4$ by default), solved by banded Grassmann–Taksar–Heyman elimination. Every process moves the molecule horizontally ($\Delta N_{\rm H}$: H, $\mathrm{H_2}$, H addition, ER abstraction), vertically ($\Delta Z$: photoionisation, photodetachment, electron attachment/recombination, ion collisions), or diagonally (associative detachment, proton loss, deposit-driven H/$\mathrm{H_2}$ losses).

### Why $N_{\rm H}$-dependent thresholds (`dft_ladder`) are default in `"joint"` but not yet in `"charge_averaged"`

Every missing or added hydrogen shifts a PAH's electronic ionisation potentials ($\mathrm{IP}_Z$) and electron affinity ($\mathrm{EA}_1$). CALIMA defaults to `Params.threshold_shifts = "dft_ladder"` inside `"joint"`, built from adiabatic B3LYP $\Delta$SCF calculations (`6-31G*` geometries/IPs; `6-31+G*` single-point EAs) across $N_{\rm H} = N_{\rm H,0} - 4 \dots N_{\rm H,0} + 4$ on $\mathrm{C_{24}H_{12}}$, $\mathrm{C_{54}H_{18}}$, and $\mathrm{C_{96}H_{24}}$ (with `threshold_shifts.law_shift` interpolating in $1/\sqrt{N_{\rm C}}$ and matching four held-out PAHdb test molecules to $0.15\,\mathrm{eV}$ rms; {numref}`tbl-hy-shifts`). Beyond $+4$ H, odd and even states follow $+3$ and $+4$ parity; below $-4$ H, IPs grow with the $-4$ per-H slope while $\mathrm{EA}_1$ saturates at its $\sigma$-type radical plateau by parity. For odd-$N_{\rm H,0}$ parents, `ODD_LAWS` fits $\mathrm{IP}_0$ directly to B3LYP ladders of $\mathrm{C_{27}H_{13}}$, $\mathrm{C_{31}H_{15}}$, and $\mathrm{C_{43}H_{17}}$, while taking $\mathrm{EA}_1$ and $\mathrm{IP}_{Z \ge 1}$ from fits to `LADDER[+2] - LADDER[+1]` across $\mathrm{C_{24}}$–$\mathrm{C_{96}}$. The alternative `threshold_shifts = "andrews16"` shifts only IPs by $+0.1\,\mathrm{eV}$ per missing H ({cite:t}`hy-Malloci2008`'s value for even coronene IPs), missing both the $-1\,\mathrm{H}$ $\sigma$-type anion EA jump and the $-1.29\,\mathrm{eV}$ drop of $\pi$-type radical $+1\,\mathrm{H}$ IPs (vs. $-1.57\,\mathrm{eV}$ measured on 1-hydronaphthyl; {cite:t}`hy-Sebree2010`).

:::{table} B3LYP $\Delta$SCF threshold shifts relative to the intact parent (`pycalima.pahchem.threshold_shifts`) for $\mathrm{C_{24}H_{12}}$ / $\mathrm{C_{54}H_{18}}$ / $\mathrm{C_{96}H_{24}}$.
:name: tbl-hy-shifts

| Hydrogenation state | $\Delta \mathrm{IP}_0$ ($\mathrm{eV}$) | $\Delta \mathrm{EA}_1$ ($\mathrm{eV}$) | Physical character |
|---|---|---|---|
| $-1\,\mathrm{H}$ (dehydrogenated radical) | $+0.02 / +0.02 / +0.02$ | $+1.19 / +0.51 / +0.06$ (held flat for $\mathrm{C_{96}}$ at $-2\dots -4$) | Closed-shell H loss creates localised $\sigma$-type hole with $\mathrm{EA}_\sigma \sim 1.7\text{–}2.1\,\mathrm{eV}$ |
| $+1\,\mathrm{H}$ (extra $\mathrm{CH_2}$, $\pi$-type radical) | $-1.29 / -0.68 / -0.27$ | $+0.95 / +0.48 / +0.13$ | Odd electron in SOMO sharply narrows HOMO–LUMO / ionisation gap ($-19\%$ at $\mathrm{C_{24}}$) |
| $+2\,\mathrm{H}$ (pair closed shell) | $-0.44 / -0.16 / -0.07$ | $+0.11 / -0.01 / -0.04$ | Clar/closed $\pi$ shell nearly restored |
| $+3\,\mathrm{H}$ (radical + pair) | $-1.44 / -0.76 / -0.31$ | $+0.83 / +0.42 / +0.09$ | $\pi$-type radical with pair drift |
| $+4\,\mathrm{H}$ (two closed pairs) | $-0.82 / -0.31 / -0.14$ | $+0.18 / -0.02 / -0.07$ | Each $\mathrm{CH_2}$ pair shrinks aromatic domain |

:::

:::{admonition} CALIMA modelling choice: Why `charge_averaged` does not yet shift $f_{\rm deh}$ by $N_{\rm H}$
:class: calima-choice

In `"charge_averaged"`, solving a single dehydrogenated charge vector `f_deh` uses the intact molecule's thresholds (`IP`, `EA_1`). Turning on `"dft_ladder"` in `"joint"` ($K=0$) jumps the $-1\,\mathrm{H}$ $\sigma$-type anion $\mathrm{EA}_1$ by $+0.51\,\mathrm{eV}$ on $\mathrm{C_{54}H_{18}}$, raising $f_{\rm deh}(-1)$ from $\sim 0.050$ to $0.076$ and boosting associative-detachment H uptake so $f(N_{\rm H,0})$ at $G_0 = 2\times 10^3$ rises from $0.543$ to $0.663$ (up to $0.158$ in $f(N_{\rm H,0})$ and $1.44$ in $\langle N_{\rm H}\rangle$ across transition cells). Why not apply `"dft_ladder"` to `f_deh` in `"charge_averaged"` by default? A single 1D `f_deh` cannot track separate even ($-2,-4$) vs. odd ($-1,-3$) threshold shifts without computing an $(N_{\rm H}, Z)$ local charge-block vector $f_{\rm loc}(Z \mid N_{\rm H})$ or taking the $-1\,\mathrm{H}$ $\mathrm{EA}_1$ as a proxy (an open item left to gas-coupling integration in {doc}`open-questions`). Users requiring $N_{\rm H}$-exact charge thresholds should use `hydrogen_chain = "joint"`.

:::

### Origin and sensitivity of the jump in $f(Z \mid N_{\rm H})$ above $N_{\rm H,0}$

In the transition cell of $\mathrm{C_{54}H_{18}}$ ($G_0 = 2\times 10^3, T = 100\,\mathrm{K}$), the full 2D joint conditional charge distribution $f(Z \mid N_{\rm H}) \equiv f(Z, N_{\rm H}) / f(N_{\rm H})$ ({numref}`fig-hy-charge-nh`) exhibits a sharp peak from $f(Z \ge +1 \mid N_{\rm H,0}) = 0.097$ up to $f(Z \ge +1 \mid N_{\rm H,0}+1) = 0.848$ at $N_{\rm H} = 19$ before dropping back to $0.063$ at $N_{\rm H} = 20$ (note that the local 1D charge-block solve `f_loc(Z | N_H)` in `hydrogen_tracking.charge_given_nh` excludes diagonal $\Delta N_{\rm H} = -1$ dissociative recombination and therefore gives $f_{\rm loc}(+\mid 19) \approx 1$). Comparing the solid (`dft_ladder`) and dashed (`threshold_shifts = "none"`) curves in {numref}`fig-hy-charge-nh` shows that the $0.85$ cation spike is almost independent of the $-0.68\,\mathrm{eV}$ IP shift: turning all threshold shifts off leaves $f(Z \ge +1 \mid N_{\rm H,0}+1) = 0.845$.

:::{admonition} Extra: What actually drives the $N_{\rm H,0}+1$ cation spike? Barrier-gated entry plus dissociative recombination
:class: calima-extra

Local charge equilibrium does **not** hold in $N_{\rm H} > N_{\rm H,0}$ because charge-exchange and electron-capture rates compete directly with H-addition and dissociative-recombination fluxes ({numref}`tbl-hy-jump`). Specifically, three kinetic effects combine at $T = 100\,\mathrm{K}$:

1. **Barrier-gated entry into $N_{\rm H,0}+1$:** Neutrals adding a first extra H face {cite:t}`hy-RaulsHornekaer2008`'s $E_{\rm b} = 60\,\mathrm{meV}$ barrier, suppressing neutral entry by $\exp(-60\,\mathrm{meV}/k_{\rm B}T) \approx 9.5\times 10^{-4}$ ($k_{\rm add}(0) = 1.1\times 10^{-10}\,\mathrm{s^{-1}}$) compared with barrierless cation addition ($1.4\times 10^{-8}\,\mathrm{s^{-1}}$). Even though cations are only $9.7\%$ of the parent population at $N_{\rm H,0}$, $93.5\%$ of the upward flux into $N_{\rm H,0}+1$ arrives in the $Z \ge +1$ charge manifold.
2. **Nearly 100% dissociative recombination out of $N_{\rm H,0}+1$:** When a super-hydrogenated cation captures an electron, it deposits $\mathrm{IP}_0 \approx 5.2\text{–}5.9\,\mathrm{eV} \gg 1.40\,\mathrm{eV}$, driving immediate H-loss back to $(Z=0, N_{\rm H,0})$ with negligible non-dissociative stabilisation ($k_{\rm rec}(\Delta Z = -1, \Delta N_{\rm H} = 0) \approx 0$, leaving only the sub-$10^{-6}$ cool-stabilisation tail from clipped $1 - \sum_{n_{\rm seq} \ge 1} q_{n_{\rm seq}}$ in `_superh_outcomes`). Cations arriving at $N_{\rm H,0}+1$ therefore cycle straight back to $N_{\rm H,0}$ rather than converting into neutrals at the same $N_{\rm H}$, keeping $f(+\mid N_{\rm H,0}+1)$ elevated.
3. **Flipped parity at $N_{\rm H,0}+2$:** Adding the *second* extra H reverses barrier parity—neutral $+1 \to +2$ is barrierless ($1.16\times 10^{-7}\,\mathrm{s^{-1}}$) whereas cation $+1 \to +2$ encounters {cite:t}`hy-Boschman2012`'s $72\,\mathrm{meV}$ barrier ($3.3\times 10^{-12}\,\mathrm{s^{-1}}$). Flux entering $N_{\rm H,0}+2$ is $>99.9\%$ neutral, collapsing $f(+\mid N_{\rm H,0}+2)$ back to $0.063$.

Note also that this state holds minuscule total population ($f(19) = 4.4\times 10^{-6}$ at $G_0 = 2\times 10^3$), and drops sharply whenever $T$ rises enough to overcome the $60\,\mathrm{meV}$ barrier ($0.132$ at $T = 500\,\mathrm{K}$) or by a factor of $2.5$ if dissociative recombination is disabled ($0.344$, remaining above parent because neutral entry stays barrier-suppressed; {numref}`tbl-hy-jump`).

:::

:::{table} Sensitivity of the conditional cation fraction $f(Z \ge +1 \mid N_{\rm H})$ around $N_{\rm H,0}$ for $\mathrm{C_{54}H_{18}}$ ($G_0 = 2\times 10^3$, $n({\rm H}) = 100\,\mathrm{cm^{-3}}$, $n_e = 0.1\sqrt{G_0}$) and $\mathrm{C_{24}H_{12}}$ ($G_0 = 0.3$).
:name: tbl-hy-jump

| Model configuration | $f(N_{\rm H,0}+1)$ | $f(+\mid N_{\rm H,0})$ | $f(+\mid N_{\rm H,0}+1)$ | $f(+\mid N_{\rm H,0}+2)$ | Dominant driver |
|---|---:|---:|---:|---:|---|
| $\mathrm{C_{54}H_{18}}$, default ($T=100\,\mathrm{K}$, `dft_ladder`) | $4.42\times 10^{-6}$ | $0.097$ | $0.848$ | $0.063$ | Kinetic barrier gating + 100% DR |
| $\mathrm{C_{54}H_{18}}$, `threshold_shifts = "none"` | $3.56\times 10^{-6}$ | $0.097$ | $0.845$ | $0.061$ | Confirms IP shift contributes $+0.003$ only |
| $\mathrm{C_{54}H_{18}}$, warm PDR ($T = 500\,\mathrm{K}$) | $5.71\times 10^{-4}$ | $0.196$ | $0.132$ | $0.098$ | $60\,\mathrm{meV}$ barrier thermally overcome |
| $\mathrm{C_{54}H_{18}}$, `superh_cation_kept = "andrews16"` ($E_{\rm b}^+=0$) | $4.42\times 10^{-6}$ | $0.097$ | $0.847$ | $0.252$ | Removes $72\,\mathrm{meV}$ block into $+2$ cations |
| $\mathrm{C_{54}H_{18}}$, `recombination_dissociation = False` | $1.30\times 10^{-5}$ | $0.097$ | $0.344$ | $0.064$ | Allows cations to recombine within $+1$ |
| $\mathrm{C_{24}H_{12}}$, default ($G_0 = 0.3, T = 100\,\mathrm{K}$) | $2.49\times 10^{-3}$ | $0.0011$ | $0.0100$ | $0.0006$ | Same mechanism at lower cation fraction |

:::

:::{figure} ../../_static/pah_photophysics/05b-joint-superh/charge_given_nh.png
:name: fig-hy-charge-nh
:width: 100%
:alt: Conditional anion and cation shares vs NH for C24H12 at G0 = 0.3 and C54H18 at G0 = 2000 with shifted and intact thresholds.

Conditional anion ($Z = -1$, red) and cation-or-higher ($Z \ge +1$, blue) fractions $f(Z \mid N_{\rm H}) = f(Z, N_{\rm H})/f(N_{\rm H})$ for (a) $\mathrm{C_{24}H_{12}}$ at $G_0 = 0.3$ and (b) $\mathrm{C_{54}H_{18}}$ at $G_0 = 2\times 10^3$ ($n({\rm H}) = 100\,\mathrm{cm^{-3}}$, $T = 100\,\mathrm{K}$, $n_e = 0.1\sqrt{G_0}$, Draine field without old stars; dotted vertical line at $N_{\rm H,0}$). Solid curves apply `dft_ladder` threshold shifts; dashed curves hold intact parent thresholds across all $N_{\rm H}$, confirming that the $0.85$ cation jump at $N_{\rm H,0}+1$ stems from addition-barrier parity and dissociative recombination rather than the $-0.68\,\mathrm{eV}$ IP shift.
:::

## Super-hydrogenated states

An extra H atom attaches onto an aromatic perimeter carbon, forming an aliphatic $\mathrm{CH_2}$ group at count $N_{\rm H} = N_{\rm H,0} + j$ ($j \ge 1$). Odd $j$ converts a closed-shell PAH into a $\pi$-type radical; even $j$ closes the shell. `Params.superh_chemistry` selects between two parameterisations:
- `"andrews16"` (default): reproduces {cite:t}`hy-Andrews2016` up to $N_{\rm H,0} + K$ ($K = 4$), removing one extra H per photon and running Eley–Rideal abstraction once per molecule;
- `"deep"` (opt-in, up to $K = 24$): keeps the same four first steps, extends to {cite:t}`hy-Boschman2015` Table A.1 alternating barriers beyond $+4$ (plus {cite:t}`hy-Cazaux2016` magic-number barriers), scales ER per extra H, and allows photons or deposits to strip multiple extra H in one event.

### Addition barriers, anion uptake, and dissociation

Each addition step $j \to j+1$ above $N_{\rm H,0}$ multiplies the charge's addition rate ($1.4\times 10^{-10}\,n({\rm H})$ for $Z \ge +1$; full geometric collision rate $\sigma_{\rm geo}\,\bar v_{\rm H}(T)\,n({\rm H})$—without the $0.07$ factor—for $Z = 0$) by $\exp(-E_{\rm b}/k_{\rm B} T)$ using the barriers compiled in {numref}`tbl-hy-superh-barriers` and {numref}`fig-hy-energetics`a. Notice the persistent factor-of-$19$ cross-section spread across film vs. gas-phase experiments ({cite:t}`hy-Mennella2012` $1.1\,\text{\AA}^2$ per site vs. {cite:t}`hy-Thrower2012` $0.7\,\text{\AA}^2$ per molecule vs. {cite:t}`hy-Foley2018` $0.9\,\text{\AA}^2$ gas-phase $\mathrm{C_{24}H_{12}^+}$).

:::{table} Extra-H addition barriers $E_{\rm b}$ and RRKM loss parameters in `"joint"` mode.
:name: tbl-hy-superh-barriers

| Step / Parameter | Value in CALIMA | Source & Status |
|---|---|---|
| Neutral ($1\times \sigma_{\rm geo}\bar v_{\rm H}$), $j=0\to 1, 2\to 3$ | $60,\ 35\,\mathrm{meV}$ | {cite:t}`hy-Andrews2016` paraphrase of {cite:t}`hy-RaulsHornekaer2008` ($60, 0, 30\,\mathrm{meV}$) |
| Cation, $j=1\to 2, 3\to 4$ | $72,\ 43\,\mathrm{meV}$ (`"boschman12"`, default) | **Measured** on $\mathrm{C_{24}H_{12}^+}$ ({cite:t}`hy-Boschman2012`, $\pm 6,\ \pm 8\,\mathrm{meV}$); brackets `28, 46` (`"boschman15"`) or `0` (`"andrews16"`) |
| Beyond $+4$ (`"deep"` only) | $30\text{–}64\,\mathrm{meV}$ alternating; cation $+6, +12, +18$: $110, 170, 320\,\mathrm{meV}$ | {cite:t}`hy-Boschman2015` Table A.1; {cite:t}`hy-Cazaux2016` (`"cazaux16"`, default) vs. `64, 52, 39` (`"boschman15"`) |
| Anion uptake (`anion_h_addition`) | `"none"` (default; AD below $N_{\rm H,0}$ only, $0$ above) | {cite:t}`hy-Demarais2012` saw AD only; {cite:t}`hy-Andrews2016` take AD for all anions. Opt-in brackets: `"as_neutral"` ($1\times \sigma_{\rm geo}$), `"scaled"` ($0.07\times \sigma_{\rm geo}$). {cite:t}`hy-BauschlicherBakes2001` compute exothermic anion + H |
| Extra-H RRKM loss $E_0$ | $1.40\,\mathrm{eV}$ ($Z \le 0$) / $1.55\,\mathrm{eV}$ ($Z > 0$) | {cite:t}`hy-Andrews2016` Table 2 from {cite:t}`hy-BauschlicherRicca2014` ($\mathrm{C_{96}H_{25}}$ duo); **lowest published value**, held flat across $j$ |
| Extra-H RRKM loss $\Delta S^\ddagger_{1000\,\mathrm{K}}$ | $55.6\,\mathrm{J\,K^{-1}\,mol^{-1}}$ | {cite:t}`hy-Andrews2016` Table 2 / {cite:t}`hy-Murga2022` Table 3 ({cite:t}`hy-Ling1995` $13.3\,\mathrm{eu}$); {cite:t}`hy-Boschman2015` give $20.9$ (bracket, $65\times$ slower loss) |

:::

As shown in {numref}`fig-hy-energetics`b, holding `h_superh_e0` flat at $1.40 / 1.55\,\mathrm{eV}$ accurately captures radical-forming steps ($j$ even $\to$ odd on closed-shell parents) but systematically **underestimates** the $2.1\text{–}3.6\,\mathrm{eV}$ binding of closed-shell steps ({cite:t}`hy-RaulsHornekaer2008`, {cite:t}`hy-Reitsma2014`, {cite:t}`hy-Cazaux2016`), overestimating dissociation from even-extra-H states. Because no laboratory $E_0(j)$ series exists for anions or large PAHs, CALIMA holds {cite:t}`hy-Andrews2016`'s flat values as its baseline. Meanwhile, super-hydrogenated $\mathrm{C_2H_2}$ loss defaults to `"none"` (`superh_carbon_loss`; `"murga22"` enables {cite:t}`hy-Murga2022`'s destruction yield fit parameter as a bracket; {cite:t}`hy-Rapacioli2018`, {cite:t}`hy-Reitsma2014`).

:::{figure} ../../_static/pah_photophysics/05b-joint-superh/energetics.png
:name: fig-hy-energetics
:width: 100%
:alt: Left, extra-H addition barriers in CALIMA vs DFT and ion-trap measurements; right, flat extra-H loss binding energy E0 vs DFT alternating energies.

(a) Addition barriers $E_{\rm b}$ to the $j$-th extra H in CALIMA (`"andrews16"` filled, `"deep"` open squares) vs. coronene$^+$ measurements ({cite:t}`hy-Boschman2012`) and DFT ({cite:t}`hy-RaulsHornekaer2008`, {cite:t}`hy-Cazaux2016`). (b) Extra-H loss threshold $E_0$ in CALIMA (flat lines) vs. DFT calculations ({cite:t}`hy-RaulsHornekaer2008`, {cite:t}`hy-Reitsma2014`, {cite:t}`hy-Cazaux2016`).
:::

### Eley–Rideal abstraction and the extended H₂ budget

In any super-hydrogenated state ($N_{\rm H} > N_{\rm H,0}$), a gas-phase H atom can abstract an extra H directly into $\mathrm{H_2}$ with rate $k_{\rm ER} = N_{\rm sites}\,\sigma_{\rm ER}\,\bar v_{\rm H}(T)\,n({\rm H})$. Using `Params.eley_rideal_a2` $= \sigma_{\rm ER} = 0.06\,\text{\AA}^2$ ({cite:t}`hy-Mennella2012` on coronene films) once per molecule (`eley_rideal_norm = "molecule"`, {cite:t}`hy-Andrews2016` Eq. 9) gives $8.7\times 10^{-13}\sqrt{T/100\,\mathrm{K}}\,n({\rm H})\,\mathrm{s^{-1}}$; `"aliphatic_site"` sets $N_{\rm sites} = 2j$ and `"deep"` sets $N_{\rm sites} = j$ ({cite:t}`hy-Boschman2015` per reactive C). Because gas-phase coronene$^+$ experiments yield $\sigma_{\rm ER} \ge 0.45\,\text{\AA}^2$ ($\ge 7.5\times$ films, with $\sigma_{\rm ER}/\sigma_{\rm add} \approx 1/2$ vs. $1/18$ in films; {cite:t}`hy-Foley2018`), the abstraction normalization explains why {cite:t}`hy-Andrews2016` find PAH ER formation $< 1\%$ of grain catalysis whereas {cite:t}`hy-Boschman2015` find efficient $\mathrm{H_2}$ catalysis above $200\,\mathrm{K}$. Since every ER reaction pulls one H from the PAH and one from the gas, the joint-chain steady-state H budget is

$$
r_{\rm up} = r_{\rm H} + r_{\rm H^+} + 2\,r_{\rm H_2}^{\rm phot} + r_{\rm H_2}^{\rm ER},
\qquad r_{\rm sink} = r_{\rm up} + r_{\rm H_2}^{\rm ER} - r_{\rm H},
$$ (eq-hy-erbudget)

closing to $\le 4\times 10^{-16}\,r_{\rm up}$. {numref}`fig-hy-er` illustrates that photolytic $\mathrm{H_2}$ peaks in irradiated PDR transition layers ($G_0/n({\rm H}) \approx 10^{-2}\text{–}3$), whereas Eley–Rideal $\mathrm{H_2}$ operates purely in shielded clouds ($G_0/n({\rm H}) \lesssim 10^{-3}$: up to $9\times 10^{-9}\,\mathrm{s^{-1}}$ for $\mathrm{C_{24}H_{12}}$ and $3\times 10^{-10}\,\mathrm{s^{-1}}$ for $\mathrm{C_{54}H_{18}}$ at $n({\rm H}) = 10^4\,\mathrm{cm^{-3}}$).

:::{figure} ../../_static/pah_photophysics/05b-joint-superh/er_h2.png
:name: fig-hy-er
:width: 100%
:alt: Left, Eley-Rideal H2 release rate per molecule vs G0/n(H); right, photolytic H2 release rate for three PAH sizes.

(a) Eley–Rideal $\mathrm{H_2}$ ($r_{\rm H_2}^{\rm ER}$) and (b) photolytic $\mathrm{H_2}$ ($r_{\rm H_2}^{\rm phot}$) released per molecule vs. $G_0 / n({\rm H})$ for `"andrews16"` at $n({\rm H}) = 10^2$ (solid) and $10^4\,\mathrm{cm^{-3}}$ (dashed), $T = 100\,\mathrm{K}$, $n_e = 10^{-4}\,n({\rm H})$, with solar-circle old-star light.
:::

### The ladder cap, old-star light, and $3.4\,\mu\mathrm{m}$ bounds

Both super-hydrogenation chemistries truncate at $N_{\rm H,0} + K$, and `hydrogenation_summary["at_cap"]` flags boundary saturation: under the default parameters ($\Delta S^\ddagger = 55.6$, `anion_h_addition = "none"`), $\mathrm{C_{54}H_{18}}$ and $\mathrm{C_{96}H_{24}}$ remain completely unpinned by the cap everywhere (`at_cap` $\le 10^{-2}$ for $K = 4$ and $\le 1.8\times 10^{-7}$ for `"deep"`), whereas $\mathrm{C_{24}H_{12}}$ still reaches the cap in high-density shielded gas ($0.98$ at $K = 4$ and $0.44$ for `"deep"` at $K = 8$; {numref}`fig-hy-superh`). Equally critical, unattenuated **old-star optical light** below $5\,\mathrm{eV}$ (`Environment.optical_isrf = 1.0`) exceeds the $1.40\,\mathrm{eV}$ extra-H binding energy and keeps shielded PAHs from saturating: turning `optical_isrf = 0` at $n({\rm H}) = 10^2\,\mathrm{cm^{-3}}, G_0 = 0.03$ flips $\mathrm{C_{24}H_{12}}$ from $0.033$ to $0.864$ super-hydrogenated ({numref}`fig-hy-superh`). Because attenuated visible/NIR fields are caller inputs, any tabulated super-H predictions must record their assumed `optical_isrf` alongside `at_cap`.

:::{figure} ../../_static/pah_photophysics/05b-joint-superh/superh_share.png
:name: fig-hy-superh
:width: 100%
:alt: Super-hydrogenated share of C24H12, C54H18, and C96H24 vs G0 for andrews16 and deep chemistries at two densities with and without old-star light.

Super-hydrogenated share $\sum_{N_{\rm H} > N_{\rm H,0}} f$ vs. $G_0$ for `"andrews16"` ($K = 4$, top) and `"deep"` ($K = 8$, bottom) at $n({\rm H}) = 10^2$ and $10^4\,\mathrm{cm^{-3}}$ ($T = 100\,\mathrm{K}$, $n_e = 10^{-4}\,n({\rm H})$), with (solid) and without (dotted) solar-circle old-star light.
:::

For $3.4\,\mu\mathrm{m}$ vs. $3.3\,\mu\mathrm{m}$ diagnostics, `pycalima.pahchem.hydrogen_observables.ch_counts` tracks $N_{\rm CH,aro} = \max[\min(N_{\rm H}, N_{\rm H,0}) - \max(N_{\rm H} - N_{\rm H,0}, 0),\, 0]$ and $N_{\rm CH,ali} = N_{\rm H} - N_{\rm CH,aro}$ (i.e. $2j$ aliphatic $\mathrm{CH}$ until all aromatic H are consumed, matching {cite:t}`hy-Yang2020` Eq. 1–2 for edge sites). Two cautions apply: (i) `Population` currently radiates super-H states with the intact parent's IR modes, which preserves bolometric IR power but misses the $(N_{\rm H,0} - j)/N_{\rm H,0}$ dilution of the $3.3\,\mu\mathrm{m}$ band ($-33\%$ for $\mathrm{C_{24}H_{16}}$) and lacks charge-dependent $A_{3.4}/A_{3.3}$ band strengths ($1.98 \pm 0.60$ neutrals vs. $7.73 \pm 6.56$ cations; {cite:t}`hy-Yang2020`, {cite:t}`hy-Yang2023`)—where real isomer spectra are supplied, `BaselineModel` (`FamilyEmission`) uses genuine $\mathrm{CH_2}$ modes ({cite:t}`hy-BauschlicherRicca2014`, {cite:t}`hy-Demyk2026`); and (ii) any aliphatic PAHdb v4.00 record included directly in a library receives aromatic `h_even`/`h_odd` thresholds in `Population` (which warns once; {doc}`open-questions`).

## Comparison with published PDR models

No direct interstellar observable measures $N_{\rm H}$ cleanly on its own (since both methylated sidegroups and super-hydrogenated $\mathrm{CH_2}$ contribute at $3.4\,\mu\mathrm{m}$; {cite:t}`hy-Joblin1996`, {cite:t}`hy-Yang2020`, {cite:t}`hy-Chown2024`), and three widely cited hydrogenation models—{cite:t}`hy-Montillaud2013`, {cite:t}`hy-Andrews2016`, and {cite:t}`hy-Murga2020` / {cite:t}`hy-Murga2022`—disagree by **two to three orders of magnitude** in $G_0/n({\rm H})$ for circumcoronene ($\mathrm{C_{54}H_{18}}$). {numref}`fig-hy-model-comp` and {numref}`tbl-hy-ablation` dissect the exact physics driving these gaps under the benchmark {cite:t}`hy-Montillaud2013` Fig. 10 conditions ($n_{\rm H} = 1000\,\mathrm{cm^{-3}}, n({\rm H}) = 500\,\mathrm{cm^{-3}}, n_e = 0.14\,\mathrm{cm^{-3}}, T = 100\,\mathrm{K}$, Mathis/Draine UV field without old stars).

:::{figure} ../../_static/pah_photophysics/05a-hydrogenation/model_comparison.png
:name: fig-hy-model-comp
:width: 100%
:alt: Left, bare fraction f(NH=0) vs G0/n(H) for C54H18 and C24H12 across CALIMA, Andrews+16, Montillaud+13 module, Montillaud+13 Fig. 10, and Murga+20/22; right, step-by-step C54H18 decomposition of log10 G0 at 50% bare.

(a) Steady-state bare-skeleton fraction $f(N_{\rm H}=0)$ vs. $G_0 / n({\rm H})$ at $n_{\rm H} = 1000\,\mathrm{cm^{-3}}$ ($n({\rm H}) = 500\,\mathrm{cm^{-3}}, n_e = 0.14\,\mathrm{cm^{-3}}, T = 100\,\mathrm{K}$) comparing CALIMA (`charge_averaged` default and `joint`), CALIMA's re-implementations of {cite:t}`hy-Andrews2016` and {cite:t}`hy-Montillaud2013` (both `parent` and `stripped` mode conventions), the digitized $10/50/90\%$ contours of {cite:t}`hy-Montillaud2013` Fig. 10, and the $Z=+1$ crossover $R_{\rm loss} = k_{\rm add}$ from {cite:t}`hy-Murga2020` / {cite:t}`hy-Murga2022`. (b) Model-by-model decomposition of $\log_{10} G_0$ at $f(N_{\rm H}=0) = 0.5$ for $\mathrm{C_{54}H_{18}}$.
:::

:::{table} Model-by-model decomposition of $\mathrm{C_{54}H_{18}}$ $50\%$ bare-stripping threshold at $n({\rm H}) = 500\,\mathrm{cm^{-3}}, T = 100\,\mathrm{K}$ ($f(0)=0.5$, rather than intact $f(N_{\rm H,0})=0.5$ in {numref}`tbl-hy-sensitivity`), separating understood modelling choices from unexplained literature residuals.
:name: tbl-hy-ablation

| Model variant | $G_0$ at $f(0) = 0.5$ | $\log_{10} G_0$ | Offset $\Delta$ vs. default ($\mathrm{dex}$) | Attribution (understood choice vs. unexplained gap) |
|---|---:|---:|---:|---|
| CALIMA default (`"charge_averaged"`) | $50\,922$ | $4.707$ | $0.000$ | Baseline: {cite:t}`hy-West2018` RRKM, stripped $N_{\rm H,0}\dots N_{\rm H,0}-3$, $\mathrm{H_2}$ on, $1.4\times 10^{-10}$ cation add. |
| Switch to CALIMA `"joint"` ($K=0$, `dft_ladder`) | $49\,295$ | $4.693$ | $-0.014$ | Fixes minor AD accounting + shifts $-1\,\mathrm{H}$ EA ($+0.51\,\mathrm{eV}$) |
| CALIMA `"charge_averaged"`, `h2` loss disabled | $44\,156$ | $4.645$ | $-0.062$ | Minor: single-H radical step sets bare bottleneck above $10^4$ Habing |
| {cite:t}`hy-Andrews2016` module (`Andrews16Model`, PAHdb) | $38\,852$ | $4.589$ | $-0.118$ | Understood: $T_{\rm eff}$ Arrhenius (`4.6/4.1 eV`, no $\mathrm{C\text{--}H}$ $g_{\rm rxn}$) + parent modes broadly cancel |
| CALIMA with {cite:t}`hy-Montillaud2013` cation add. ($5\times 10^{-11}$) | $25\,498$ | $4.406$ | $-0.301$ | Understood: {cite:t}`hy-Montillaud2013` closed-shell cation rate applied to all cations slows H uptake $2.8\times$ when $\mathrm{C_{54}H_{18}}$ is ionised at $G_0 \sim 5\times 10^4$ (vs. $\times 0.97$ on intact $G_{0,1/2}$ at $n({\rm H})=100$ where it is mostly neutral) |
| `Montillaud13` module (`modes="parent"`, PAHdb) | $910$ | $2.959$ | $-1.748$ | Understood: {cite:t}`hy-Montillaud2013` inverse-Laplace radical rate ($3.2\,\mathrm{eV}$, $A_{\rm IL} = 6.8\times 10^{17}\,\mathrm{s^{-1}}$) is $\sim 2\text{–}6\times 10^3\times$ faster at $1000\,\mathrm{K}$, plus Mathis field & {cite:t}`hy-Malloci2007` $\sigma_{\rm abs}$ |
| `Montillaud13` module (`modes="stripped"`, sensitivity) | $209$ | $2.320$ | $-2.387$ | Note: stripped modes shrink $\rho(E)$ ($-0.639\,\mathrm{dex}$), though {cite:t}`hy-Montillaud2013` Sect. 3.7 specifies parent modes |
| Published {cite:t}`hy-Montillaud2013` Fig. 10 contour | $36.2$ | $1.558$ | $-3.149$ | **Unexplained $-1.40\,\mathrm{dex}$ residual** below `Montillaud13(parent)`: $E_{\rm th} = 17.0\,\mathrm{eV}$ ({cite:t}`hy-Montillaud2013` Sect. 6.1) vs. $19.5\,\mathrm{eV}$ (CALIMA PAHdb), pointing to {cite:t}`hy-Malloci2007` DFT modes or Monte Carlo $k_{\rm IR}(E)$ |

:::

Three critical insights emerge for interpreting literature differences:
1. **CALIMA vs. {cite:t}`hy-Montillaud2013` (`+3.13 dex` full-grid median offset on $\mathrm{C_{54}H_{18}}$):** Slightly over half of the logarithmic offset ($1.75\,\mathrm{dex}$ at $n({\rm H}) = 500\,\mathrm{cm^{-3}}$) comes from well-understood physics choices: {cite:t}`hy-Montillaud2013`'s inverse-Laplace $k_{\rm H}^{\rm odd}$ ($A_{\rm IL} = 6.8\times 10^{17}\,\mathrm{s^{-1}}$) is $\sim 2\text{–}6\times 10^3\times$ faster than {cite:t}`hy-West2018`'s $(3.16, 10)$ RRKM rate at $1000\,\mathrm{K}$, and their standard addition rates are lower ($9.3\times 10^{-11}\,\mathrm{cm^3\,s^{-1}}$ on even $\mathrm{C_{54}}$ cations, $5\times 10^{-11}$ on odd cations, and $0$ on neutrals in their standard model). The remaining **$-1.40\,\mathrm{dex}$ residual** puts Fig. 10 below `Montillaud13(modes="parent")` (with `Montillaud13(parent)` sitting $+1.62, +1.40, +1.15\,\mathrm{dex}$ above Fig. 10 across its $10, 50, 90\%$ contours), because PAHdb v4.00 modes put $\mathrm{C_{54}H_{18}}$'s $k_{\rm diss} = k_{\rm IR}$ threshold at $19.5\,\mathrm{eV}$ vs. $17.0\,\mathrm{eV}$ in {cite:t}`hy-Montillaud2013` Sect. 6.1—reflecting {cite:t}`hy-Malloci2007` DFT normal-mode sets or Monte Carlo $k_{\rm IR}(E)$ tables. For $\mathrm{C_{24}H_{12}}$, {cite:t}`hy-Montillaud2013` stay $99.3\text{–}99.5\%$ bare across the entire grid whereas CALIMA places $f(0) = 0.5$ at $G_0 = 5.71$ ($G_0/n({\rm H}) = 0.0114$, matching {cite:t}`hy-Andrews2016`'s $\approx 0.01\,n({\rm H})$ boundary).
2. **CALIMA vs. {cite:t}`hy-Andrews2016` ($\Delta \approx -0.12\,\mathrm{dex}$ in stripping threshold, larger in NGC 7023):** Across the same Fig. 10 grid, `Andrews16Model` gives nearly identical thresholds to CALIMA ($8.4$ vs. $5.7$ for $\mathrm{C_{24}H_{12}}$; $38\,852$ vs. $50\,922$ for $\mathrm{C_{54}H_{18}}$). In the NGC 7023 NW PDR, however, {cite:t}`hy-Andrews2016` Fig. 7 predicts $f(N_{\rm H}=16) \approx 0.19$ at $A_V = 0.05$ whereas both `Andrews16Model` (constructed literally from their Eqs. 3–8) and CALIMA keep $\mathrm{C_{54}H_{18}} \ge 97\%$ intact ($99.99\%$ in CALIMA). Reproducing their Fig. 7 requires an effective $\mathrm{H_2}$-loss rate $\sim 10^3\times$ larger than their printed Eq. 8 / Table B values—pointing to an ambiguity (likely how $k_{\rm IR}$ weights $G_n(T)$ near $T_i = 3\text{–}20\,\mathrm{K}$) that cannot be settled without their original code. Note also `Andrews16Model` drops {cite:t}`hy-Ling1995`'s reaction degeneracies ($g_{\rm rxn} = 10, 9, 4$) while keeping Ling's $\Delta S^\ddagger$, matching {cite:t}`hy-Andrews2016` as printed and reproducing their published Table B within $\sim 0.5\,\mathrm{dex}$ (and Fig. 6 to $0.06\text{–}0.25\,\mathrm{dex}$) only once ionising-photon heating is included (dropping ionising photons misses Table B by $-0.5$ to $-1.5\,\mathrm{dex}$).
3. **CALIMA vs. {cite:t}`hy-Murga2020` / {cite:t}`hy-Murga2022`:** In {cite:t}`hy-Murga2020`, solving continuous ODEs without integer $N_{\rm H}$ traps lets real-valued $N_{\rm H}$ drift slightly above $N_{\rm H,0}$ under Goumans addition and trigger their $2.0\,\mathrm{eV}$ super-H $\mathrm{C_2H_2}$ channel (by $\sim 10^{12}\times$ over normal rates); meanwhile in Model b of {cite:t}`hy-Murga2022` (5-bin H exchange), reproducing their Figshare trajectories requires correcting two printed formula mismatches (neutral addition $N_{\rm H,0}\times$ smaller than {cite:t}`hy-Murga2020`'s printed formula at low $T$, and ion normal addition divided by $N_{\rm C}$). Under calibrated SHIVA rates ($n({\rm H}) = 500\,\mathrm{cm^{-3}}, T = 100\,\mathrm{K}$), their intact H-loss rate crosses ion H addition ($R_{\rm loss} = k_{\rm add}$) at Mathis83 scale factor $\chi \approx 1.8\times 10^4$ for $\mathrm{C_{54}H_{18}}$ ($1.126$ Habing per $\chi$ unit gives $G_0/n({\rm H}) \approx 40.6$, sitting between CALIMA's intact midpoint $G_{0,1/2}/n({\rm H}) \approx 4\text{–}10$ and bare midpoint $G_0/n({\rm H}) = 102$; {numref}`fig-hy-model-comp`a), and $\chi \approx 3.2$ (`Z=+1`) to $220$ (`Z=0` time-averaged) for $\mathrm{C_{24}H_{12}}$.

## Tiered architecture for CALIMA and RAMSES

Because molecular PAH grain-size bins in hydromagnetic and radiative-transfer simulations carry carbon mass without a separate hydrogen mass fluid variable, CALIMA separates PAH hydrogenation into a **two-tier framework**:

- **Tier 1 — Fast cell-local equilibrium (galaxy-scale hydrodynamics and RAMSES):** Every cell evaluates the charge-averaged 1D chain (`"charge_averaged"`, {eq}`eq-hy-cut`–{eq}`eq-hy-kadd-deh`) directly in RAMSES and `Population`.
- **Tier 2 — Full 2D `(Z, N_H)` network, pre-tabulated grids, and time-dependent tracking (high-resolution PDRs and post-processing):** Whenever accuracy in $3.4\,\mu\mathrm{m}$ aliphatic features, $N_{\rm H}$-dependent thresholds, Eley–Rideal catalysis, or non-equilibrium advection matters, callers use `Population.joint_networks` (`"joint"`), observable weights `pycalima.pahchem.hydrogen_observables`, eigenvalue/piecewise time-integration diagnostics `pycalima.pahchem.hydrogen_tracking`, or 4D equilibrium lookup tables pre-computed from `"joint"` by `pycalima.pahchem.hydrogen_tables` across $(\log G_0, \log n({\rm H}), \log T, \log x_e)$ (carrying a strict parameter-hash header and `at_cap` flag, with super-H states emitting in $q = 0$). No live RAMSES module reads `hydrogen_tables`; RAMSES runs Tier 1 per cell.

:::{table} Error of cell-local equilibrium vs. time-dependent 2D integration (`hydrogen_tracking`) across benchmark ISM regimes.
:name: tbl-hy-tracking

| Environment & molecules | Cell-local equilibrium error | One-scalar $\langle N_{\rm H}\rangle$ closure | Physical settling timescale |
|---|---|---|---|
| $\mathrm{C_{54}H_{18}}, \mathrm{C_{96}H_{24}}$ across PDR fronts (NGC 7023, Orion Bar, Horsehead) & diffuse gas | $\le 0.002$ | $\le 0.002$ | $\sim 1\text{–}100\,\mathrm{yr}$ away from transition |
| $\mathrm{C_{24}H_{12}}$ in lit PDR fronts, diffuse WNM/CNM, Horsehead | $\le 0.02$ | $\le 0.005$ | $\sim 10\,\mathrm{yr}$ after $10\times$ $G_0$ step |
| Within factor $10$ of a PAH's own $G_{0,1/2}$ under rapid advection ($\lesssim 10^5\,\mathrm{yr}$) | $0.2\text{–}0.9$ (all-or-nothing lag) | Not improved (collapses intermediate distribution prematurely) | $\propto n({\rm H})^{-1}$ ($10^4\,\mathrm{yr}$ at $10$, $10^2\,\mathrm{yr}$ at $10^3$, $1\,\mathrm{yr}$ at $10^5\,\mathrm{cm^{-3}}$) |
| $\mathrm{C_{24}H_{12}}$ in deep shielded Orion Bar transition ($G_0/n({\rm H}) \approx 10^{-5}\text{–}10^{-3}$) | $0.2\text{–}0.5$ in super-H (up to $0.86$ if charge-eliminated) | $0.2\text{–}0.3$ | $10^4\text{–}3\times 10^4\,\mathrm{yr}$ (vs. hours for charge) |

:::

Two physical results established by `hydrogen_tracking` govern when Tier 2 is mandatory ({numref}`tbl-hy-tracking`): (i) near a transition front, hydrogenation behaves all-or-nothing at the slow multiphoton rate of the first H step ($10^3\text{–}10^5\,\mathrm{yr}$), so an equilibrium closure rebuilt from a single tracked scalar $\langle N_{\rm H}\rangle$ relaxes orders of magnitude too fast and offers no advantage over direct steady state unless full time-dependent integration is evolved; and (ii) in cold shielded gas ($G_0/n({\rm H}) \approx 10^{-5}\text{–}10^{-3}$), neutral H addition and ER abstraction outrun photoionisation/electron capture, breaking charge–hydrogenation decoupling by up to $0.86$ ($\mathrm{C_{24}H_{12}}$), $0.34$ ($\mathrm{C_{54}H_{18}}$), and $0.46$ ($\mathrm{C_{96}H_{24}}$) in the super-hydrogenated share and requiring either `"joint"` tables or full 2D networks.

## Parameters

All runtime knobs governing hydrogen kinetics live on `pycalima.pahchem.baseline.Params` ({numref}`tbl-hy-params`).

:::{table} Hydrogenation parameters on `Params`.
:name: tbl-hy-params

| Parameter | Default | Options | Source & Notes |
|---|---|---|---|
| `rate_form` | `"rrkm"` | `"arrhenius_te"` | `BaselineModel` only (`Population` raises on non-`"rrkm"`); effective-$T$ comparison mode |
| `h_even` | `(4.41, 12.0)` | $(E_0\,[\mathrm{eV}], \Delta S^\ddagger\,[\mathrm{J\,K^{-1}\,mol^{-1}}])$ | First H loss; {cite:t}`hy-West2018` $\mathrm{C_{24}H_{12}^+}$ (R20) |
| `h_odd` | `(3.16, 10.0)` | same | Radical second-H loss; {cite:t}`hy-West2018` mean $E_0$, chosen table mean $\Delta S^\ddagger$ |
| `h2` | `(4.58, 40.0)` | same | Direct $\mathrm{H_2}$ loss ($N_{\rm H} > N_{\rm solo}$); {cite:t}`hy-West2018` perylene$^+$ (R15) |
| `modes` | `"parent"` | `"stripped"` | `BaselineModel` only (`Population` always strips $N_{\rm H,0} \dots N_{\rm H,0}-3$) |
| `addition_cation` | $1.4\times 10^{-10}$ | float ($\mathrm{cm^3\,s^{-1}}$) | {cite:t}`hy-Betts2006` $\mathrm{C_{24}H_{12}^+}$ at $298\,\mathrm{K}$ |
| `addition_neutral_scale` | `1.0` | float | Sensitivity multiplier on $0.07\,\sigma_{\rm geo}\bar v_{\rm H}$ ({cite:t}`hy-Andrews2016`) |
| `associative_detachment` | `"dehydrogenated"` | `"all"` | AD below $N_{\rm H,0}$ (`"dehydrogenated"`) vs. all $N_{\rm H}$ (`"all"`, `exp[-max(EA - D, 0)/kT]`, lower-bound $D = 1.40\,\mathrm{eV}$ in `"joint"`) |
| `loss_products` | `"sequential"` | `"cold"` | Sequential multi-H cascade (both chains; the default since clean-up topic 8) vs. discarding the residual energy |
| `loss_ker` | `"klots"` | `"zero"`, float ($\mathrm{eV}$) | Kinetic energy release per H/$\mathrm{H_2}$ step in `"sequential"` mode |
| `hydrogen_chain` | `"charge_averaged"` | `"joint"` | 1D decoupled chain vs. coupled 2D $(Z, N_{\rm H})$ network |
| `superh_levels` | `4` | $0 \dots 24$ | Super-H ladder height $K$ (`"joint"` only; `"andrews16"` default $K=4$) |
| `superh_chemistry` | `"andrews16"` | `"deep"` | Default $+4$ chemistry vs. Boschman/Cazaux barriers + multi-H loss |
| `threshold_shifts` | `"dft_ladder"` | `"andrews16"`, `"none"` | B3LYP $\Delta$SCF $1/\sqrt{N_{\rm C}}$ laws (`"joint"` default) vs. $+0.1\,\mathrm{eV}$ IPs or fixed |
| `ip_shift_per_h` | `0.1` | float ($\mathrm{eV}$) | Used only when `threshold_shifts = "andrews16"` |
| `anion_h_addition` | `"none"` | `"as_neutral"`, `"scaled"` | Anion H uptake above $N_{\rm H,0}$ (`"joint"` only; unmeasured) |
| `addition_cation_superh` | `None` | float ($\mathrm{cm^3\,s^{-1}}$) | Defaults to `addition_cation` (Montillaud/Murga bracket: $10^{-12}$) |
| `superh_cation_kept` | `"boschman12"` | `"boschman15"`, `"andrews16"` | Measured $72, 43\,\mathrm{meV}$ cation barriers at $+2, +4$ (`"joint"`) |
| `superh_magic_barriers` | `"cazaux16"` | `"boschman15"` | Closed-shell cation magic barriers at $+6, +12, +18$ (`"deep"`) |
| `superh_anion_barriers` | `"neutral"` | `"cation"` | Anion barrier parity under non-`"none"` `anion_h_addition` |
| `superh_carbon_loss` | `"none"` | `"murga22"` | Opt-in super-H $\mathrm{C_2H_2}$ bracket ({cite:t}`hy-Murga2022` yield fit) |
| `h_superh_e0` | `(1.40, 1.55)` | $(Z \le 0,\ Z > 0)$ ($\mathrm{eV}$) | Flat extra-H loss $E_0$ ({cite:t}`hy-Andrews2016` / {cite:t}`hy-BauschlicherRicca2014`) |
| `h_superh_ds` | `55.6` | float ($\mathrm{J\,K^{-1}\,mol^{-1}}$) | Extra-H activation entropy ({cite:t}`hy-Andrews2016` / {cite:t}`hy-Ling1995` vs. `20.9` bracket) |
| `eley_rideal_a2` | `0.06` | float ($\text{\AA}^2$) | ER cross section ({cite:t}`hy-Mennella2012` vs. $\ge 0.45$ gas phase {cite:t}`hy-Foley2018`) |
| `eley_rideal_norm` | `"molecule"` | `"aliphatic_site"` | Per-molecule vs. $2j$ per-site scaling (`"andrews16"` chemistry) |
| `recombination_dissociation` | `True` | `False` | Route electron-capture heat into H/$\mathrm{H_2}$ dissociation ({doc}`charge-balance`) |

:::

## Validation

CALIMA's hydrogenation physics is anchored against four observational and laboratory benchmarks, with unresolved gaps tracked in {doc}`open-questions`:

1. **Unimolecular RRKM rates (hydrogenation invariant suite, {cite:t}`hy-West2018` ESI):** With $g_{\rm rxn} = N_{\rm H}$, `rates.rrkm` reproduces iPEPICO curves to $1.00\times$ for pyrene$^+$ ($g_{\rm rxn} = 10$), reproduces $\Delta S^\ddagger$ to $10^{-6}$, and matches canonical TST to $0.27\%$; on coronene$^+$ ($g_{\rm rxn} = 12$), $k = 10^4\,\mathrm{s^{-1}}$ occurs within $+0.38\,\mathrm{eV}$ of the ESI curve ($+0.28\,\mathrm{eV}$ from Table 1's rounded $E_0 = 4.41$ vs. $4.34\,\mathrm{eV}$ fit and $+0.10\,\mathrm{eV}$ from PAHdb vs. DFT modes). Lamp and storage-ring multi-photon benchmarks confirm complete H stripping prior to carbon loss in $\mathrm{C_{24}H_{12}^+}$, $\mathrm{C_{60}H_{22}^+}$, and $\mathrm{C_{66}H_{26}^+}$ ({cite:t}`hy-Ekern1997`, {cite:t}`hy-Ekern1998`, {cite:t}`hy-Zhen2014`) and ionisation dominance for $\mathrm{C_{42}H_{18}^+}$ at $20\,\mathrm{eV}$ ({cite:t}`hy-Zhen2015`, {cite:t}`hy-Jochims1994`), while {cite:t}`hy-Castellanos2018` demonstrates that H-roaming $\mathrm{H_2}$ loss becomes essential for $N_{\rm C} \ge 32$.
2. **H-addition, ER abstraction, and $N_{\rm H}$-threshold measurements:** Cation rates match {cite:t}`hy-Betts2006` ($1.4\times 10^{-10}\,\mathrm{cm^3\,s^{-1}}$ at $298\,\mathrm{K}$) and {cite:t}`hy-Boschman2012` measured barriers ($72 \pm 6$, $43 \pm 8\,\mathrm{meV}$); dehydrogenated anions follow {cite:t}`hy-Demarais2012` ($7.8\times 10^{-10}\,\mathrm{cm^3\,s^{-1}}$ associative detachment); `threshold_shifts = "dft_ladder"` clamps below $N_{\rm C} = 24$ to $\mathrm{C_{24}H_{12}}$'s $-1.29\,\mathrm{eV}$ IP drop (within $0.28\,\mathrm{eV}$ of 1-hydronaphthyl's measured $-1.57\,\mathrm{eV}$ value; {cite:t}`hy-Sebree2010`), matches held-out PAHdb DFT molecules to $0.15\,\mathrm{eV}$ rms ({cite:t}`hy-Klaerke2013`, {cite:t}`hy-Jensen2019` also corroborate even-$N_{\rm H}$ shell stability). ER abstraction at $0.06\,\text{\AA}^2$ matches {cite:t}`hy-Mennella2012` film measurements and {cite:t}`hy-Andrews2016` Eq. 9 to $0.05\%$ across $50\text{–}2000\,\mathrm{K}$, though gas-phase {cite:t}`hy-Foley2018` remains $\ge 7.5\times$ larger.
3. **Interstellar $3.4/3.3\,\mu\mathrm{m}$ observational upper limits:** Observed ratios ($0.12$ median, {cite:t}`hy-Yang2020`; $0.04\text{–}0.18$ in Orion Bar PDRs4All NIRSpec templates, {cite:t}`hy-Peeters2024`, {cite:t}`hy-Schroetter2024`) constrain super-hydrogenated carbon to $\langle N_{\rm H}\rangle/N_{\rm H,0} - 1 \lesssim 0.04\text{–}0.09$. Joint CALIMA predictions in lit PDR gas give $+0.009$ ($\mathrm{C_{54}H_{18}}$) and $+0.006$ ($\mathrm{C_{96}H_{24}}$) in NGC 7023 and $+4\times 10^{-4}$ in the Orion Bar—below the observational ceiling.
4. **Solver & conservation invariants (hydrogenation & joint-network invariant suites):** Chain solvers (`numba`, `_chain_exact`, and 2D GTH) agree with 60–200-digit `mpmath` solutions to $\le 3.5\times 10^{-12}$ (1D) and $\le 1.4\times 10^{-14}$ (2D), steady-state H budgets ({eq}`eq-hy-hbudget`, {eq}`eq-hy-erbudget`) close to $\le 4\times 10^{-15}$, `f_mix` electron budgets close to $\le 1.1\times 10^{-15}$, and `joint` with $K=0$ reproduces `charge_averaged` to $\le 2\times 10^{-4}$.

## References

:::{bibliography}
:filter: docname in docnames
:style: plain
:keyprefix: hy-
:labelprefix: hy-
:::
