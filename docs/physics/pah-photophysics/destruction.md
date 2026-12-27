(pah-photophysics-destruction)=
# Carbon-skeleton loss and destruction

Hydrogen stripping ({doc}`hydrogenation`) leaves the carbon framework intact. A polycyclic aromatic hydrocarbon (PAH) leaves its size bin in CALIMA only when the carbon skeleton itself is altered—via acetylene ($\mathrm{C_2H_2}$) elimination from hydrogenated ions, unimolecular $\mathrm{C}/\mathrm{C_2}/\mathrm{C_3}$ sublimation or fullerene folding from bare skeletons ($N_{\rm H} = 0$), Coulomb explosion or $\mathrm{C^+}$ field/barrier emission past the molecule's top charge $Z_{\rm top}$, or cosmic-ray and hot-gas nuclear knockouts ({doc}`energetic-particles`). CALIMA counts one **event** whenever a molecule leaves the bin, so the chemical destruction timescale of a species is the reciprocal of its total event rate.

This page documents every carbon-skeleton destruction channel in `pycalima.pahchem.population`, `pycalima.pahchem.baseline`, `pycalima.pahchem.impact`, and `pycalima.models.dust_charge.disruption`: the microcanonical and Coulomb barriers, the bare-skeleton infrared cooling laws and their density-functional-theory (DFT) scatter, the optional bare-skeleton recurrent fluorescence channel, the fullerene folding threshold and cavity stripping regime of $\mathrm{C_{66}H_{20}}$, the RAMSES table exporter (`pycalima.pahchem.export_pah_tables`), and the literature benchmarks.

::::{table} Notation used on this page
:name: tbl-de-symbols

| Symbol | Meaning | Units |
|---|---|---|
| $N_{\rm C}$ | Carbon atom count of the parent skeleton | dimensionless |
| $N_{\rm H},\;N_{\rm H,0}$ | Instantaneous and intact-parent hydrogen atom counts | dimensionless |
| $N_{\rm quartet},\;N_{\rm ring}$ | Quartet edge hydrogens and catacondensed end rings ($N_{\rm ring} = N_{\rm quartet}/4$) | dimensionless |
| $Z$ | Integer molecular charge state ($Z \in [-1, Z_{\rm top}]$) | dimensionless |
| $Z_{\rm top}$ | Maximum surviving integer charge state | dimensionless |
| $q_{\rm th}$ | Thermodynamic Coulomb instability threshold per carbon atom ($0.2$) | dimensionless |
| $x_{\rm f},\;x_{\rm em}$ | Continuous fracture and ion-emission charge ceilings | dimensionless |
| $\Sigma_{\rm ts}(a),\;\Sigma_\infty,\;\Sigma_{\rm id}$ | Size-dependent, bulk, and ideal tensile strengths | $\mathrm{erg\,cm^{-3}}$ |
| $a_S,\;p_S$ | Tensile-strength transition radius and steepness exponent | $\mathrm{cm},\;\mathrm{dimensionless}$ |
| $\mathcal{E}_\infty,\;V_{\rm st},\;e$ | Macroscopic ion field-emission field, $\mathrm{V\,statV^{-1}}$ conversion, and elementary charge | $\mathrm{V\,cm^{-1}},\;\mathrm{V\,statV^{-1}},\;\mathrm{statC}$ |
| $c_{\rm em}$ | Molecular ion-emission coefficient calibrated to $\mathrm{C_{60}}$ ($1.81$) | dimensionless |
| $a_{\rm PAH}$ | Equivalent parent sphere radius at $\varrho_{\rm PAH} = 2.24\,\mathrm{g\,cm^{-3}}$ | $\mathrm{cm}$ |
| $a_{\rm em}$ | Radius of $N_{\rm C}$ atoms used in the ion-emission term ($\equiv a_{\rm PAH}$ for carbon) | $\mathrm{cm}$ |
| $\varrho_{\rm PAH}$ | Reference carbon-skeleton mass density ($2.24\,\mathrm{g\,cm^{-3}}$) | $\mathrm{g\,cm^{-3}}$ |
| $E,\;E_0,\;E_0^{\rm H}$ | Internal vibrational energy, channel barrier, and intact-ladder H-loss barrier | $\mathrm{eV}$ |
| $\Delta E,\;k_F,\;f_{\rm osc}$ | Effective bare-RF transition energy, rate constant, and oscillator strength | $\mathrm{eV},\;\mathrm{s^{-1}},\;\mathrm{dimensionless}$ |
| $D_{\rm C_2H_2}$ | Measured pyrene$^+$ $\mathrm{C_2H_2}$-loss dissociation energy ({cite:t}`de-Wolf2016`) | $\mathrm{eV}$ |
| $\mathrm{IE}(\mathrm{H}),\;\mathrm{IP}(Z-1 \to Z)$ | Atomic hydrogen ionisation energy ($13.598\,\mathrm{eV}$) and calibrated ionisation threshold | $\mathrm{eV}$ |
| $D_{\rm H^+},\;B_{\rm H^+},\;E_0^{\rm H^+}$ | Thermodynamic proton-loss energy, Coulomb barrier, and effective barrier | $\mathrm{eV}$ |
| $h$ | Planck's constant | $\mathrm{eV\,s}$ |
| $\rho(E),\;N^\ddagger_{\rm ch}$ | Vibrational density of states and channel transition-state sum of states | $\mathrm{eV^{-1}},\;\mathrm{dimensionless}$ |
| $g_{\rm rxn},\;\Delta S^\ddagger$ | Reaction-path degeneracy and $1000\,\mathrm{K}$ activation entropy | $\mathrm{dimensionless},\;\mathrm{J\,K^{-1}\,mol^{-1}}$ |
| $\nu_s,\;A_s$ | Vibrational mode frequency ($\mathrm{Hz}$) and Einstein coefficient ($s$ index) | $\mathrm{Hz},\;\mathrm{s^{-1}}$ |
| $A_{\rm IL}$ | Inverse-Laplace Arrhenius pre-exponential factor | $\mathrm{s^{-1}}$ |
| $k_{\rm ch},\;k_{\rm C_2H_2},\;k_{\rm sub},\;k_{\rm RF},\;k_{\rm IR}$ | Channel, $\mathrm{C_2H_2}$, sublimation, RF, and IR photon emission rates | $\mathrm{s^{-1}}$ |
| $k_{\rm C,tot}$ | Total bare carbon sublimation rate ($k_{\rm C} + k_{\rm C_2} + k_{\rm C_3}$) | $\mathrm{s^{-1}}$ |
| $R_{\rm IR}(N_{\rm C}, Z)$ | Stripped-parent to bare-skeleton $800\,\mathrm{K}$ IR power multiplier | dimensionless |
| $f(Z, N_{\rm H}=0),\;r_{\rm C}(Z),\;k_{\mathrm{C_2}}$ | Bare state fraction, bare C-atom loss rate, and exported $\mathrm{C_2}$-unit rate | $\mathrm{dimensionless},\;\mathrm{s^{-1}},\;\mathrm{s^{-1}}$ |
::::

## Channel overview

Six microscopic processes act on a PAH bin inside CALIMA, governed by its hydrogen count $N_{\rm H}$, charge $Z$, edge topology, and external radiation or particle environment ({numref}`tbl-de-channels`). Photons limited to the neutral-gas Lyman cutoff ($h\nu \le 13.6\,\mathrm{eV}$) cannot charge a PAH beyond $Z_{\rm top}$, so only the first four rows operate in benign photodissociation regions (PDRs) and the diffuse interstellar medium (ISM); extreme-ultraviolet (EUV), X-ray, and hot-gas environments ({doc}`photoionisation`, {doc}`energetic-particles`) activate Coulomb destruction and ballistic knockouts.

::::{table} Carbon-skeleton and proton-emission channels tracked in CALIMA
:name: tbl-de-channels

| Channel | Active species and conditions | Event? | $\Delta N_{\rm C}$ | Output key |
|---|---|---|---|---|
| $\mathrm{C_2H_2}$ elimination | Cations and higher charges ($Z \ge +1,\;N_{\rm H} \ge 2$); end-ring or pericondensed barrier | Yes | $2$ | `"C2H2"` |
| $\mathrm{C}$, $\mathrm{C_2}$, $\mathrm{C_3}$ sublimation | Bare carbon skeletons ($N_{\rm H} = 0$) | Yes | $1,\,2,\,3$ | `"C"`, `"C2"`, `"C3"` |
| Fullerene folding | Bare flakes with $N_{\rm C} \ge 66$ ($N_{\rm H} = 0$) | Yes | $0$ | `"fold"` |
| Proton emission | H-bearing cations ($Z \ge +1,\;N_{\rm H} \ge 1$) | No | $0$ (moves $Z \to Z-1$, $N_{\rm H} \to N_{\rm H}-1$) | `"Hp"` (in `loss_rates`) |
| Coulomb explosion / $\mathrm{C^+}$ loss | Steps above $Z_{\rm top}$ in EUV, X-rays, or hot gas | Yes | $N_{\rm C}$ (explosion) or $1$ ($\mathrm{C^+}$) | `"explosions"`, `"Cp"` (`"Cp_atoms"`) |
| Cosmic-ray and hot-gas passages | All $(Z, N_{\rm H})$ states under energetic particles | Yes | $1$ (knockout) or $N_{\rm C}$ (multifragmentation) | `"knockout"`, `"cr_beyond"`, `"hot_beyond"` |
::::

Because H and $\mathrm{H_2}$ losses possess lower barriers than $\mathrm{C\text{--}C}$ cleavage, an excited hydrogenated PAH sheds peripheral hydrogens before fragmenting its carbon backbone—except in species containing catacondensed end rings, where quartet $\mathrm{C_2H_2}$ elimination competes directly with H loss ({numref}`fig-de-kofe`). Every statistical dissociation rate in this chapter is evaluated microcanonically as a function of internal energy $E$ on the same energy grid as hydrogen loss ({doc}`hydrogenation`),

$$
k_{\rm IR}(E) = \sum_s A_s \sum_{v \ge 1} \frac{\rho(E - v h \nu_s)}{\rho(E)},
$$ (eq-de-kir)

where $k_{\rm IR}(E)$ ($\mathrm{s^{-1}}$) is the microcanonical IR photon emission rate ({cite:t}`de-Montillaud2013`, {eq}`eq-mc-kir` in {doc}`molecules-cascade`). Steady-state channel rates average $k_{\rm ch}(E)$ over the multiphoton cascade distribution $P(E; G_0)$ ({eq}`eq-mc-master` in {doc}`molecules-cascade`) plus single-deposit heating yields (`Population.destruction_rates`) from electron capture, charge transfer, and particle collisions.

::::{figure} ../../_static/pah_photophysics/06-destruction/k_of_E.png
:name: fig-de-kofe
:width: 100%
:alt: Microcanonical rates against internal energy for three cations and three bare skeletons compared with IR photon emission.

Microcanonical dissociation rates $k_{\rm ch}(E)$ and IR photon emission rate $k_{\rm IR}(E)$ ({eq}`eq-de-kir`, black) against internal vibrational energy $E$. *Top row:* Cations of $\mathrm{C_{22}H_{14}}$ (catacondensed end ring), $\mathrm{C_{24}H_{12}}$, and $\mathrm{C_{54}H_{18}}$ (pericondensed), showing $\mathrm{H}$, $\mathrm{H_2}$, $\mathrm{C_2H_2}$, and $\mathrm{H^+}$ channels. *Bottom row:* Bare skeletons of $\mathrm{C_{24}}$, $\mathrm{C_{66}}$, and $\mathrm{C_{96}}$ (NASA Ames PAHdb v4.00 modes), showing $\mathrm{C}$, $\mathrm{C_2}$, $\mathrm{C_3}$ sublimation and folding. Dotted grey lines mark the $k_{\rm C,tot}(E) = k_{\rm IR}(E)$ crossings reported by {cite:t}`de-Montillaud2013` ($15$, $37$, and $54\,\mathrm{eV}$); dashed red lines mark CALIMA's crossings ($15.4$, $36.8$, and $52.7\,\mathrm{eV}$).
::::

::::{admonition} Extra: Why bare C-loss thresholds match Montillaud et al. (2013) while full-PAH lifetimes diverge
:class: calima-extra

On bare skeletons, CALIMA's $k_{\rm C,tot}(E) = k_{\rm IR}(E)$ crossover energies ($15.4$, $36.8$, and $52.7\,\mathrm{eV}$ for $\mathrm{C_{24}}$, $\mathrm{C_{66}}$, and $\mathrm{C_{96}}$, where $k_{\rm C,tot} = k_{\rm C} + k_{\rm C_2} + k_{\rm C_3}$) agree with {cite:t}`de-Montillaud2013` ($15$, $37$, and $54\,\mathrm{eV}$) to within $3\%$. Once full hydrogenation chains are active, however, steady-state lifetimes diverge sharply under the standard Kurucz $40\,000\,\mathrm{K}$ PDR benchmark (cut at $13.6\,\mathrm{eV}$, $T = 500\,\mathrm{K}$) for three quantitative reasons:

1. **The $+3\,\mathrm{dex}$ H-stripping offset in the hydrogenation chain:** As shown in {doc}`hydrogenation`, the {cite:t}`de-West2018` H-loss barriers keep compact $N_{\rm C} \ge 54$ PAHs nearly $100\%$ hydrogenated across diffuse and moderate PDR fields where {cite:t}`de-Montillaud2013`'s faster H-loss rates already strip molecules bare. At NGC 7023 $25''$ ($G_0 = 2600$, $n({\rm H}) = 2\times 10^4\,\mathrm{cm^{-3}}$), $\mathrm{C_{24}H_{12}}$ is $92.8\%$ bare (lifetime $7.02\,\mathrm{yr}$), whereas $f(N_{\rm H} = 0)$ drops to $1.63\times 10^{-38}$ for $\mathrm{C_{54}H_{18}}$ and $5.44\times 10^{-58}$ for $\mathrm{C_{66}H_{20}}$.
2. **Cage folding dominates over carbon sublimation on bare flakes at $N_{\rm C} \ge 66$:** For bare neutral $\mathrm{C_{66}}$ ($Z = 0$), the bare folding rate rises from $2.22\times 10^{-9}\,\mathrm{s^{-1}}$ at $25''$ ($G_0 = 2600$) to $1.01\times 10^{-5}\,\mathrm{s^{-1}}$ ($1.14\,\mathrm{d}$, or $1.10\times 10^{-5}\,\mathrm{s^{-1}}$ / $1.05\,\mathrm{d}$ when charge-weighted) at $5''$ ($G_0 = 2\times 10^5$), outpacing bare carbon sublimation ($1.59\times 10^{-19}$ and $2.05\times 10^{-15}\,\mathrm{s^{-1}}$) by factors of $1.40\times 10^{10}$ and $4.94\times 10^9$. In the full-PAH steady state at $5''$ ($n({\rm H}) = 10^4\,\mathrm{cm^{-3}}$), $f(N_{\rm H} = 0) = 1.79\times 10^{-6}$ weights that bare folding rate down to `"fold"` $= 1.97\times 10^{-11}\,\mathrm{s^{-1}}$ ($\tau = 1609\,\mathrm{yr}$).
3. **Direct pericondensed $\mathrm{C_2H_2}$ elimination:** Whenever $f(N_{\rm H} = 0)$ is exponentially suppressed, the cation $\mathrm{C_2H_2}$ channel ($7.86 / 7.05\,\mathrm{eV}$) sets the total destruction floor—for example, $1.86\times 10^{-20}\,\mathrm{s^{-1}}$ (lifetime $1.70\times 10^{12}\,\mathrm{yr}$) for $\mathrm{C_{66}H_{20}}$ and $1.18\times 10^{11}\,\mathrm{yr}$ for $\mathrm{C_{54}H_{18}}$ at $25''$, compared with the $f(N_{\rm H}=0)$-suppressed `"fold"` contribution of $1.00\times 10^{-66}\,\mathrm{s^{-1}}$.
::::

## Acetylene ($\mathrm{C_2H_2}$) elimination

CALIMA computes $\mathrm{C_2H_2}$ loss using the exact microcanonical Rice–Ramsperger–Kassel–Marcus (RRKM) transition-state kernel ({eq}`eq-hy-rrkm` in {doc}`hydrogenation`),

$$
k_{\rm C_2H_2}(E) = g_{\rm rxn}\,\frac{N^\ddagger_{\rm C_2H_2}(E - E_0)}{h\,\rho(E)},
$$ (eq-de-c2h2-rrkm)

where $g_{\rm rxn}$ is the dimensionless reaction-path degeneracy, $h$ is Planck's constant ($\mathrm{eV\,s}$), $\rho(E)$ is the reactant's Beyer–Swinehart harmonic vibrational density of states ($\mathrm{eV^{-1}}$), and $N^\ddagger_{\rm C_2H_2}(E - E_0)$ is the transition-state sum of states obtained by removing a $\mathrm{C\text{--}C}$ skeletal stretch at $1600\,\mathrm{cm^{-1}}$ as the reaction coordinate and uniformly scaling the five lowest remaining normal-mode frequencies to match the target $1000\,\mathrm{K}$ activation entropy $\Delta S^\ddagger$.

Acetylene elimination is restricted to **positively charged states ($Z \ge +1$) holding at least two hydrogens ($N_{\rm H} \ge 2$)**; $N_{\rm H} = 1$ cannot eliminate $\mathrm{C_2H_2}$, and no channel is applied to neutrals or anions because photoexcitation experiments on neutral benzene, 1-naphthol, and azulene at $193\,\mathrm{nm}$ yield H loss rather than $\mathrm{C_2H_2}$ cleavage ({cite:t}`de-West2018`). Every $\mathrm{C_2H_2}$ loss removes $2$ carbon atoms and counts as $1$ destruction event (yielding $\mathrm{C}_{N_{\rm C}-2}\mathrm{H}_{N_{\rm H}-2}$). Two mutually exclusive structural regimes govern $k_{\rm C_2H_2}(E)$ ({numref}`tbl-de-c2h2-params`).

::::{table} Parameters for $\mathrm{C_2H_2}$ elimination (`loss_extras` in `pycalima.pahchem.population`)
:name: tbl-de-c2h2-params

| Regime | Species (`quartet` edge H) | $E_0$ ($\mathrm{eV}$) | $\Delta S^\ddagger$ ($\mathrm{J\,K^{-1}\,mol^{-1}}$) | $g_{\rm rxn}$ | Literature bracket and status |
|---|---|---|---|---|---|
| End-ring (`Params.c2h2_loss`) | $N_{\rm quartet} > 0$, $Z \ge +1$, $N_{\rm H} \ge 2$ | $4.50$ | $53.6$ ($+12.8\,\mathrm{eu}$) | $\tfrac{1}{2}\,N_{\rm ring}$ ($N_{\rm ring} = N_{\rm quartet}/4$) | {cite:t}`de-Ling1998` anthracene$^+$; phenanthrene$^+$ $3.99\,\mathrm{eV}$ ($19\text{–}52\times$ faster); {cite:t}`de-West2018` $2.6\text{–}5.2\,\mathrm{eV}$ ($N_{\rm C} \le 16$) |
| Pericondensed ($Z = +1$, `Params.c2h2_peri`) | $N_{\rm quartet} = 0$, $Z = +1$, $N_{\rm H} \ge 2$ | $7.86$ | $53.6$ | $1$ | {cite:t}`de-Trinquier2017b` Table 9 coronene$^+$; pyrene$^+$ $7.35\,\mathrm{eV}$; {cite:t}`de-Wolf2016` $D_{\rm C_2H_2} = 6.3\,\mathrm{eV}$ |
| Pericondensed ($Z \ge +2$, `Params.c2h2_peri`) | $N_{\rm quartet} = 0$, $Z \ge +2$, $N_{\rm H} \ge 2$ | $7.05$ | $53.6$ | $1$ | {cite:t}`de-Trinquier2017b` Table 9 coronene$^{2+}$; pyrene$^{2+}$ $6.93\,\mathrm{eV}$ |
::::

### End-ring and deep-state $\mathrm{C_2H_2}$ loss

Catacondensed molecules carrying quartet-hydrogenated outer rings ($N_{\rm ring} = N_{\rm quartet}/4$ end rings) lose carbon via the anthracene$^+$ parameters of {cite:t}`de-Ling1998`: $E_0 = 4.50\,\mathrm{eV}$, $\Delta S^\ddagger = 53.6\,\mathrm{J\,K^{-1}\,mol^{-1}}$, and path degeneracy $g_{\rm rxn} = \tfrac{1}{2}\,N_{\rm ring}$ (reproducing $g_{\rm rxn} = 1$ for anthracene's two outer rings). Carrying a local small-cation barrier ($N_{\rm C} = 14\text{–}16$) uniformly to arbitrarily large end-ring PAHs and to $Z \ge +2$ dications (whose laboratory $\mathrm{C_2H}_x^+$ channels are dominated by charge separation) is a major model assumption.

Because partially dehydrogenated molecules retain their intact end rings or pericondensed cores until $N_{\rm H} < 2$, intermediate dehydrogenation states $N_{\rm H} = 2 \dots N_{\rm H,0} - 4$ keep the same $E_0$ and $\Delta S^\ddagger$ evaluated on their own stripped-skeleton vibrational modes and cached in dedicated deep-state tables (`Population.prepare_deep`). Using the intact or nearest shallow-state rate instead of each state's own stripped modes produces errors up to a factor of $15$. Continuous-field rates use the exact deep tables directly; secondary heating deposits not covered by the deep-state yield grid fall back to the same-parity shallow response ($N_{\rm H,0}-2$ or $N_{\rm H,0}-3$).

### Pericondensed cations

Compact pericondensed PAHs lack quartet rings and experience a direct $\mathrm{C_2H_2}$ elimination barrier $2\text{–}3\,\mathrm{eV}$ above H loss, proceeding via four-membered-ring transition states calculated at DFT level by {cite:t}`de-Trinquier2017b` ($E_0 = 7.86\,\mathrm{eV}$ for coronene$^+$, $7.05\,\mathrm{eV}$ for coronene$^{2+}$; {numref}`tbl-de-c2h2-params`). At $1500\text{–}2000\,\mathrm{K}$ this rate is $\sim 10^{-5}\text{–}10^{-4}$ of H loss; for $\mathrm{C_{24}H_{12}^+}$ it crosses $k_{\rm IR}(E)$ at $22.8\,\mathrm{eV}$ against $11.6\,\mathrm{eV}$ for H loss (top-middle panel of {numref}`fig-de-kofe`).

Experimental support for direct vs. post-stripping $\mathrm{C_2H_2}$ loss in compact cations remains mixed: {cite:t}`de-West2018` and storage-ring measurements by {cite:t}`de-Wolf2016` ($D_{\rm C_2H_2} = 6.3\,\mathrm{eV}$) detect $\mathrm{C_2H_2}$ elimination from pyrene$^+$, whereas {cite:t}`de-Ekern1998` observe pure H stripping from pyrene$^+$ through coronene$^+$, {cite:t}`de-Panchagnula2024` observe H loss and carbon-cluster fragmentation in coronene cations while {cite:t}`de-Hrodmarsson2023` show dicoronylene stripping to bare $\mathrm{C_{48}^+}$ before backbone loss, and {cite:t}`de-OmontBettinger2025` find no direct $\mathrm{C_2H_2}$ loss above $N_{\rm C} \approx 50$. In CALIMA, `Params.c2h2_peri` is enabled by default using coronene's barriers, $\Delta S^\ddagger = 53.6\,\mathrm{J\,K^{-1}\,mol^{-1}}$ (a likely upper bound given the tighter cyclic transition state), $g_{\rm rxn} = 1$, and no $N_{\rm C}$ or $N_{\rm H}$ scaling. It governs the survival lifetime of large compact PAHs whenever $f(N_{\rm H} = 0)$ is negligible (for instance, $\mathrm{C_{66}H_{20}}$ at $25''$ in NGC 7023).

## The bare skeleton ($N_{\rm H} = 0$)

Once a molecule sheds its last hydrogen ($N_{\rm H} = 0$), H-loss cooling vanishes and only infrared radiative relaxation, optical recurrent fluorescence (if enabled), carbon-cluster sublimation ($\mathrm{C}$, $\mathrm{C_2}$, $\mathrm{C_3}$), and fullerene folding ($N_{\rm C} \ge 66$) compete. The continuous-field destruction rate per bare molecule is weighted by the bare population fraction $f(Z, N_{\rm H} = 0)$ from the hydrogenation solver ({doc}`hydrogenation`), while energetic single deposits can also push a stripped molecule over the carbon-loss barrier before cooling.

### Infrared cooling and the origin of PAHdb scatter

Wherever NASA Ames PAHdb v4.00 ({cite:t}`de-Ricca2025`) provides any bare carbon cluster entry for a molecule's carbon graph (currently $204$ bare neutrals spanning $N_{\rm C} = 14\text{–}34$ plus the bare skeletons of $\mathrm{C_{54}}$ at $Z = 0, +1$, $\mathrm{C_{66}}$ at $Z = 0, +1$, and $\mathrm{C_{96}}$ UIDs 708–710 at $Z = 0, +1, +2$), `population.bare_species` selects that bare entry at $Z$ or, when that specific charge was not computed, the nearest available charge on the same bare graph (for example, cations of the $14\text{–}34$-carbon skeletons take their neutral bare spectrum). When no PAHdb bare entry exists for the skeleton at all, CALIMA strips all H atoms from the charge-$Z$ parent molecule and scales its skeletal Einstein $A_s$ coefficients by a fitted $800\,\mathrm{K}$ thermal IR power multiplier $R_{\rm IR}(N_{\rm C}, Z)$:

$$
R_{\rm IR}(N_{\rm C}, Z) =
\begin{cases}
64.31\,N_{\rm C}^{-0.571}, & Z \le 0 \quad (\texttt{BARE\_IR\_LAW}), \\
0.0505\,\bigl[\mathrm{clip}(N_{\rm C},\,24,\,96)\bigr]^{0.921}, & Z \ge +1 \quad (\texttt{BARE\_IR\_LAW\_CATION}).
\end{cases}
$$ (eq-de-bare-ir)

Because stripped neutral parents lack the bright asymmetric $\mathrm{C\text{--}C}$ stretches carried by genuine bare radicals, their unscaled H-stripped cooling is $4\text{–}12\times$ too slow ($6.6\times$ at $\mathrm{C_{54}}$, $5.9\times$ at $\mathrm{C_{66}}$, $4.7\times$ at $\mathrm{C_{96}}$). Conversely, bare cations radiate $1.5\text{–}25\times$ more $800\,\mathrm{K}$ IR power than bare neutrals ($1.52\times$ for $\mathrm{C_{24}^+}$, $4.44\times$ for $\mathrm{C_{54}^+}$, $3.33\times$ for $\mathrm{C_{66}^+}$, $7.48\times$ for $\mathrm{C_{96}^+}$, and $25.6\times$ for $\mathrm{C_{96}^{2+}}$) while stripped cation parents already preserve strong $\mathrm{C\text{--}C}$ transitions—so applying the neutral multiplier to cations would over-cool them by $2\text{–}10\times$ ({numref}`fig-de-bare-ir`a, {numref}`tbl-de-bare-ir`). Against exact PAHdb bare templates over $G_0 = 10^2\text{–}10^5$, the surrogate {eq}`eq-de-bare-ir` reproduces carbon-loss rates within factors of $1.4\text{–}2.8$ for $\mathrm{C_{24}}$ and $0.6\text{–}1.9$ for $\mathrm{C_{54}}$ and $\mathrm{C_{96}}$ ({numref}`fig-de-bare-ir`b).

::::{figure} ../../_static/pah_photophysics/06-destruction/bare_ir.png
:name: fig-de-bare-ir
:width: 100%
:alt: Stripped-to-bare 800 K IR power ratio against N_C and resulting bare carbon loss against G0.

*(a)* Thermal IR power at $800\,\mathrm{K}$ of PAHdb v4.00 bare carbon skeletons relative to their H-stripped parents for neutrals ($175$ parent–bare pairs, including partially dehydrogenated parents sharing a skeleton), cations ($18$ pairs), and dications ($13$ pairs), with the fitted laws {eq}`eq-de-bare-ir`. *(b)* Steady-state bare carbon-loss rate against $G_0$ (Kurucz $40\,000\,\mathrm{K}$ field cut at $13.6\,\mathrm{eV}$, $n_{\rm H} = 10^4\,\mathrm{cm^{-3}}$) comparing PAHdb bare skeletons (solid neutral, dashed cation) against the scaled stripped-parent surrogate (dotted).
::::

::::{table} Fitted bare-skeleton thermal IR scaling statistics at $800\,\mathrm{K}$
:name: tbl-de-bare-ir

| Charge | Pairs | Min ratio | Median ratio | Max ratio | Geometric rms about law | Surrogate law |
|---|---|---|---|---|---|---|
| $Z = 0$ | $175$ | $1.98$ | $7.39$ | $38.17$ | $\times 1.95$ | $64.31\,N_{\rm C}^{-0.571}$ |
| $Z = +1$ | $18$ | $1.01$ | $2.44$ | $4.76$ | $\times 1.28$ | $0.0505\,N_{\rm C}^{0.921}$ ($N_{\rm C} \in [24, 96]$) |
| $Z = +2$ | $13$ | $2.19$ | $5.44$ | $6.26$ | $\times 1.56$ | Uses $Z \ge +1$ law (lies above law; matches $\mathrm{C_{96}^{2+}}$ within $\times 0.70\text{–}1.18$) |
::::

::::{admonition} Extra: Origin of the wide PAHdb bare-skeleton IR scatter
:class: calima-extra

Why do the PAHdb bare-to-stripped IR ratios span factors of $2\text{–}38$ in neutrals and require a separate cation law ({numref}`fig-de-bare-ir`a)? Two distinct effects in the underlying DFT calculations explain this scatter:

1. **Near-degenerate spin manifolds and `B3LYP` intensity artefacts:** All PAHdb bare-skeleton intensities for $\mathrm{C_{24}}$, $\mathrm{C_{54}}$, $\mathrm{C_{66}}$, and $\mathrm{C_{96}}$ come from {cite:t}`de-BauschlicherRicca2013` using `B3LYP/6-31G*`. Bare PAH peripheries possess high densities of dangling $\sigma$ and $\pi$ radicals with close-lying spin manifolds, producing bright benzyne-like $\mathrm{C\equiv C}$ stretches at $5.1\text{–}5.3\,\mu\mathrm{m}$ reaching $1732\,\mathrm{km\,mol^{-1}}$ in $\mathrm{C_{96}^+}$ and $6808\,\mathrm{km\,mol^{-1}}$ in $\mathrm{C_{96}^{2+}}$ (Table 4 of {cite:t}`de-BauschlicherRicca2013`, explicitly flagged in their Sect. 4 as overly intense in `B3LYP`). Benchmark comparisons in their Sect. 3 show that `BP86` gives lower total bare IR intensities than `B3LYP` by factors of $1.04$ (neutral), $1.92$ (cation), and $3.62$ (dication), which quantifies the systematic DFT functional uncertainty.
2. **Isomer and symmetry diversity at $N_{\rm C} = 14\text{–}34$:** For small bare neutral skeletons ({cite:t}`de-Mackie2015`, {cite:t}`de-Ricca2025`), asymmetric edge dehydrogenation and symmetry breaking generate widely varying transition dipole-moment derivatives across the $175$ matched pairs ($\mathrm{rms} \times 1.95$). For `BARE_IR_LAW_CATION`, leave-one-out cross-validation omitting any of the four skeletons ($\mathrm{C_{24}}$, $\mathrm{C_{54}}$, $\mathrm{C_{66}}$, $\mathrm{C_{96}}$) shifts predicted bare carbon loss by factors of $0.70\text{–}2.30$, confirming stability within the DFT functional bracket.
::::

### Carbon-cluster loss ($\mathrm{C}$, $\mathrm{C_2}$, $\mathrm{C_3}$) and $\mathrm{C_{60}}$ variants

Bare skeletons evaporate $\mathrm{C}$, $\mathrm{C_2}$, and $\mathrm{C_3}$ clusters using the inverse-Laplace Arrhenius transformation ({cite:t}`de-Leger1989`, eq. 8) inside `rates.inverse_laplace_arrhenius`:

$$
k_{\rm sub}(E) = A_{\rm IL}\,\frac{\rho(E - E_0)}{\rho(E)},
$$ (eq-de-ilt)

with the graphite-sublimation constants of {cite:t}`de-Leger1989` Table 2 as the default `Params.carbon_loss = "leger89"` ({numref}`tbl-de-carbon-loss`). Using exact Beyer–Swinehart counts on PAHdb modes, {eq}`eq-de-ilt` reproduces Figure 6 of {cite:t}`de-Leger1989` ($2\times 10^{-10}\,\mathrm{s^{-1}}$ for a $26$-carbon bare skeleton at $E = 10\,\mathrm{eV}$, vs. their $10^{-10}\,\mathrm{s^{-1}}$).

Three opt-in presets in `baseline.CARBON_LOSS` cover curved fullerenic cages and alternative literature calibrations ({numref}`tbl-de-carbon-loss`): `c60_berne15` ({cite:t}`de-Berne2015`, based on {cite:t}`de-Zhang1992` and {cite:t}`de-Gluch2004`) and `c60_cage` ({cite:t}`de-Matt2001` as quoted in {cite:t}`de-Berne2015`, $148\times$ faster at $2000\,\mathrm{K}$ and $18\times$ faster at $3000\,\mathrm{K}$), both for top-down $\mathrm{C_{60}}$ $\mathrm{C_2}$-loss rather than planar flakes, plus `micelotta10b` ({cite:t}`de-Micelotta2010b`, {cite:t}`de-MurgaWiebe2022`), an RRKM surrogate calibrated to give a $10^8\,\mathrm{yr}$ lifetime at $N_{\rm C} = 50$ rather than a true bare-skeleton rate.

::::{table} Bare-skeleton carbon-loss presets in `baseline.CARBON_LOSS`
:name: tbl-de-carbon-loss

| Preset | Form | Fragments | $\Delta N_{\rm C}$ | $A_{\rm IL}$ ($\mathrm{s^{-1}}$) or $\Delta S^\ddagger$ ($\mathrm{J\,K^{-1}\,mol^{-1}}$) | $E_0$ ($\mathrm{eV}$) | Source and role |
|---|---|---|---|---|---|---|
| `"leger89"` (default) | ILT ({eq}`eq-de-ilt`) | $\mathrm{C}$, $\mathrm{C_2}$, $\mathrm{C_3}$ | $1$, $2$, $3$ | $6.2\times 10^{15}$, $3.5\times 10^{17}$, $1.5\times 10^{18}\,\mathrm{s^{-1}}$ | $7.37$, $8.49$, $7.97$ | {cite:t}`de-Leger1989` Table 2 (graphite sublimation) |
| `"c60_berne15"` | ILT ({eq}`eq-de-ilt`) | $\mathrm{C_2}$ | $2$ | $2.0\times 10^{20}\,\mathrm{s^{-1}}$ | $11.1$ | {cite:t}`de-Berne2015` ($\mathrm{C_{60}}$ cage, after {cite:t}`de-Zhang1992`, {cite:t}`de-Gluch2004`) |
| `"c60_cage"` | ILT ({eq}`eq-de-ilt`) | $\mathrm{C_2}$ | $2$ | $5.0\times 10^{19}\,\mathrm{s^{-1}}$ | $10.0$ | {cite:t}`de-Matt2001` via {cite:t}`de-Berne2015` (fast $\mathrm{C_{60}}$ bound) |
| `"micelotta10b"` | RRKM ({eq}`eq-de-c2h2-rrkm`) | $\mathrm{C_2}$ | $2$ | $41.84\,\mathrm{J\,K^{-1}\,mol^{-1}}$ | $4.6$ | {cite:t}`de-Micelotta2010b` (calibrated $10^8\,\mathrm{yr}$ bound; not physical bare) |
::::

### Folding into fullerenes and top-down cage kinetics

A bare flake with $N_{\rm C} \ge \texttt{BARE\_FOLD\_MIN\_NC} = 66$ can curl and close pentagons to form a fullerene cage via {eq}`eq-de-ilt` with `BARE_FOLD` $= (1.0\times 10^{15}\,\mathrm{s^{-1}},\,4.0\,\mathrm{eV})$ ({cite:t}`de-Berne2015`, calibrated on the $\mathrm{C_{96}}$ and $\mathrm{C_{384}}$ molecular-dynamics simulations of {cite:t}`de-Lebedeva2012`). Folding removes the planar PAH from its size bin without releasing free gas-phase carbon ($1$ event, $\Delta N_{\rm C} = 0$).

::::{admonition} Modelling choice: Folding cutoff at $N_{\rm C} = 66$ and terminal sink vs. cage tracking
:class: calima-choice

CALIMA enforces `BARE_FOLD_MIN_NC = 66` rather than $60$. {cite:t}`de-Berne2015` applied the folding channel solely to $\mathrm{C_{66}}$ (the abstract phrase "between $60$ and $66$ carbon atoms" refers to the precursor reservoir), and experiments by {cite:t}`de-Zhen2014` show planar $\mathrm{C_{60}H_{20}^+}$ fragmenting without closing into $\mathrm{C_{60}}$ whereas $\mathrm{C_{66}}$ and $\mathrm{C_{78}}$ fold after initial $\mathrm{C_2}$ ejection. Removing `fold` from the $213$ library molecules with $60 \le N_{\rm C} \le 65$ changes nothing in Kurucz $40\,000\,\mathrm{K}$ PDR fields at $G_0 \le 10^4$ (median event ratio $1.0$), and suppresses total events at $G_0 = 10^5$ by a median factor of $0.0054$ (converting folded events into carbon-loss events). Like {cite:t}`de-Berne2015`, CALIMA lets folding compete directly from $N_{\rm H} = 0$ rather than requiring prior $\mathrm{C_2}$ loss as in {cite:t}`de-Zhen2014`.

Currently, `"fold"` acts as a terminal destruction sink in `Population.destruction_rates` to preserve the frozen output key dictionary shared with CALIMA's grain-size distribution (GSD) kernels; in `export_pah_tables` and RAMSES, where only carbon mass loss ($\Delta N_{\rm C}$) is tracked, `"fold"` contributes nothing and folded flakes remain inside the parent PAH bin. Modelling the observed $\mathrm{C_{60}}/\mathrm{PAH}$ ratio quantitatively—via the photochemical pathway $\mathrm{PAH}(N_{\rm C}\ge 66) \to \mathrm{C_{66}^{\rm cage}} \to \mathrm{C_{64}^{\rm cage}} \to \mathrm{C_{62}^{\rm cage}} \to \mathrm{C_{60}^{\rm cage}}$ ({cite:t}`de-BerneTielens2012`, {cite:t}`de-Berne2015`)—requires tracking a dedicated advected cage/fullerene tracer bin fed by the `"fold"` flux:
- Evaluated under NGC 7023 $5''$ UV ($G_0 = 2\times 10^5$, $40\,\mathrm{kK}$, $T = 500\,\mathrm{K}$) using the $\mathrm{C_{54}}$ bare vibrational proxy ($156$ modes vs. $\mathrm{C_{60}}$'s $174$, which biases $\mathrm{C_{60}}$ dissociation slightly upward relative to true $174$-mode heat capacity), $\mathrm{C_{60}}$ cage destruction yields a charge-weighted $\mathrm{C_2}$-loss rate of $2.94\times 10^{-12}\,\mathrm{s^{-1}}$ ($\tau = 1.08\times 10^4\,\mathrm{yr}$; $Z = 0$ rate $5.78\times 10^{-12}\,\mathrm{s^{-1}}$ or $5.48\times 10^3\,\mathrm{yr}$ without optical ISRF) for `"c60_berne15"` ($A_{\rm IL} = 2.0\times 10^{20}\,\mathrm{s^{-1}}$) and $4.80\times 10^{-11}\,\mathrm{s^{-1}}$ ($\tau = 660\,\mathrm{yr}$) for `"c60_cage"` ($A_{\rm IL} = 5.0\times 10^{19}\,\mathrm{s^{-1}}$), dropping to $1.29\times 10^{-15}$ and $7.46\times 10^{-14}\,\mathrm{s^{-1}}$ if `bare_rf=True`.
- Applying the intermediate cage barriers from {cite:t}`de-Berne2015` Table 2 ($A_{\rm IL} = 2.0\times 10^{20}\,\mathrm{s^{-1}}$ with $E_0 = 8.1\,\mathrm{eV}$ for $\mathrm{C_{66}^{\rm cage}} \to \mathrm{C_{64}^{\rm cage}}$ and $9.4\,\mathrm{eV}$ for $\mathrm{C_{64}^{\rm cage}} \to \mathrm{C_{62}^{\rm cage}}$) on the brighter IR modes of PAHdb bare $\mathrm{C_{66}}$ ($192$ modes) under the same $5''$ field yields $7.08\times 10^{-14}\,\mathrm{s^{-1}}$ and $3.47\times 10^{-18}\,\mathrm{s^{-1}}$, creating a bottleneck at $\mathrm{C_{64}}$ ($\sim 20\%$ conversion over $10^5\,\mathrm{yr}$). Quantitative fullerene-step kinetics therefore awaits dedicated closed-cage vibrational spectra alongside a separate tracer bin in future GSD and RAMSES milestones.
::::

### Bare-skeleton recurrent fluorescence (`Params.bare_rf`)

Enabling `Params.bare_rf = True` attaches a single effective optical electronic transition `BARE_RF_LEVEL` $= (\Delta E = 2.0\,\mathrm{eV},\; k_F = 1.0\times 10^7\,\mathrm{s^{-1}})$ (oscillator strength $f_{\rm osc} = 0.0576$) to every bare skeleton inside `Population` via `cooling.recurrent_fluorescence_rates` ({cite:t}`de-Leger1988` eq. 3, {eq}`eq-mc-krf` in {doc}`molecules-cascade`):

$$
k_{\rm RF}(E) = k_F\,\frac{\rho(E - \Delta E)}{\rho(E)},
$$ (eq-de-bare-rf)

which agrees with the formulation of {cite:t}`de-Berne2015` within $\sim 10\%$ at the dissociation crossover energy. Notice that `BaselineModel.carbon_loss_rates` does not read `bare_rf_levels` and evaluates bare skeletons without optical emission.

::::{figure} ../../_static/pah_photophysics/06-destruction/bare_rf_fullerene.png
:name: fig-de-bare-rf-fullerene
:width: 100%
:alt: Effect of bare-skeleton recurrent fluorescence on the G0=1 survival threshold and NGC 7023 cavity density resolution of C66H20 stripping.

*(a)* Effect of `Params.bare_rf = True` (dashed open symbols vs. solid RF-off curves) on bare neutral ($Z=0$) carbon-loss rates at $G_0 = 1$ under matched $n({\rm H}) = 100\,\mathrm{cm^{-3}}$, $T = 100\,\mathrm{K}$, `optical_isrf = 0` setups for Kurucz $40\,000\,\mathrm{K}$ (blue) and {cite:t}`de-Draine1978` (green) fields relative to the {cite:t}`de-LePage2003` $\mathrm{C^+}$ insertion rate ($3.5\times 10^{-12}\,\mathrm{C\,s^{-1}}$, dotted red). *(b)* Total $\mathrm{C_{66}H_{20}}$ destruction/folding lifetime in NGC 7023 against atomic hydrogen density $n({\rm H})$ ($T = 300\,\mathrm{K}$, `optical_isrf = 0`) for $5''$ ($G_0 = 2\times 10^5$ at $40\,\mathrm{kK}$ and $15\,\mathrm{kK}$) and $\sim 12''$ ($G_0 = 2\times 10^4$), showing how cavity densities $n({\rm H}) = 10^2\text{–}10^3\,\mathrm{cm^{-3}}$ ({cite:t}`de-Berne2015` Fig. 3, shaded tan) reach the $1.1\,\mathrm{d}$ bare $\mathrm{C_{66}}$ ($Z = 0$) folding floor (dotted black), whereas dense-PDR conditions at $n({\rm H}) = 10^4\,\mathrm{cm^{-3}}$ (black square, $860\,\mathrm{yr}$ at $300\,\mathrm{K}$ and $1609\,\mathrm{yr}$ in the $500\,\mathrm{K}$ standard benchmark) strongly suppress stripping. The dashed red line marks the neutral (`Z = 0`) `c60_berne15` $\mathrm{C_{60}}$ $\mathrm{C_2}$-loss lifetime computed on the $\mathrm{C_{54}}$ proxy ($5.5\times 10^3\,\mathrm{yr}$).
::::

On a small bare flake such as $\mathrm{C_{24}}$ ($Z = 0$), {eq}`eq-de-bare-rf` yields $k_{\rm RF} = 2.44\times 10^3\,\mathrm{s^{-1}}$ at $E = 13.6\,\mathrm{eV}$, outpacing both $k_{\rm IR} = 161\,\mathrm{s^{-1}}$ and $k_{\rm C,tot} = 0.537\,\mathrm{s^{-1}}$; carbon loss per single heating deposit drops by factors of $13.7\times$, $36.9\times$, $50.5\times$, $2.3\times$, and $1.0\times$ at $12, 13.6, 15, 17,$ and $20\,\mathrm{eV}$ ($7.9\times\text{–}33.7\times$ on $\mathrm{C_{24}^+}$). At $G_0 = 1$, this lowers the smallest bare neutral whose carbon loss falls below the {cite:t}`de-LePage2003` $\mathrm{C^+}$ accretion rate ($3.5\times 10^{-12}\,\mathrm{C\,s^{-1}}$) from $\mathrm{C_{26}}$ ($1.54\times 10^{-13}\,\mathrm{C\,s^{-1}}$, vs. $\mathrm{C_{24}}$ at $3.71\times 10^{-12}\,\mathrm{C\,s^{-1}}$) to $\mathrm{C_{22}}$ ($1.30\times 10^{-12}\,\mathrm{C\,s^{-1}}$) under the Kurucz $40\,\mathrm{kK}$ field, and from $\mathrm{C_{24}}$ ($9.49\times 10^{-13}\,\mathrm{C\,s^{-1}}$) to $\mathrm{C_{22}}$ ($3.37\times 10^{-13}\,\mathrm{C\,s^{-1}}$) under {cite:t}`de-Draine1978` ({numref}`fig-de-bare-rf-fullerene`a). For $\mathrm{C_{66}}$ and $\mathrm{C_{96}}$, folding or multi-eV thermal cooling keeps the `bare_rf` perturbation below $3.5\%$ at $G_0 = 1\text{–}10^4$.

::::{admonition} Open question: Lack of electronic spectra for compact bare PAH flakes
:class: calima-open

`Params.bare_rf` defaults to `False` because no experimental or time-dependent DFT (TD-DFT) electronic oscillator strengths are yet implemented for compact bare PAH flakes. Measured recurrent-fluorescence rates of bare carbon ions (e.g., $\sim 10^4\,\mathrm{s^{-1}}$ in $\mathrm{C}_N^+$ by {cite:t}`de-Iida2022`) and computational studies ({cite:t}`de-Lacinbala2022`, {cite:t}`de-Lacinbala2023`) probe chains, rings, and fullerene clusters rather than planar dehydrogenated PAH flakes. Computing TD-DFT low-lying excited states for bare $\mathrm{C_{24}}$–$\mathrm{C_{96}}$ neutrals and cations will establish whether `BARE_RF_LEVEL` should become active by default ({doc}`open-questions`).
::::

## Proton emission and the top charge $Z_{\rm top}$

### Proton emission ($N_{\rm H} \ge 1,\;Z \ge +1$)

Highly charged H-bearing ions lower their Coulomb energy by emitting a proton ($Z \to Z-1$, $N_{\rm H} \to N_{\rm H}-1$). The molecule stays in the same carbon-size bin, so `"Hp"` is excluded from `"events"` and tabulated inside `loss_rates` across every H-bearing hydrogenation ladder state ($N_{\rm H} \ge 1$), including deep states and charges fed past an emission-limited ceiling. The effective RRKM barrier is taken using the H-loss transition state with

$$
E_0^{\rm H^+} = \max\bigl(D_{\rm H^+},\; B_{\rm H^+},\; 0\bigr), \qquad
D_{\rm H^+} = E_0^{\rm H} + \mathrm{IE}(\mathrm{H}) - \mathrm{IP}(Z - 1 \to Z), \qquad
B_{\rm H^+} = 6.30 - 2.88\,\frac{Z}{\sqrt{N_{\rm C}}}\;\mathrm{eV},
$$ (eq-de-proton-barrier)

where $\mathrm{IE}(\mathrm{H}) = 13.598\,\mathrm{eV}$, $E_0^{\rm H}$ is the intact-ladder H-loss barrier of that hydrogen-count parity, and $\mathrm{IP}(Z-1 \to Z)$ is the calibrated ionisation threshold below $Z$. Notice that $D_{\rm H^+}$ matches DFT values in {cite:t}`de-Holm2011` Table V within $0.4\,\mathrm{eV}$ ($11.0$ vs. $11.4\,\mathrm{eV}$ at $Z = +1$ and $7.7$ vs. $8.0\,\mathrm{eV}$ at $Z = +2$ for coronene), while $B_{\rm H^+}$ is fitted to the $23$ DFT barrier points in {cite:t}`de-Holm2011` Figure 7 ($\mathrm{rms} = 0.28\,\mathrm{eV}$ over $N_{\rm C} \le 24$, $Z = 3\text{–}10$; {numref}`fig-de-top-charge`b). Whenever $E_0^{\rm H^+} = 0$, RRKM reverts to its barrierless limit.

### Unified molecule–grain top charge $Z_{\rm top}$

CALIMA uses the continuous disruption law implemented in `pycalima.models.dust_charge.disruption` (`disruption.PAH`) so that PAHs and classical carbonaceous grain bins share a seam-free stability ceiling:

$$
Z_{\rm top} = \min\!\Bigl(\lfloor q_{\rm th}\,N_{\rm C} \rfloor,\; \bigl\lceil \min\bigl(x_{\rm f}(a_{\rm PAH}),\, x_{\rm em}\bigr) \bigr\rceil - 1\Bigr),
\quad
x_{\rm f}(a_{\rm PAH}) = \frac{a_{\rm PAH}^2 \sqrt{4\pi \Sigma_{\rm ts}(a_{\rm PAH})}}{e},
\quad
x_{\rm em}^2 = \left(\frac{\mathcal{E}_\infty\,a_{\rm em}^2}{e\,V_{\rm st}}\right)^2 + c_{\rm em}^2\,N_{\rm C},
$$ (eq-de-ztop)

with thermodynamic cap $q_{\rm th} = 0.2$ ({cite:t}`de-Holm2011` stable ions $Z = 2, 2, 2, 3, 4$ at $N_{\rm C} = 10, 12, 14, 16, 24$), scale-dependent tensile strength $\Sigma_{\rm ts}(a_{\rm PAH}) = \Sigma_\infty + (\Sigma_{\rm id} - \Sigma_\infty)/[1 + (a_{\rm PAH}/a_S)^{p_S}]$ ($\Sigma_\infty = 10^{10}\,\mathrm{erg\,cm^{-3}}$, $\Sigma_{\rm id} = 10^{12}\,\mathrm{erg\,cm^{-3}}$, $a_S = 3\,\mathrm{nm}$, $p_S = 4$), Rayleigh/ion-emission coefficient $c_{\rm em} = 1.81$ pinned to $\mathrm{C_{60}}$'s computed limit of $14$ ({cite:t}`de-DiazTendero2005`), macroscopic ion field-emission limit $\mathcal{E}_\infty = 3\times 10^8\,\mathrm{V\,cm^{-1}}$ ($V_{\rm st} = 299.792458\,\mathrm{V\,statV^{-1}}$), and molecular sphere radius $a_{\rm em} = a_{\rm PAH}(N_{\rm C}) = 10\,\text{\AA}\,(N_{\rm C}/468)^{1/3}$ ($\varrho_{\rm PAH} = 2.24\,\mathrm{g\,cm^{-3}}$).

::::{figure} ../../_static/pah_photophysics/06-destruction/top_charge.png
:name: fig-de-top-charge
:width: 100%
:alt: Maximum surviving charge Z_top against carbon number N_C and DFT proton-emission barrier B_H+ against Z / sqrt(N_C).

*(a)* Unified top surviving charge $Z_{\rm top}$ against $N_{\rm C}$, distinguishing steps past $Z_{\rm top}$ that cause thermodynamic Coulomb explosion (blue dots, $N_{\rm C} \le 99$) from ion emission (red dots, $N_{\rm C} \ge 100$), compared with the thermodynamic ceiling $\lfloor 0.2\,N_{\rm C}\rfloor$, the {cite:t}`de-Holm2011` $B_{\rm H^+} = 0$ proton rule $2.19\sqrt{N_{\rm C}}$, the hot-ion multifragmentation boundary $4/60\,N_{\rm C}$ of {cite:t}`de-Chabot2020`, {cite:t}`de-Holm2011` cold stable ions (squares), and observed/computed $\mathrm{C_{60}}$ limits. *(b)* Linear fit $B_{\rm H^+} = 6.30 - 2.88\,Z/\sqrt{N_{\rm C}}\,\mathrm{eV}$ across the $23$ DFT barriers of {cite:t}`de-Holm2011` ($\mathrm{rms} = 0.28\,\mathrm{eV}$; residuals in inset), highlighting $B_{\rm H^+}$ at $Z_{\rm top} + 1$ for $\mathrm{C_{24}}$ ($3.36\,\mathrm{eV}$), $\mathrm{C_{54}}$ ($1.99\,\mathrm{eV}$), and $\mathrm{C_{96}}$ ($0.42\,\mathrm{eV}$).
::::

Two physical regimes emerge in {eq}`eq-de-ztop` ({numref}`fig-de-top-charge`a):
- **Thermodynamic ceiling ($N_{\rm C} \le 99$, including $\mathrm{C_{60}}$ at $Z_{\rm top} = 12$):** Ionisations crossing $Z_{\rm top}$ trigger instantaneous **Coulomb explosion** (`"explosions"`), removing $N_{\rm C}$ carbon atoms per event. At $Z_{\rm top}+1$, the extrapolated proton barrier $B_{\rm H^+}$ remains finite ($3.36\,\mathrm{eV}$ for $\mathrm{C_{24}}$, $1.99\,\mathrm{eV}$ for $\mathrm{C_{54}}$, $0.42\,\mathrm{eV}$ for $\mathrm{C_{96}}$) because $Z_{\rm top}$ is anchored to cold thermodynamic instability rather than barrierless $\mathrm{H^+}$ ejection; by contrast, the lower $4/60\,N_{\rm C}$ line of {cite:t}`de-Chabot2020` reflects hot-ion multifragmentation ($\sim 20\,\mathrm{eV}$ per charge) rather than cold ion stability.
- **Ion-emission ceiling ($N_{\rm C} \ge 100$):** Crossing $Z_{\rm top}$ ($20, 24, 29, 40$ for $N_{\rm C} = 110, 150, 216, 400$) ejects one singly charged ion and returns the molecule to $Z_{\rm top}$: a proton while H remains (`"Hp"`), or a $\mathrm{C^+}$ ion once bare (`"Cp"`, $\Delta N_{\rm C} = 1$, with emitted ion count recorded in `"Cp_atoms"`). Note that for multiply charged naphthalene ($Z = 3\text{–}5$), {cite:t}`de-Holm2011` compute a lower barrier for $\mathrm{C_2H_2^+}$ loss than $\mathrm{H^+}$ loss at $Z = 4\text{–}5$, leaving hydrocarbon-cation ejection past $Z_{\rm top}$ an open theoretical refinement ({doc}`open-questions`).

## Code outputs, RAMSES tables, and parameters

Calling `Population.destruction_rates(env)` returns a per-molecule dictionary containing the channel rates ($\mathrm{s^{-1}}$) and aggregate totals ({numref}`tbl-de-channels`): `"C"`, `"C2"`, `"C3"` (under `"leger89"`), `"fold"` (when $N_{\rm C} \ge 66$), `"C2H2"`, `"explosions"`, `"Cp"`, `"knockout"`, `"cr_beyond"`, `"hot_beyond"`, the auxiliary ion flux `"Cp_atoms"` (excluded from events), `"events"` (the strict sum of all active event keys—$10$ under `"leger89"` for $N_{\rm C} \ge 66$, $9$ below $66$, and fewer under the single-fragment $\mathrm{C_{60}}$ presets), and `"carbon"` (the event-weighted sum of ejected carbon atoms $\mathrm{s^{-1}}$). Both the default `hydrogen_chain = "charge_averaged"` and the 2D `hydrogen_chain = "joint"` solver return this identical frozen schema; `BaselineModel.carbon_loss_rates` reproduces `Population` within $2\%$ when fed identical ionisation potentials (otherwise running $1.21\times$, $1.34\times$, and $1.47\times$ higher for neutral $\mathrm{C_{24}}$, $\mathrm{C_{54}}$, and $\mathrm{C_{96}}$). The legacy collision-cascade comparison path `FragmentationChain` (`pycalima.pahchem.impact`) defines destruction differently (one-third carbon mass loss or multifragmentation following {cite:t}`de-Micelotta2011` with thermal $k_{\rm B}T$ kinetic energy release) and should not be compared directly against `"events"`.

For galaxy-scale hydrodynamics and RAMSES radiative-transfer runs, `pycalima.pahchem.export_pah_tables` pre-tabulates **only the bare-skeleton carbon sublimation rate** $r_{\rm C}(Z)$ (excluding $\mathrm{C_2H_2}$ elimination from hydrogenated ions and carrying no $\Delta N_{\rm C} = 0$ `"fold"` sink) on a 4D $(\log_{10} G_0,\,\log_{10} n_{\rm H},\,\log_{10} T,\,\log_{10} x_e)$ grid ({cite:t}`de-Draine1978` shape, mapped by nearest $\ln N_{\rm C}$ onto parents $\mathrm{C_{24}H_{12}}$, $\mathrm{C_{54}H_{18}}$, and $\mathrm{C_{96}H_{24}}$ over $16 \le N_{\rm C} \le 150$) in $\mathrm{C_2}$ units,

$$
k_{\mathrm{C_2}} = \frac{1}{2}\,\sum_{Z} f(Z, N_{\rm H} = 0)\,r_{\rm C}(Z).
$$ (eq-de-export)

Because the exporter maps each bin to its nearest parent before checking `BARE_FOLD_MIN_NC = 66`, bins with $N_{\rm C} = 66\text{–}72$ that map onto $\mathrm{C_{54}}$ omit bare folding, whereas bins $\gtrsim 72$ mapping onto $\mathrm{C_{96}}$ include folding's competition with $\mathrm{C}/\mathrm{C_2}/\mathrm{C_3}$ loss; bare skeletons use the nearest available PAHdb charge ($\mathrm{C_{24}}$ and $\mathrm{C_{54}}$ store $Z = 0, +1$; $\mathrm{C_{96}}$ stores $Z = 0, +1, +2$). Table headers record the exact PAHdb UIDs, and accompanying state files store cation, anion, dehydrogenated, bare, and $\mathrm{H_2}$-formation grids.

::::{table} Destruction parameters, defaults, and provenance (`Params` and module constants)
:name: tbl-de-params

| Parameter / constant | Default value | Provenance |
|---|---|---|
| `Params.c2h2_loss` | $(4.50\,\mathrm{eV},\;53.6\,\mathrm{J\,K^{-1}\,mol^{-1}})$ | **Measured** ($Z = +1$, $N_{\rm C} \le 16$, {cite:t}`de-Ling1998`); $g_{\rm rxn} = 0.5$ per end ring; scaled to large/dication species (**assumption**) |
| `Params.c2h2_peri` | $(7.86,\,7.05\,\mathrm{eV},\;53.6\,\mathrm{J\,K^{-1}\,mol^{-1}})$ | **DFT** barriers ($Z=+1,\,+2$, {cite:t}`de-Trinquier2017b`); $\Delta S^\ddagger$, $g_{\rm rxn}=1$, and constant $E_0(N_{\rm H})$ (**assumption**) |
| Deep-state $\mathrm{C_2H_2}$ | Own tables ($N_{\rm H} = 2 \dots N_{\rm H,0}-4$) | Exact stripped-parent modes with end-ring/pericondensed barrier (**assumption**) |
| `Params.fission` | `True` | $\max(D_{\rm H^+}, B_{\rm H^+}, 0)$ (**model** $+$ **DFT** fit to {cite:t}`de-Holm2011`); H-loss TS (**assumption**) |
| `Params.disruption` | `disruption.PAH` | **DFT** ($q_{\rm th} = 0.2$ {cite:t}`de-Holm2011`; $c_{\rm em} = 1.81$ {cite:t}`de-DiazTendero2005`) $+$ continuum field/fracture **model** |
| `Params.carbon_loss` | `"leger89"` | **Model** ({cite:t}`de-Leger1989` Table 2 graphite sublimation); opt-in `"c60_berne15"`, `"c60_cage"`, `"micelotta10b"` |
| `BARE_FOLD`, `BARE_FOLD_MIN_NC` | $(1.0\times 10^{15}\,\mathrm{s^{-1}},\,4.0\,\mathrm{eV})$, $66$ | **Model** ({cite:t}`de-Berne2015`, {cite:t}`de-Lebedeva2012`); cutoff $N_{\rm C} = 66$ (**assumption**) |
| `BARE_IR_LAW`, `BARE_IR_LAW_CATION` | $64.31\,N_{\rm C}^{-0.571}$; $0.0505\,N_{\rm C}^{0.921}$ | **DFT** fallback fits (PAHdb v4.00 / {cite:t}`de-BauschlicherRicca2013` B3LYP; BP86 bracket $1.9\text{–}3.6\times$ lower) |
| `Params.bare_rf` | `False` (`(2.0\,\mathrm{eV},\;1.0\times 10^7\,\mathrm{s^{-1}})$` when `True`) | **Ad hoc** optical level via {eq}`eq-de-bare-rf` pending bare-flake TD-DFT ({doc}`open-questions`) |
::::

## Validation

Code-level invariants verify exact agreement between explicit state-table lookups and pre-tabulated yields, closure of `"events"` and `"carbon"` book-keeping across `charge_averaged` and `joint` chains, continuity across the molecule–grain seam in `disruption.PAH`, and preservation of the frozen `destruction_rates` output key set required by CALIMA's GSD solver.

Across astrophysical size-survival benchmarks ({numref}`fig-de-survival`, {numref}`fig-de-lifetime`, {numref}`tbl-de-validation`), the default model matches {cite:t}`de-Leger1989` microcanonical sublimation, reproduces {cite:t}`de-Montillaud2013` bare-skeleton dissociation crossovers within $3\%$, and places the $10^7\,\mathrm{yr}$ PDR survival threshold at $N_{\rm C} = 32, 40, 48,$ and $66$ across $G_0 = 10^2\text{–}10^5$—consistent with the classical $\sim 40\text{–}60$ C-atom critical scale ({cite:t}`de-Allain1996a`, {cite:t}`de-Allain1996b`, {cite:t}`de-Murga2022`). At $G_0 \ge 10^3$, non-monotonic behaviour appears for end-ring species such as $\mathrm{C_{32}H_{18}}$, whose event rate drops by a factor of $13$ between $G_0 = 3\times 10^3$ and $10^5$ because rapid H stripping removes the low-barrier quartet $\mathrm{C_2H_2}$ channel and leaves a slower bare skeleton ({numref}`fig-de-lifetime`).

Evaluating the NGC 7023 NW cavity at its physical atomic hydrogen density $n({\rm H}) = 10^2\text{–}10^3\,\mathrm{cm^{-3}}$ ({cite:t}`de-Berne2015` Fig. 3) demonstrates that CALIMA already strips and folds $\mathrm{C_{66}H_{20}}$ in $1.04\text{–}1.45\,\mathrm{days}$ ($10.8\,\mathrm{days}$ under a $15\,\mathrm{kK}$ star) at $5''$ ({numref}`fig-de-bare-rf-fullerene`b), whereas dense-PDR diagnostic benchmarks at $n({\rm H}) = 10^4\,\mathrm{cm^{-3}}$ slow stripping to $860\text{–}1609\,\mathrm{yr}$. Beyond $5''$ ($\ge 12''$), however, stripping remains suppressed by the $+3\,\mathrm{dex}$ hydrogenation offset ({doc}`hydrogenation`), and subsequent $\mathrm{C_{66}^{\rm cage}} \to \mathrm{C_{60}^{\rm cage}}$ shrinking cannot be tracked quantitatively without dedicated cage vibrational spectra.

::::{figure} ../../_static/pah_photophysics/06-destruction/survival_size.png
:name: fig-de-survival
:width: 80%
:alt: Smallest surviving pericondensed PAH carbon count against G0 compared with literature thresholds.

Smallest sampled pericondensed PAH ($\mathrm{C_{24}}$ to $\mathrm{C_{80}}$) surviving $> 10^7\,\mathrm{yr}$ (shaded band spans $10^5\text{–}10^8\,\mathrm{yr}$) in a Kurucz $40\,000\,\mathrm{K}$ field cut at $13.6\,\mathrm{eV}$ ($n_{\rm H} = 10^4\,\mathrm{cm^{-3}}$, $n_e = 1\,\mathrm{cm^{-3}}$, $T = 500\,\mathrm{K}$), alongside thresholds drawn from {cite:t}`de-Allain1996a`, {cite:t}`de-Allain1996b` ($40\text{–}55$ C), {cite:t}`de-LePage2003`, {cite:t}`de-Montillaud2013`, and {cite:t}`de-Berne2015` ($n_{\rm H} = 10^4\,\mathrm{cm^{-3}}$ benchmark).
::::

::::{figure} ../../_static/pah_photophysics/06-destruction/lifetime.png
:name: fig-de-lifetime
:width: 80%
:alt: Destruction lifetimes against G0 for two end-ring PAHs and four compact pericondensed PAHs.

Chemical destruction lifetimes ($\mathrm{events}^{-1}$) against $G_0$ (same PDR conditions as {numref}`fig-de-survival`) for catacondensed end-ring species ($\mathrm{C_{22}H_{14}}$, $\mathrm{C_{32}H_{18}}$, dashed) vs. compact pericondensed species ($\mathrm{C_{24}H_{12}}$ to $\mathrm{C_{66}H_{20}}$, solid). End-ring species survive only days at $G_0 \ge 10^3$, whereas compact $N_{\rm C} \ge 48$ species exceed $10^{11}\,\mathrm{yr}$ at $G_0 \le 10^3$.
::::

::::{table} Quantitative comparison against experimental and literature destruction benchmarks
:name: tbl-de-validation

| Benchmark | Published reference | CALIMA result and status |
|---|---|---|
| Bare sublimation rate ({cite:t}`de-Leger1989` Fig. 6) | Bare $N_{\rm C} = 26$ at $10\,\mathrm{eV}$: $10^{-10}\,\mathrm{s^{-1}}$ | **Reproduced:** $2\times 10^{-10}\,\mathrm{s^{-1}}$ using {eq}`eq-de-ilt` |
| Bare $k_{\rm C,tot} = k_{\rm IR}$ crossover ({cite:t}`de-Montillaud2013`) | $\mathrm{C_{24}}$, $\mathrm{C_{66}}$, $\mathrm{C_{96}}$: $15$, $37$, $54\,\mathrm{eV}$ | **Reproduced:** $15.4$, $36.8$, $52.7\,\mathrm{eV}$ ({numref}`fig-de-kofe`) |
| PDR survival threshold ({cite:t}`de-Allain1996a`, {cite:t}`de-Allain1996b`, {cite:t}`de-Murga2022`) | Critical size $\sim 40\text{–}60$ C atoms ($40\text{–}55$ in {cite:t}`de-Allain1996b`) | **Consistent:** $N_{\rm C} = 32, 40, 48, 66$ for $G_0 = 10^2\text{–}10^5$ at $10^7\,\mathrm{yr}$ |
| Smallest stable bare PAH at $G_0 = 1$ ({cite:t}`de-LePage2003`) | $N_{\rm C} \approx 18\text{–}20$ (bare); $30\text{–}40$ (H-bearing) vs. $\mathrm{C^+}$ insertion ($3.5\times 10^{-12}\,\mathrm{C\,s^{-1}}$) | **Close / bracketed:** $\mathrm{C_{26}}$ (Kurucz $40\,\mathrm{kK}$) or $\mathrm{C_{24}}$ ({cite:t}`de-Draine1978`), shifting to $\mathrm{C_{22}}$ with `bare_rf=True`; all sampled H-bearing PAHs survive at $G_0 \le 30$ |
| $\mathrm{C_{66}H_{20}}$ cavity stripping in NGC 7023 ({cite:t}`de-Berne2015`) | Stripping and cage folding in days at $5''$ ($G_0 \approx 2\times 10^5$) | **Reproduced at $5''$ cavity density:** $1.04\text{–}1.45\,\mathrm{days}$ ($10.8\,\mathrm{days}$ at $15\,\mathrm{kK}$) at $n({\rm H}) = 10^2\text{–}10^3\,\mathrm{cm^{-3}}$ (`bare` $= 0.713\text{–}0.994$); suppressed at $n({\rm H}) = 10^4\,\mathrm{cm^{-3}}$ ($1609\,\mathrm{yr}$ at $500\,\mathrm{K}$) and at $\ge 12''$ due to $+3\,\mathrm{dex}$ H-loss offset ({doc}`hydrogenation`) |
| Non-monotonic end-ring rate vs. $G_0$ | Internal consistency | **Verified:** $\mathrm{C_{32}H_{18}}$ event rate drops $13\times$ from $G_0 = 3\times 10^3$ to $10^5$ as slow bare channels replace quartet $\mathrm{C_2H_2}$ |
::::

Remaining open uncertainties—including end-ring barrier extrapolation beyond $N_{\rm C} = 16$, bare-flake electronic spectra for `bare_rf`, `B3LYP` vs. `BP86` bare IR calibration, full $\mathrm{C_{66}^{\rm cage}} \to \mathrm{C_{60}^{\rm cage}}$ tracker integration, and $\mathrm{C_2H_2^+}$ ejection vs. $\mathrm{H^+}$ above $Z_{\rm top}$—are tracked in {doc}`open-questions`.

## References

```{bibliography}
:filter: docname in docnames
:style: plain
:keyprefix: de-
:labelprefix: de-
```
