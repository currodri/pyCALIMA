(pah-photophysics-energetic-particles)=
# Cosmic rays, cosmic-ray-induced UV and hot gas

Besides stellar photons, interstellar PAHs exchange energy and charge with passing fast charged particles and with the ultraviolet radiation generated when cosmic rays excite molecular hydrogen. CALIMA follows four non-stellar agents in `pycalima.pahchem.impact`, `pycalima.pahchem.cosmic_rays`, `pycalima.pahchem.cr_uv`, and `pycalima.pahchem.population`: primary cosmic-ray nuclei and electrons (default active wherever $\zeta_{\rm CR} > 0$), cosmic-ray-induced ultraviolet photons (activated automatically alongside cosmic rays), thermal electrons in ionised gas (opt-in), and thermal ions (`H+`, `He+`, `C+`, ..., opt-in).

Environmental inputs—the primary cosmic-ray ionisation rate per hydrogen nucleus $\zeta_{\rm CR}$, gas kinetic temperature $T_{\rm gas}$, electron density $n_e$, and ionic abundances (`Environment.ions`)—are supplied through `Environment` and are not predicted internally. A fast particle traverses a molecule far faster than vibrational relaxation timescales, producing a probabilistic chain of discrete **charge steps** ($\Delta Z \ge 0$) and a net **internal vibrational energy** deposit $E^*$ ($\mathrm{eV}$) that feeds into the same microcanonical cascade and destruction framework as photoabsorption ({doc}`molecules-cascade`, {doc}`hydrogenation`, {doc}`destruction`). Secondary electrons ejected from the ambient gas ($\sim 30\,\mathrm{eV}$ each) are not followed through the collision kernel, omitting roughly a factor of $2$ in direct cosmic-ray ionisation and heating; their excitation of ambient $\mathrm{H_2}$, however, is explicitly folded into the cosmic-ray-induced UV field.

::::{table} Notation used on this page
:name: tbl-ep-symbols

| Symbol | Meaning | Units |
|---|---|---|
| $K_{\rm proj},\;K_0,\;K_{\rm br}$ | Projectile kinetic energy, unattenuated entry energy, and {cite:t}`ep-Padovani2018` break energy | $\mathrm{eV}$ |
| $z_{\rm p},\;z_{\rm eff},\;A_{\rm nuc}$ | Projectile nuclear charge, Barkas effective charge, and nucleon number | dimensionless |
| $\beta_{\rm rel},\;\gamma_{\rm rel}$ | Projectile speed fraction ($v/c$) and Lorentz factor | dimensionless |
| $df/dW,\;W,\;I_{\rm ex}$ | Optical differential oscillator strength, transition energy, and Bethe mean excitation energy | $\mathrm{eV^{-1}},\;\mathrm{eV},\;\mathrm{eV}$ |
| $Q,\;Q_-,\;Q_{\max}$ | Close-collision electron recoil energy and kinematic bounds | $\mathrm{eV}$ |
| $B,\;U_{\rm orb},\;\mathrm{IP}$ | Electron subshell binding energy, orbital kinetic energy, and state ionisation potential | $\mathrm{eV}$ |
| $U_{\rm Coul}$ | Electrostatic interaction energy at the PAH disc radius | $\mathrm{eV}$ |
| $\sigma_d,\;\sigma_c,\;\sigma_{\rm tot},\;\sigma_{\rm ion},\;\sigma_{\rm BEB}$ | Distant, close, total collision, model ionisation, and BEB(HF) cross sections | $\mathrm{cm^2}$ |
| $L_d(W),\;g_{\rm bin}(Q)$ | Distant-collision logarithmic factor and binary recoil kernel | dimensionless |
| $m_e c^2,\;e,\;h_{\rm P} c$ | Electron rest energy ($510\,998.95\,\mathrm{eV}$), elementary charge, and $1239.842\,\mathrm{eV\,nm}$ | $\mathrm{eV},\;\mathrm{statC},\;\mathrm{eV\,nm}$ |
| $Z,\;\Delta Z,\;Z_{\rm top}$ | Integer PAH net charge, passage charge step, and maximum surviving charge | dimensionless |
| $E^*,\;E',\;E_{\rm ph}$ | Total deposited internal energy, post-H-shell energy, and photon energy | $\mathrm{eV}$ |
| $E_{\rm K}(Z),\;E_{\rm Aug},\;E_{\rm bond},\;E_0^{\rm H}$ | C $1s$ edge, Auger excitation ($17.3\,\mathrm{eV}$), bond energy ($7.4\,\mathrm{eV}$), and H-loss barrier | $\mathrm{eV}$ |
| $E_{\rm disp},\;E^*_{\rm MF}$ | Knockout displacement threshold ($23.3\,\mathrm{eV}$ C; $9.0\,\mathrm{eV}$ H) and {cite:t}`ep-Chabot2020` line | $\mathrm{eV}$ |
| $R_{\rm disc},\;d_{\rm disc},\;\theta$ | PAH disc radius ($0.9\sqrt{N_{\rm C}}\,\text{\AA}$), thickness ($4.31\,\text{\AA}$), and incidence angle | $\mathrm{cm},\;\mathrm{cm},\;\mathrm{rad}$ |
| $\sigma_g(\theta),\;\bar{\nu}_{\rm coll}$ | Projected disc geometric cross section and mean collisions per passage | $\mathrm{cm^2},\;\mathrm{dimensionless}$ |
| $N_{\rm C},\;\Delta N_{\rm C},\;N_{\rm H}$ | Molecular carbon count, carbon atoms lost per event, and hydrogen atom count | dimensionless |
| $H(E^*),\;f(N_{\rm H}=0)$ | Mean H atoms lost below $E^*$ in `"hybrid"` and steady-state bare PAH fraction | dimensionless |
| $dP/dE^*$ | Differential probability density of energy deposit $E^*$ per passage | $\mathrm{eV^{-1}}$ |
| $j(K_{\rm proj}),\;N_{\rm H_2},\;R_{\rm CSDA}$ | Specific particle intensity, $\mathrm{H_2}$ column density, and CSDA stopping range | $\mathrm{cm^{-2}\,s^{-1}\,sr^{-1}\,eV^{-1}},\;\mathrm{cm^{-2}},\;\mathrm{cm^{-2}}$ |
| $L_{\rm H_2}(K_{\rm proj})$ | Total continuous stopping function per $\mathrm{H_2}$ molecule | $\mathrm{eV\,cm^2}$ |
| $C_{\rm CR},\;\alpha_{\rm CR},\;\beta_{\rm CR},\;\eta$ | {cite:t}`ep-Padovani2018` fit parameters and heavy-nuclei ionisation share ($0.51$) | $\mathrm{cm^{-2}\,s^{-1}\,sr^{-1}\,eV^{-1}},\;\mathrm{dimensionless}$ |
| $\zeta_{\rm CR},\;\zeta({\rm H_2}),\;\zeta_{\rm L},\;\zeta_{\rm H},\;\zeta_{\rm p}({\rm H_2})$ | Primary H rate, $\mathrm{H_2}$ rate ($2\,\zeta_{\rm CR}$), L/H bounds, and proton $\mathrm{H_2}$ rate | $\mathrm{s^{-1}}$ |
| $\zeta_{\rm tot}/\zeta_{\rm prim},\;R_I,\;\phi_s$ | Total-to-primary CR ratio ($1.75$), {cite:t}`ep-Gredel1989` ($1.55$), and secondary factor | dimensionless |
| $x({\rm H_2}),\;\lambda,\;Y_{\rm CRUV}(\lambda)$ | $\mathrm{H_2}$ fraction per H ($0.5$), photon wavelength, and emitted photons per total ionisation | $\mathrm{dimensionless},\;\mathrm{nm},\;\mathrm{nm^{-1}}$ |
| $R_{\rm CRUV},\;F_{\rm CRUV},\;\Phi_{\rm CRUV}$ | CR-UV emissivity ($\mathrm{s^{-1}\,H^{-1}\,nm^{-1}}$), $4\pi$ flux ($\mathrm{cm^{-2}\,s^{-1}\,eV^{-1}}$), integrated flux | $\mathrm{s^{-1}\,H^{-1}\,nm^{-1}},\;\mathrm{cm^{-2}\,s^{-1}\,eV^{-1}},\;\mathrm{cm^{-2}\,s^{-1}}$ |
| $\sigma_{\rm abs},\;C_{\rm ext},\;R_V,\;G_0$ | Dust absorption & extinction per H, Milky Way $R_V$ ($3.1$), and Habing UV field | $\mathrm{cm^2\,H^{-1}},\;\mathrm{cm^2\,H^{-1}},\;\mathrm{dimensionless}$ |
| $T_{\rm gas},\;n_{\rm H},\;n_e$ | Gas kinetic temperature, total H nucleus density, and electron number density | $\mathrm{K},\;\mathrm{cm^{-3}},\;\mathrm{cm^{-3}}$ |
| $n_0,\;w_{\rm j}$ | Jellium peak electron density ($0.15\,\mathrm{a.u.}$) and Gaussian squared width ($2.7\,a_0^2$) | $a_0^{-3},\;a_0^2$ |
| $w_{\rm mf},\;N_{\rm frag}$ | Hybrid multifragmentation weight and {cite:t}`ep-Chabot2020` fragment multiplicity | dimensionless |
| $P_{\rm dest},\;P_{\rm chain},\;C_{\rm lost},\;C_{\rm chain},\;C_{12}$ | Hybrid destruction probabilities and expected carbon-atom losses | $\mathrm{dimensionless},\;\mathrm{C\;atoms}$ |
| $E_0^{\rm CS}$ | Opt-in $\mathrm{C_2H_2^+}$ charge-separation barrier | $\mathrm{eV}$ |
::::

## Energetic particle overview and energy transfer

::::{table} Non-stellar energy and ionisation channels in CALIMA
:name: tbl-ep-agents

| Agent | Dominant astrophysical regime | Activation control | Primary role |
|---|---|---|---|
| Cosmic-ray nuclei & primary electrons ($\mathrm{MeV\text{–}GeV}$) | Ubiquitous; sole ionising particles in dense dark cores | `Params.cosmic_rays = True` (default) where $\zeta_{\rm CR} > 0$ | High-charge steps ($\Delta Z \ge +2$) and `beyond` passages ($E^* > 320\,\mathrm{eV}$ or past charge ceiling); opt-in `"hybrid"` adds $E^* \gtrsim 96\,\mathrm{eV}$ loss |
| Cosmic-ray-induced UV field | Molecular cloud interiors ($G_0 \lesssim 10^{-3}$) | Added automatically with `cosmic_rays` | Low-charge photoionisation ($122\text{–}256\times$ faster than direct passages) |
| Thermal electrons | Ionised and warm/hot gas ($T_{\rm gas} > 0$; significant for $T_{\rm gas} \gtrsim 10^4\,\mathrm{K}$) | `Params.hot_gas = True` (opt-in) | Hydrogen stripping, electronic heating, and ionisation to and past $Z_{\rm top}$ |
| Thermal ions ($\mathrm{H^+}$, $\mathrm{He^+}$, $\mathrm{C^+}$, ...) | Shocked and hot diffuse gas | `Params.hot_gas = True` $+$ non-empty `Environment.ions` (opt-in) | Electronic friction, sub-threshold nuclear heating, and atomic knockouts |
::::

Fast charged projectiles excite PAH electrons via Bethe dipole-oscillator theory summed over the molecule's optical differential oscillator strength $df/dW$ following the delta-oscillator construction of {cite:t}`ep-Liljequist1983`:

$$
\frac{d\sigma_d}{dW} = \frac{2\pi z_{\rm p}^2 e^4}{m_e c^2 \beta_{\rm rel}^2}\,\frac{df/dW}{W}\,L_d(W),
\qquad
\frac{d\sigma_c}{dQ} = \frac{2\pi z_{\rm p}^2 e^4}{m_e c^2 \beta_{\rm rel}^2}\,\frac{df/dW}{Q^2}\,g_{\rm bin}(Q),
$$ (eq-ep-bethe)

where $L_d = \ln(2 m_e c^2 \beta_{\rm rel}^2 \gamma_{\rm rel}^2 / W) - \beta_{\rm rel}^2$ for nuclei and fast electrons ($K_{\rm proj} \ge 10\,\mathrm{keV}$), $L_d = \ln(W/Q_-)$ with $Q_- = (\sqrt{K_{\rm proj}} - \sqrt{K_{\rm proj} - W})^2$ for slower electrons ($W < K_{\rm proj} < 10\,\mathrm{keV}$), and $g_{\rm bin}(Q)$ is the free-electron binary spin/exchange kernel ($1 - \beta_{\rm rel}^2 Q/Q_{\max}$ for nuclei; Møller exchange with $Q_{\max} = K_{\rm proj}/2$ for electrons). At low speeds, all nuclei and $> 10\,\mathrm{keV}$ electrons receive an empirical low-speed correction normalized to NIST PSTAR/ASTAR/ESTAR polystyrene stopping ($\mathrm{C_8H_8}$, {cite:t}`ep-NISTSTAR`), with heavy nuclei ($z_{\rm p} > 2$) scaled further by $(z_{\rm eff}/z_{\rm p})^2$ using the Barkas effective charge $z_{\rm eff} = z_{\rm p}\bigl[1 - \exp(-125\,\beta_{\rm rel}\,z_{\rm p}^{-2/3})\bigr]$ ({cite:t}`ep-Micelotta2011` eq. 9; $\alpha$ particles inherit their effective charge directly through ASTAR); impact cross sections vanish below $10^5\,\mathrm{eV\,u^{-1}}$ where Bethe's logarithm falls below unity. Below $10\,\mathrm{keV}$, electrons receive the binary-encounter acceleration scaling $K_{\rm proj}/(K_{\rm proj} + \mathrm{IP} + W)$ for excitation ({cite:t}`ep-Kim2001`) and $K_{\rm proj}/(K_{\rm proj} + B + U_{\rm orb})$ for ionisation, with $B = \max(W, \mathrm{IP})$. The orbital ratios $U_{\rm orb}/B = 2.0$ (valence) and $1.43$ (carbon $1s$) are median values from CALIMA's Hartree–Fock PAH suite rather than {cite:t}`ep-KimRudd1994`'s lighter atomic tables, and CALIMA keeps the $(K_{\rm proj} + B + U_{\rm orb})^{-1}$ denominator across all molecular charge states (whereas {cite:t}`ep-KimRudd1994` tentatively note $(K_{\rm proj} + B)^{-1}$ for open-shell ions, which would raise cation cross sections by $\sim 1.2\times$).

Outcome mapping splits by transition regime (`impact.deposition`):
- **Distant collisions:** Equivalent to absorbing a virtual photon of energy $W$, inheriting the exact photoionisation yields and photoelectron energy partitions of {doc}`photoionisation`.
- **Close collisions ($W < E_{\rm K}(Z)$):** Recoils exceeding $\mathrm{IP}$ eject a $\delta$-ray and leave the molecule with the same photon hole distribution at $W$; for $W < \mathrm{IP}$, only the high-recoil fraction $\int_{\rm IP}^{Q_{\max}} d\sigma_c / \int_W^{Q_{\max}} d\sigma_c$ ionises ($E^* = 0$), while softer recoils $W < Q < \mathrm{IP}$ deposit their mean recoil energy as vibrational heat without ionising.
- **Carbon K shell ($W \ge 284.2\,\mathrm{eV}$):** Resonant $1s \to \pi^*$ vacancies below $E_{\rm K}(Z)$ keep the excited electron and decay via single ionisation ($\Delta Z = +1$), whereas continuum $1s$ ionisations above $E_{\rm K}(Z)$ undergo Auger decay ($\Delta Z = +2$), both depositing the benzene-derived mean Auger excitation $E_{\rm Aug} = 17.3\,\mathrm{eV}$ ({cite:t}`ep-Huo2022`, {cite:t}`ep-Huo2023`, {cite:t}`ep-Carniato2020`).

The oscillator spectrum $df/dW$ uses CALIMA's TD-LDA Octopus library ({doc}`absorption`, {doc}`octopus-library`) below $130\,\mathrm{eV}$ joined to {cite:t}`ep-Henke1993` atomic C and H above $130\,\mathrm{eV}$ (unaffected by the UV `sigma_scale` factor). It satisfies the Thomas–Reiche–Kuhn sum rule $\int (df/dW)\,dW = 6 N_{\rm C} + N_{\rm H}$ to within $0.2\%\text{–}2.0\%$ (`0.9870`, `0.9976`, `0.9832`, and `0.9796` for $N_{\rm C} = 24, 54, 96,$ and $216$), yielding Bethe mean excitation energies $I_{\rm ex} = 61.15\text{–}63.42\,\mathrm{eV}$—$8\text{–}11\%$ below polystyrene ($68.7\,\mathrm{eV}$), which places proton stopping $+2.1\%$ above NIST at $1\,\mathrm{MeV}$ ($\mathrm{C_{24}H_{12}}$) and within $7\%$ above $3\times 10^5\,\mathrm{eV\,u^{-1}}$ ({numref}`fig-ep-stopping`).

::::{figure} ../../_static/pah_photophysics/07-energetic-particles/stopping.png
:name: fig-ep-stopping
:width: 100%
:alt: Electronic stopping per electron against energy for protons, alphas, and electrons on C24H12 and C54H18 compared with NIST polystyrene.

Electronic stopping cross section per target electron against kinetic energy per nucleon (protons and alphas on $\mathrm{C_{24}H_{12}}$ with low-speed correction, *left*) and kinetic energy (unscaled Bethe electrons on $\mathrm{C_{54}H_{18}}$ without ESTAR or binary-encounter scaling, *right*), comparing CALIMA's Octopus $df/dW$ (solid) and {cite:t}`ep-LiDraine2001` (dashed) against {cite:t}`ep-NISTSTAR` polystyrene data (open circles). *Inset:* Thomas–Reiche–Kuhn sum-rule closure $(6 N_{\rm C} + N_{\rm H})^{-1}\int (df/dW)\,dW$ across $N_{\rm C} = 24, 54, 96$ for both Octopus (filled) and Li & Draine (open).
::::

### Electron-impact ionisation (`Params.electron_ionisation`)

Below a few $\mathrm{keV}$, electron-impact ionisation represents the largest microphysical uncertainty on this page because no absolute laboratory $\sigma_{\rm ion}$ exists for naphthalene or any larger PAH. CALIMA provides the default Bethe dipole-oscillator model (`"model"`) alongside an opt-in Binary-Encounter Bethe scaling (`Params.electron_ionisation = "beb_hf"`) built from Hartree–Fock orbitals across eight PAHs ($N_{\rm C} = 10\text{–}54$, {cite:t}`ep-KimRudd1994` eq. 57) that caps valence ionisation at $\sigma_{\rm BEB}$ and routes the excess into neutral excitation at $E^* = W$ ({numref}`fig-ep-beb`).

::::{figure} ../../_static/pah_photophysics/07-energetic-particles/beb.png
:name: fig-ep-beb
:width: 100%
:alt: Electron-impact ionisation cross section of four PAHs against electron energy for dipole, BEB-scaled, and theoretical peaks.

Total electron-impact ionisation cross sections ($\Delta Z \ge +1$) of anthracene, pyrene, coronene, and circumcoronene comparing direct Hartree–Fock BEB calculations (black), the default dipole model (blue), and the opt-in `"beb_hf"` scaling (red dashed), alongside theoretical peak values from {cite:t}`ep-Krishnadas2024` (HF BEB) and {cite:t}`ep-Baksalary2025` (OVGF BEB on anthracene), plotted at the peak energy of CALIMA's HF BEB curve.
::::

Across $30\,\mathrm{eV}\text{–}5\,\mathrm{keV}$, CALIMA's Hartree–Fock BEB peaks agree with {cite:t}`ep-Krishnadas2024` within $1.2\text{–}2.8\%$ (`28.49` vs. `28.14` $\text{\AA}^2$ for anthracene; `31.87` vs. `30.99` $\text{\AA}^2$ for pyrene) and sit $11.8\%$ below the OVGF anthracene peak of {cite:t}`ep-Baksalary2025` ($32.3\,\text{\AA}^2$), matching the typical $10\text{–}20\%$ spread among quantum theories. Across $30\,\mathrm{eV}\text{–}5\,\mathrm{keV}$, the default dipole model runs $1.16\text{–}1.50\times$ higher than the `"beb_hf"` size fit ($1.16\text{–}1.28\times$ up to coronene, $1.30\text{–}1.50\times$ on circumcoronene; reaching up to $1.80\times$ down to $15\,\mathrm{eV}$). Nearest experimental analogues do not yet break this degeneracy: both models yield $0.73\text{–}0.88$ of measured benzene, toluene, and indene cross sections at $100\text{–}285\,\mathrm{eV}$ ({cite:t}`ep-Bull2014`) and overshoot $\mathrm{C_{60}}$ by $2\text{–}3\times$ ({cite:t}`ep-Foltin1998`), so `"model"` remains the default ({doc}`open-questions`).

## Disc geometry and multi-collision passages

CALIMA models a PAH as a thin circular disc of radius $R_{\rm disc} = 0.9\sqrt{N_{\rm C}}\,\text{\AA}$ and electron-cloud thickness $d_{\rm disc} = 4.31\,\text{\AA}$ ({cite:t}`ep-Micelotta2011`). At incidence angle $\theta$ to the disc normal, a straight trajectory sees projected area $\sigma_g(\theta)$ and undergoes a Poisson-distributed number of collisions with mean $\bar{\nu}_{\rm coll}(\theta)$:

$$
\sigma_g(\theta) = \pi R_{\rm disc}^2 \cos\theta + 2 R_{\rm disc} d_{\rm disc} \sin\theta,
\qquad
\bar{\nu}_{\rm coll}(\theta) = \frac{\sigma_{\rm tot}}{\sigma_g(\theta)}.
$$ (eq-ep-disc)

Because each successive ionisation raises the ionisation potential ($\mathrm{IP}(Z+k)$) along the molecule's charge ladder, CALIMA propagates multi-collision passages as an inhomogeneous uniformised Poisson chain (`impact.passage_outcomes`) using linear zero-padded FFT convolution over $1\,\mathrm{eV}$ energy bins up to $320\,\mathrm{eV}$ and charge steps $\Delta Z = 0 \dots 15$ (or $\Delta Z \le \max(15,\, Z_{\rm top} - Z) + 5$ for emission-limited molecules with $N_{\rm C} \ge 100$), conserving probability to $\le 10^{-12}$ without circular wrap-around. An analogous point-source Poisson chain starting uniformly from the mid-plane ($\bar{\nu}_{\rm coll} = \sigma_{\rm tot} L / (\pi R_{\rm disc}^2 d_{\rm disc})$ along internal path length $L$, in $0.5\,\mathrm{eV}$ bins up to $\Delta Z \le 12$) evaluates secondary internal collisions by escaping photoelectrons and Auger electrons. Any passage exceeding $320\,\mathrm{eV}$ or the tracked $\Delta Z$ ceiling enters the **beyond** flux (`"cr_beyond"` or `"hot_beyond"`), destroying the molecule ($N_{\rm C}$ carbon atoms lost per event, while steps passing $Z_{\rm top}$ inside an emission-limited stack route through proton or $\mathrm{C^+}$ emission as described in {doc}`destruction`). Slow heavy nuclei (`Fe–Ni` and `C–O`), boosted by $z_{\rm eff}^2$, dominate the high-$E^*$ tail ({numref}`fig-ep-estar`).

::::{figure} ../../_static/pah_photophysics/07-energetic-particles/estar.png
:name: fig-ep-estar
:width: 100%
:alt: Deposited internal energy distribution E* per cosmic-ray passage on C24H12 and C54H18 by projectile species.

Internal vibrational energy probability density $dP/dE^*$ per cosmic-ray passage ({cite:t}`ep-Padovani2018` model `L` spectrum) for protons, electrons, `C–O`, and `Fe–Ni` nuclei on neutral $\mathrm{C_{24}H_{12}}$ (*left*) and $\mathrm{C_{54}H_{18}}$ (*right*). Vertical markers indicate the $320\,\mathrm{eV}$ grid ceiling (sole destruction cut of default `"grid_top"`), the opt-in {cite:t}`ep-Chabot2020` multifragmentation line $E^*_{\rm MF}$ (finite only for $Z \ge 2$ on $\mathrm{C_{24}}$), and the opt-in `"hybrid"` ramp window ($E' \in [1.3\,N_{\rm C},\,3.9\,N_{\rm C}]$).
::::

## Cosmic-ray spectra and attenuation

Primary cosmic-ray proton and electron intensities follow the analytic interstellar boundary fits of {cite:t}`ep-Padovani2018` Table 1 attenuated through a molecular hydrogen column $N_{\rm H_2}$ in the continuous-slowing-down approximation ({cite:t}`ep-Padovani2009`, eqs. 21–25):

$$
j(K_{\rm proj}) = C_{\rm CR}\,\frac{K_{\rm proj}^{\alpha_{\rm CR}}}{\bigl(K_{\rm proj} + K_{\rm br}\bigr)^{\beta_{\rm CR}}},
\qquad
j(K_{\rm proj}, N_{\rm H_2}) = j(K_0)\,\frac{L_{\rm H_2}(K_0)}{L_{\rm H_2}(K_{\rm proj})},
\qquad
R_{\rm CSDA}(K_0) = R_{\rm CSDA}(K_{\rm proj}) + N_{\rm H_2},
$$ (eq-ep-cr-csda)

where $L_{\rm H_2}(K_{\rm proj})$ ($\mathrm{eV\,cm^2}$) comes from NIST PSTAR, ASTAR, and ESTAR $\mathrm{H_2}$-gas stopping tables (`pycalima.pahchem.cosmic_rays`), neglecting pion losses above $\sim 10^{24}\,\mathrm{cm^{-2}}$. The entire interstellar particle suite (protons, heavy nuclei, and electrons) is represented by a linear blend between model `L` (Voyager 1 lower bound) and model `H` (upper bound) evaluated at the standard $N_{\rm H_2} = 10^{21}\,\mathrm{cm^{-2}}$ column ({numref}`tbl-ep-cr-spectra`); outside the bracket $[\zeta_{\rm L},\,\zeta_{\rm H}]$, the nearest bound is scaled linearly to match the cell's primary rate $\zeta({\rm H_2}) = 2\,\zeta_{\rm CR}$ (RAMSES-RTZ's convention, vs. $2.3\,\zeta_{\rm CR}$ in {cite:t}`ep-GlassgoldLanger1974`). At $N_{\rm H_2} = 10^{21}\,\mathrm{cm^{-2}}$, CALIMA reproduces the CRISpy primary $\zeta({\rm H_2})$ rates to $< 1\%$ ($2.77\times 10^{-17}$ and $5.84\times 10^{-16}\,\mathrm{s^{-1}}$ for `L` and `H` vs. $2.75\times 10^{-17}$ and $5.84\times 10^{-16}\,\mathrm{s^{-1}}$).

Heavy nuclei are carried in eleven representative $(z_{\rm p}, A_{\rm nuc})$ groups (`He` to `Fe–Ni`) with relative abundances from {cite:t}`ep-PDG2022` Table 30.1 at $10.6\,\mathrm{GeV\,u^{-1}}$ scaled so that all nuclei together add $\eta = 0.51$ of the protons' primary $\mathrm{H_2}$ ionisation $\zeta_{\rm p}({\rm H_2})$ ({cite:t}`ep-Padovani2009` Appendix A), assuming a common proton spectral shape per nucleon and $z_{\rm eff}^2$ scaling. All charge states are marked live in any cell with $\zeta_{\rm CR} > 0$, while cells with $\zeta_{\rm CR} = 0$ incur zero overhead.

::::{table} Interstellar cosmic-ray spectral parameters (`pycalima.pahchem.cosmic_rays`)
:name: tbl-ep-cr-spectra

| Component | $C_{\rm CR}$ ($\mathrm{cm^{-2}\,s^{-1}\,sr^{-1}\,eV^{-1}}$) | $K_{\rm br}$ | $\alpha_{\rm CR}$ | $\beta_{\rm CR}$ | Notes |
|---|---|---|---|---|---|
| Protons (`"L"`) | $2.4\times 10^{15}$ | $650\,\mathrm{MeV}$ | $+0.1$ | $2.8$ | Voyager 1 lower bound ({cite:t}`ep-Padovani2018`) |
| Protons (`"H"`) | $2.4\times 10^{15}$ | $650\,\mathrm{MeV}$ | $-0.8$ | $1.9$ | Low-energy upper bound ({cite:t}`ep-Padovani2018`) |
| Primary electrons | $2.1\times 10^{18}$ | $710\,\mathrm{MeV}$ | $-1.3$ | $1.9$ | Added identically to `L` and `H` |
| Heavy nuclei ($11$ groups) | scaled (`L`/`H`) | $650\,\mathrm{MeV\,u^{-1}}$ | $+0.1/-0.8$ | $2.8/1.9$ | {cite:t}`ep-PDG2022` mix normalised to $+0.51\,\zeta_{\rm p}({\rm H_2})$ |
::::

## Cosmic-ray-induced UV field

In molecular regions ($x({\rm H_2}) = n({\rm H_2})/n_{\rm H} = 0.5$ default), cosmic rays and their secondary electrons collisionally excite $\mathrm{H_2}$ Lyman–Werner bands and atomic $\mathrm{H}$ Ly$\alpha$, generating an internal $4\pi$ photon flux attenuated locally by dust ({cite:t}`ep-Heays2017` eqs. 16–18):

$$
R_{\rm CRUV}(\lambda) = \left(\frac{\zeta_{\rm tot}}{\zeta_{\rm prim}}\right)\,\zeta({\rm H_2})\,x({\rm H_2})\,Y_{\rm CRUV}(\lambda),
\qquad
F_{\rm CRUV}(E_{\rm ph}) = \frac{R_{\rm CRUV}(\lambda)}{\sigma_{\rm abs}(E_{\rm ph})}\,\left|\frac{d\lambda}{dE_{\rm ph}}\right|,
$$ (eq-ep-cr-uv)

with $|d\lambda/dE_{\rm ph}| = h_{\rm P} c / E_{\rm ph}^2$, where $Y_{\rm CRUV}(\lambda)$ ($\mathrm{nm^{-1}}$) is the emitted photon yield per *total* $\mathrm{H_2}$ ionisation ({cite:t}`ep-Gredel1989` p. 290, eqs. 4–5, who divide by $R_I = 1.55$ total ionisations per primary, consistent with {cite:t}`ep-Padovani2024` Appendix A) and $\zeta_{\rm tot}/\zeta_{\rm prim} = 1.75$ converts **from the primary rate $\zeta({\rm H_2}) = 2\,\zeta_{\rm CR}$ to the total $\mathrm{H_2}$ ionisation rate** (matching CRISpy at $N_{\rm H_2} = 10^{21}\,\mathrm{cm^{-2}}$, and following the same total-ionisation scaling convention as RAMSES-RTZ's $1+\phi_s = 1.67$ in neutral gas). Discretely, CALIMA evaluates photon counts per energy cell from differences in the cumulative yield divided by cell width $\Delta E_{\rm ph}$. The default `"heays17"` source (injected automatically when $\zeta_{\rm CR} > 0$) digitises {cite:t}`ep-Heays2017` Fig. 32 ($0.3627$ per total $\to 0.635$ photons per primary ionisation), whereas the opt-in `"crispy"` source supplies escaping Lyman–Werner lines ($1.22$ photons per primary ionisation, zero Ly$\alpha$, already inclusive of secondaries). Dust absorption $\sigma_{\rm abs} = C_{\rm ext}(1 - \mathrm{albedo})$ adopts {cite:t}`ep-Draine2003` Milky Way $R_V = 3.1$ grains ($1.2\text{–}1.4\times$ higher than {cite:t}`ep-HensleyDraine2023` across $100\text{–}150\,\mathrm{nm}$). Line self-shielding by $\mathrm{H_2}$ and photons above $13.6\,\mathrm{eV}$ are omitted ({numref}`fig-ep-cr-uv`).

::::{figure} ../../_static/pah_photophysics/07-energetic-particles/cr_uv.png
:name: fig-ep-cr-uv
:width: 100%
:alt: CR-induced UV spectrum, PAH photoionisation rate versus zeta_CR, and integrated photon flux comparison against literature.

*Left:* Cosmic-ray-induced UV photon flux $F_{\rm CRUV}(E_{\rm ph})$ at $\zeta({\rm H_2}) = 10^{-17}\,\mathrm{s^{-1}}$ for `"heays17"` and `"crispy"`. *Middle:* Resulting neutral $\mathrm{C_{24}H_{12}}$ and $\mathrm{C_{54}H_{18}}$ photoionisation rates against $\zeta_{\rm CR}$. *Right:* Band-integrated UV flux $\Phi_{\rm CRUV}$ comparing CALIMA's `"heays17"` and `"crispy"` sources (defined **per primary** $\zeta({\rm H_2}) = 10^{-17}\,\mathrm{s^{-1}}$) alongside literature benchmarks from {cite:t}`ep-PrasadTarafdar1983` ($794$), {cite:t}`ep-CecchiPestelliniAiello1992` ($1760$), and {cite:t}`ep-Padovani2024` eq. 26 ($457\,\mathrm{photons\,cm^{-2}\,s^{-1}}$ **per total** $\zeta = 10^{-17}\,\mathrm{s^{-1}}$).
::::

At $\zeta({\rm H_2}) = 10^{-17}\,\mathrm{s^{-1}}$, `"heays17"` yields $\Phi_{\rm CRUV} = 3893\,\mathrm{photons\,cm^{-2}\,s^{-1}}$ and `"crispy"` yields $6077\,\mathrm{photons\,cm^{-2}\,s^{-1}}$ ($1.56\times$ `"heays17"`). Compared with {cite:t}`ep-Padovani2024` eq. 26 ($457\,\mathrm{photons\,cm^{-2}\,s^{-1}}$ per total $\zeta$), CALIMA's `"heays17"` flux is $8.5\times$ higher ($4.9\times$ per total ionisation) because `cr_uv` evaluates the isotropic $4\pi$ mean-intensity photon flux ($R_{\rm CRUV}/\sigma_{\rm abs}$) rather than a specific one-sided directional integral, includes the $1.75\times$ primary-to-total conversion, and omits discrete line attenuation by $\mathrm{H_2}$, $\mathrm{H}$, $\mathrm{CO}$, and $\mathrm{N_2}$ ({cite:t}`ep-Padovani2024`). Over $\zeta_{\rm CR} = 10^{-17}\text{–}10^{-15}\,\mathrm{s^{-1}}$, CR-UV photoionises neutral $\mathrm{C_{24}H_{12}}$ and $\mathrm{C_{54}H_{18}}$ **$122\text{–}256\times$ faster** than direct cosmic-ray passages and exceeds dark-cloud starlight ($G_0 = 10^{-3}$) above $\zeta_{\rm CR} \approx 1.5\times 10^{-16}\,\mathrm{s^{-1}}$ ({numref}`fig-ep-cr-vs-zeta`). On compact $\mathrm{C_{54}H_{18}}$, dark-cell destruction remains controlled by direct high-$E^*$ passages ($1.03\times$ change with vs. without CR-UV); on smaller $\mathrm{C_{24}H_{12}}$, however, CR-UV cation shifting raises dark-cell destruction events by $1.77\times$ at $\zeta_{\rm CR} = 10^{-16}$, $6.42\times$ at $3\times 10^{-16}$, and $11.1\times$ at $10^{-15}\,\mathrm{s^{-1}}$ ({numref}`fig-ep-cr-vs-zeta`, *right*).

::::{figure} ../../_static/pah_photophysics/07-energetic-particles/cr_vs_zeta.png
:name: fig-ep-cr-vs-zeta
:width: 100%
:alt: Ionisation rate, deposited or absorbed energy, and dark-cell destruction events against zeta_CR for direct cosmic rays, CR-UV, and starlight.

Comparison per neutral molecule ($\mathrm{C_{24}H_{12}}$ solid, $\mathrm{C_{54}H_{18}}$ dashed) against $\zeta_{\rm CR}$: ionisation rate (*left*), mean energy per second ($E^*$ for passages vs. total absorbed photon power including photoelectron kinetic energy, *middle*), and dark-cell ($G_0 = 10^{-3}$) destruction events (*right*) with and without CR-UV. Horizontal lines mark dark ($G_0 = 10^{-3}$) and diffuse ($G_0 = 1.7$) starlight in the *left* and *middle* panels, and the $\zeta_{\rm CR} = 0$ dark-cell baseline for $\mathrm{C_{24}H_{12}}$ in the *right* panel (the $\mathrm{C_{54}H_{18}}$ baseline lies below $10^{-20}\,\mathrm{s^{-1}}$).
::::

## Hot ionised gas (opt-in, `Params.hot_gas`)

Enabling `Params.hot_gas = True` passes thermal Maxwellian electrons (active for any $T_{\rm gas} > 0$) and gas-phase ions supplied via `Environment.ions` (`H+`, `He+`, `C+`, ...) through the same collision engine, with three plasma additions (`pycalima.pahchem.impact`):

- **Electrostatic focusing (`ds87`):** Thermal projectile entry rates are scaled by the energy-resolved {cite:t}`ep-DraineSutin1987` Coulomb-plus-image conducting-sphere cross section (with impact kinetic energy shifted by $U_{\rm Coul} = z_{\rm p} Z e^2 / R_{\rm disc}$, where $z_{\rm p} = -1$ for electrons). Arriving electrons must also stop inside the disc to capture, though above $Z \ge +2$ stopping probability is anchored near the neutral target's peak plus $U_{\rm Coul}$ because PAH stopping measurements do not exist ({doc}`open-questions`).
- **Electronic friction & sub-threshold elastic heat:** Along $3\mathrm{D}$ chords through a Gaussian jellium valence slab ($n_{\rm jell}(x) = n_0 \exp(-x^2 / w_{\rm j})$, with $n_0 = 0.15\,\mathrm{a.u.}$ and squared-width parameter $w_{\rm j} = 2.7\,a_0^2$, corresponding to a $1/e$ half-width $\sqrt{2.7} \approx 1.64\,a_0$; {cite:t}`ep-Micelotta2010b` eqs. 4–7), slow ions lose energy via the LDA electronic friction tables of {cite:t}`ep-Gerrits2020` (reproducing {cite:t}`ep-PuskaNieminen1983`; CALIMA tabulates $z_{\rm p} = 1\text{–}30$ from their $Z = 1\text{–}92$ dataset) plus sub-threshold elastic collisions below $E_{\rm disp}$ (included as internal heating, whereas {cite:t}`ep-Micelotta2010b` omit them; dominant below $10^6\,\mathrm{K}$ for $\mathrm{He}$ and $\mathrm{C}$).
- **Elastic knockouts (`Params.knockout_t0`):** Universal {cite:t}`ep-Ziegler1985` / {cite:t}`ep-Micelotta2010a` nuclear cross sections eject target atoms whenever recoil exceeds $E_{\rm disp} = 23.3\,\mathrm{eV}$ for C (semi-empirical cation displacement threshold of {cite:t}`ep-Stockett2015`; $27.0\,\mathrm{eV}$ MD) and $9.0\,\mathrm{eV}$ for H ({cite:t}`ep-Chen2014`, {cite:t}`ep-Postma2014`), without the geometric factor $1/2$ in {cite:t}`ep-Micelotta2010a` eq. 22. Opting into `"micelotta10"` ($7.5\,\mathrm{eV}$) increases knockouts by $\sim 10^3\times$ at $3\times 10^4\,\mathrm{K}$ and $21\times$ at $10^5\,\mathrm{K}$.

For $\mathrm{C_{216}H_{36}}$ in {cite:t}`ep-Micelotta2010b` Table 3 environments (`M82`, `M17`, `N132D`, and `Orion`), CALIMA reproduces lifetimes within factors of $0.73\text{–}1.46$: $184\,\mathrm{yr}$, $7.5\,\mathrm{yr}$, $0.22\,\mathrm{yr}$, and $1.9\times 10^7\,\mathrm{yr}$ (against $162\,\mathrm{yr}$, $8.2\,\mathrm{yr}$, $0.3\,\mathrm{yr}$, and $1.3\times 10^7\,\mathrm{yr}$). Across uniform $n_e = n(\mathrm{H^+}) = 1\,\mathrm{cm^{-3}}$ hot-gas temperatures ($n(\mathrm{H}) = 10^{-4}\,\mathrm{cm^{-3}}$, $n(\mathrm{He^+}) = 0.1\,\mathrm{cm^{-3}}$, $n(\mathrm{C^+}) = 10^{-4}\,\mathrm{cm^{-3}}$, $G_0 = 1$; {numref}`fig-ep-hot-gas`), however, CALIMA diverges systematically from {cite:t}`ep-Micelotta2010b` for physically distinct reasons revealed by channel decomposition across $3\times 10^4\text{–}10^8\,\mathrm{K}$ ({numref}`tbl-ep-hot-breakdown`, which also reports standalone runs for $\mathrm{C_{216}H_{36}}$ not plotted in the figure).

::::{figure} ../../_static/pah_photophysics/07-energetic-particles/hot_gas.png
:name: fig-ep-hot-gas
:width: 100%
:alt: Mean charge, carbon-loss and event lifetimes, and carbon loss relative to Micelotta et al. (2010b) against gas temperature.

Hot-gas evolution of $N_{\rm C} \approx 50$ ($\mathrm{C_{54}H_{18}}$) and $N_{\rm C} \approx 100$ ($\mathrm{C_{96}H_{24}}$) PAHs at $n_e = n({\rm H^+}) = 1\,\mathrm{cm^{-3}}$, $n({\rm H}) = 10^{-4}\,\mathrm{cm^{-3}}$, $G_0 = 1$ under default `"grid_top"` routing: mean charge $\langle Z \rangle$ (*left*), lifetimes $N_{\rm C}/\text{carbon}$ and $1/\text{events}$ against {cite:t}`ep-Micelotta2010b` Table 2 electron$+$ion fits (*middle*), and carbon-loss ratio `CALIMA / Micelotta+10b` (*right*).
::::

::::{table} Hot-gas channel breakdown across $T_{\rm gas} = 3\times 10^4\text{–}10^8\,\mathrm{K}$ ($n_e = n({\rm H^+}) = 1\,\mathrm{cm^{-3}}$, $n({\rm H}) = 10^{-4}\,\mathrm{cm^{-3}}$, $G_0 = 1$)
:name: tbl-ep-hot-breakdown

| Species ($Z_{\rm top}$, ceiling) | $T_{\rm gas}$ ($\mathrm{K}$) | $\langle Z \rangle$ | Dominant event shares ($\ge 0.5\%$) | `CALIMA / M10b` carbon ratio |
|---|---|---|---|---|
| $\mathrm{C_{54}H_{18}}$ ($10$, explosion) | $3\times 10^4$ / $10^5$ / $3.2\times 10^5$ | $-0.79$ / $+0.20$ / $3.08$ | $\mathrm{C_3}$ ($91.5\text{–}92.0\%$), $\mathrm{C}$ ($4.9\text{–}6.6\%$), $\mathrm{C_2}$ ($1.9\text{–}3.0\%$) | $632\times$ / $4.24\times$ / $0.98\times$ |
| $\mathrm{C_{54}H_{18}}$ ($10$, explosion) | $10^6$ / $3.2\times 10^6$ / $3.2\times 10^7$ / $10^8$ | $8.64$ / $9.83$ / $9.99$ / $10.00$ | $\mathrm{C_3}$ ($40.9\text{–}81.7\%$), `explosions` ($11.0\text{–}55.3\%$), $\mathrm{C},\mathrm{C_2}$ | $2.64\times$ / $5.04\times$ / $18.5\times$ / $12.2\times$ |
| $\mathrm{C_{96}H_{24}}$ ($19$, explosion) | $3\times 10^4\text{–}10^6$ | $-0.94$ to $12.65$ | `fold` ($99.5\text{–}100.0\%$, $\Delta N_{\rm C} = 0$) | $0.005\text{–}0.12\times$ |
| $\mathrm{C_{96}H_{24}}$ ($19$, explosion) | $3.2\times 10^6$ / $10^7$ / $3.2\times 10^7$ / $10^8$ | $18.55$ / $18.94$ / $18.99$ / $19.00$ | `fold` ($62.7\text{–}83.0\%$), `explosions` ($16.5\text{–}36.6\%$), $\mathrm{C_3}$ ($3.2\%$) | $11.8\times$ / $33.3\times$ / $76.9\times$ / $27.9\times$ |
| $\mathrm{C_{216}H_{36}}$ ($29$, emission) | $3\times 10^4\text{–}10^6$ | $-0.94$ to $17.62$ | `fold` ($99.0\text{–}100.0\%$), `knockout` ($0.6\text{–}1.0\%$ at $\ge 3\times 10^5\,\mathrm{K}$) | $0.0008\text{–}0.053\times$ |
| $\mathrm{C_{216}H_{36}}$ ($29$, emission) | $3\times 10^6$ / $10^7$ / $10^8$ | $28.31$ / $28.92$ / $29.00$ | `Cp` ($60.0\text{–}86.1\%$), `fold` ($13.2\text{–}39.2\%$), `knockout` ($0.7\text{–}0.8\%$), `hot_beyond` ($1.0\%$) | $0.38\times$ / $1.58\times$ / $3.74\times$ |
::::

::::{admonition} Extra: Physical origin of the hot-gas discrepancies vs. Micelotta et al. (2010b)
:class: calima-extra

Across every $T_{\rm gas} = 3\times 10^4\text{–}10^8\,\mathrm{K}$ cell in {numref}`tbl-ep-hot-breakdown`, thermal gas collisions drive $f(N_{\rm H} = 0) = 1.000$ (complete H stripping). Two physical differences explain why carbon loss differs from {cite:t}`ep-Micelotta2010b`:

1. **Sublimation + zero-carbon cage folding ($3\times 10^4\text{–}10^6\,\mathrm{K}$):** On $\mathrm{C_{54}H_{18}}$ ($N_{\rm C} < 66$), bare $\mathrm{C_3}$ sublimation supplies $91.5\text{–}92.0\%$ of events and stays collisionally active below {cite:t}`ep-Micelotta2010b`'s threshold cutoff ($632\times$ at $3\times 10^4\,\mathrm{K}$, $589\times$ even at $G_0 = 0$). Conversely, $\mathrm{C_{96}H_{24}}$ and $\mathrm{C_{216}H_{36}}$ ($N_{\rm C} \ge 66$) lose $99\text{–}100\%$ of molecules through `"fold"` ($\Delta N_{\rm C} = 0$), so they are rapidly destroyed ($1/\text{events} = 0.0057\text{–}0.028\,\mathrm{yr}$ over $3.2\times 10^5\text{–}10^8\,\mathrm{K}$) while registering almost zero carbon-atom mass loss ($0.0008\text{–}0.12\times$ of Micelotta et al.).
2. **Coulomb explosions and $\mathrm{C^+}$ emission at $Z_{\rm top}$ ($\ge 10^6\,\mathrm{K}$):** Thermal ionisations saturate $\langle Z \rangle \to Z_{\rm top}$ ($10$, $19$, and $29$). Subsequent ionisations trigger `"explosions"` ($\Delta N_{\rm C} = N_{\rm C}$, $11\text{–}55\%$ of events on $\mathrm{C_{54}}$ and $17\text{–}37\%$ on $\mathrm{C_{96}}$, pushing carbon loss up to $18.5\times$ on $\mathrm{C_{54}}$ and $76.9\times$ on $\mathrm{C_{96}}$ at $3.2\times 10^7\,\mathrm{K}$) or $\mathrm{C^+}$ emission (`"Cp"`, $60\text{–}86\%$ of events on emission-limited $\mathrm{C_{216}}$). Because neither the sub-barrier collisional breakdown nor bare hot-bath carbon yields are yet experimentally anchored, `Params.hot_gas` remains opt-in.
::::

## Destruction routing of large deposits (`Params.passage_multifragmentation`)

Every passage landing above $E^* > 320\,\mathrm{eV}$ or past the tracked $\Delta Z$ ceiling ($\Delta Z > 15$, or $\max(15, Z_{\rm top}-Z)+5$ when emission-limited) enters `"beyond"` ($N_{\rm C}$ carbon atoms lost, or proton / $\mathrm{C^+}$ emission past an emission-limited $Z_{\rm top}$). For energetic deposits remaining *inside* the grid ($30 \lesssim E^* \le 320\,\mathrm{eV}$), `Params.passage_multifragmentation` selects how internal energy translates into carbon-skeleton loss ({numref}`tbl-ep-routings`, {numref}`fig-ep-routing`).

::::{table} Passage multifragmentation routing options (`Params.passage_multifragmentation`)
:name: tbl-ep-routings

| Option | Physical model inside $E^* \le 320\,\mathrm{eV}$ | Status |
|---|---|---|
| `"grid_top"` (default) | Single standard cascade outcome ($\mathrm{H}$, $\mathrm{H_2}$, or first $\mathrm{C_2H_2}$); zero multifragmentation | Underestimates destruction above $\sim 50\,\mathrm{eV}$ |
| `"fragmentation_chain"` | Legacy collision cascade using {cite:t}`ep-Micelotta2011` $\mathrm{H}/\mathrm{H_2}/\mathrm{C_2}$ parameters ($4.6\,\mathrm{eV}$ $\mathrm{C_2}$) above $30\,\mathrm{eV}$ | Legacy comparison path |
| `"chabot20"` | Step-function destruction above {cite:t}`ep-Chabot2020` $\mathrm{C_{60}}$ empirical line ($E^*_{\rm MF}(Z/N_{\rm C})$; infinite for $Z/N_{\rm C} < 3/60$) | Legacy comparison path |
| `"hybrid"` | Full molecule-specific cascade transitioning above H shell into {cite:t}`ep-Chabot2020` multifragmentation | Active research candidate (under study) |
::::

In the opt-in `"hybrid"` model (`population.passage_hybrid`), a passage product at charge $Z$ first runs through its exact state-resolved loss chain (over $\mathrm{H}$, $\mathrm{H_2}$, $\mathrm{C_2H_2}$, $\mathrm{H^+}$, and bare sublimation/folding, yielding chain destruction probability $P_{\rm chain}$ and carbon loss $C_{\rm chain}$, subtracting the molecule's first-event book so nothing is double-counted). Defining the non-decreasing post-hydrogen-shell energy $E'(E^*) = \max_{\tilde E \le E^*}\max\!\bigl(0,\,\tilde E - H(\tilde E)\,(E_0^{\rm H} + 1.0\,\mathrm{eV})\bigr)$ with $E_0^{\rm H} = \texttt{Params.h\_even[0]}$ ($4.41\,\mathrm{eV}$)—which reaches the bare multifragmentation onset $1.3\,N_{\rm C}\,\mathrm{eV}$ ($\sim 80\,\mathrm{eV}$ for $\mathrm{C_{60}^+}$, widening over a factor-3 ramp up to $240\,\mathrm{eV}$, {cite:t}`ep-Campbell1996`, {cite:t}`ep-Zhen2014`, {cite:t}`ep-Chabot2020`) near $1.3\,N_{\rm C} + 5.4\,N_{\rm H}\,\mathrm{eV}$ ($96$, $168$, and $254\,\mathrm{eV}$ for intact $\mathrm{C_{24}}$, $\mathrm{C_{54}}$, and $\mathrm{C_{96}}$)—a logarithmic ramp blends into multifragmentation:

$$
w_{\rm mf} = \mathrm{clip}\!\left[\frac{\ln\bigl(E' / (1.3\,N_{\rm C})\bigr)}{\ln 3},\,0,\,1\right],
\qquad
P_{\rm dest} = P_{\rm chain} + w_{\rm mf}(1 - P_{\rm chain}),
\qquad
C_{\rm lost} = \min\!\Bigl(N_{\rm C},\; C_{\rm chain} + w_{\rm mf}\max\bigl(0,\,C_{12} - C_{\rm chain}\bigr)\Bigr),
$$ (eq-ep-hybrid)

where $C_{12}$ comes from {cite:t}`ep-Chabot2020` eqs. 12–15, producing $N_{\rm frag} = (E'/E_{\rm bond})\,\frac{5}{6}(1 - Z/N_{\rm C})$ fragments with $E_{\rm bond} = 7.4\,\mathrm{eV}$ (half $\mathrm{C_2}$, half splitting the residual core, counting carbon outside the largest fragment as lost). Notice {eq}`eq-ep-hybrid` holds the $1.3\,\mathrm{eV\,C^{-1}}$ switch independent of charge—omitting the charge-dependent onset lowering measured in $\mathrm{C_{60}^{3+/4+/5+}}$ ($0.67\,\mathrm{eV\,C^{-1}}$ at $4+/5+$; {cite:t}`ep-Martin2008`, {cite:t}`ep-Qian2013`)—and rests on no PAH data above $40\,\mathrm{eV}$ for $N_{\rm C} \ge 40$. An optional charge-separation channel (`Params.passage_charge_separation = True`, default `False`) adds $\mathrm{C_2H_2^+}$ ejection for $Z \ge +2$ at barrier

$$
E_0^{\rm CS}(N_{\rm C}, Z) = \max\!\left(0,\; 13.4 - 3.2\,Z\sqrt{\frac{24}{N_{\rm C}}},\; 6.30 - 2.88\,\frac{Z}{\sqrt{N_{\rm C}}}\right)\;\mathrm{eV},
$$ (eq-ep-charge-sep)

combining {cite:t}`ep-Huo2022` coronene dissociation thresholds ($7.0$, $3.8\,\mathrm{eV}$ at $Z = 2, 3$) with {cite:t}`ep-Holm2011`'s proton barrier fit ({eq}`eq-de-proton-barrier` in {doc}`destruction`), giving $E_0^{\rm CS} = 5.0\,\mathrm{eV}$ on anthracene$^{2+}$ vs. {cite:t}`ep-Martin2012`'s observation that $\mathrm{C_2H_2^+}$ requires $\sim 4\,\mathrm{eV}$ more mean excitation than neutral $\mathrm{C_2H_2}$.

::::{figure} ../../_static/pah_photophysics/07-energetic-particles/routing.png
:name: fig-ep-routing
:width: 100%
:alt: Probability of destruction and carbon atoms lost against internal energy E* for C24H12 and C96H24 dications under five routings.

Destruction probability (*top*) and expected carbon atoms lost (*bottom*) per $Z = +2$ passage product against $E^*$ for $\mathrm{C_{24}H_{12}^{2+}}$ (*left*) and $\mathrm{C_{96}H_{24}^{2+}}$ (*right*) across all routings ({numref}`tbl-ep-routings`). For `"grid_top"`, the curve shows the first $\mathrm{C_2H_2}$ loss event counted by the population; the shaded region marks the `"hybrid"` multifragmentation ramp $w_{\rm mf} \in (0, 1)$, and the vertical black line marks the $320\,\mathrm{eV}$ grid ceiling. On $\mathrm{C_{96}H_{24}^{2+}}$, `"hybrid"` destruction opens near $110\,\mathrm{eV}$ via bare folding ($\Delta N_{\rm C} = 0$) before losing carbon above $\sim 170\,\mathrm{eV}$. At $Z = +2$, `"hybrid"` and `"hybrid"` $+\;\mathrm{C_2H_2^+}$ coincide; the net population boost arises from higher-charge passage products ($Z \ge +3$).
::::

In a shielded dark cell ($G_0 = 10^{-3}$, $\zeta_{\rm CR} = 10^{-16}\,\mathrm{s^{-1}}$), switching from `"grid_top"` to `"hybrid"` raises cosmic-ray destruction events by $1.29\times$ ($\mathrm{C_{24}H_{12}}$) and $3.31\times$ ($\mathrm{C_{54}H_{18}}$) and carbon loss by $1.23\times$ and $2.14\times$; adding `passage_charge_separation = True` boosts events to $2.11\times$ and $7.18\times$ ($1.44\times$ and $2.77\times$ in carbon) via $Z \ge +3$ products, and accelerates hot-gas carbon loss for $N_{\rm C} \ge 100$ by $4\text{–}11\times$ at $10^6\,\mathrm{K}$. Both `"hybrid"` and `passage_charge_separation` remain opt-in pending dedicated DFT and experimental constraints on $\mathrm{C_2H_2^+}$ and high-energy yields ({doc}`open-questions`).

## Parameters

::::{table} Energetic-particle parameters, defaults, and provenance
:name: tbl-ep-params

| Parameter / model choice | Default value | Provenance |
|---|---|---|
| `Params.cosmic_rays` | `True` ($\zeta_{\rm CR} > 0$) | Interstellar {cite:t}`ep-Padovani2018` L/H blend $+$ {cite:t}`ep-PDG2022` nuclei normalised by $\eta = 0.51$ ({cite:t}`ep-Padovani2009`); secondary gas electrons omitted |
| Oscillator strength $df/dW$ | Octopus TD-LDA ($\le 130\,\mathrm{eV}$) $+$ Henke ($> 130\,\mathrm{eV}$) | **DFT** $+$ **measured** atomic X-ray ({cite:t}`ep-Henke1993`); close valence hole equals photon hole (**assumption**) |
| `Params.electron_ionisation` | `"model"` (dipole); `"beb_hf"` opt-in | **Model** ($1.16\text{–}1.50\times$ above `"beb_hf"` over $30\,\mathrm{eV}\text{–}5\,\mathrm{keV}$; no lab PAH $\sigma_{\rm ion}$) |
| Carbon $K$-shell collisions | $\Delta Z = +1$ ($< E_{\rm K}$), $+2$ ($\ge E_{\rm K}$); $E_{\rm Aug} = 17.3\,\mathrm{eV}$ | **Measured** branching ({cite:t}`ep-Huo2022`) $+$ **experiment / DFT** benzene excitation ({cite:t}`ep-Carniato2020`, {cite:t}`ep-Huo2023`) |
| `Environment.field_cr_uv` | `None` (runtime sets `"heays17"`, $\zeta_{\rm tot}/\zeta_{\rm prim} = 1.75$); `"crispy"` opt-in | **Model** ({cite:t}`ep-Heays2017`, {cite:t}`ep-Gredel1989`) on {cite:t}`ep-Draine2003` dust; $x({\rm H_2}) = 0.5$ |
| `Params.hot_gas` / `Environment.ions` | `False` / `()` (electrons any $T_{\rm gas} > 0$; ions need `Environment.ions`) | Opt-in; {cite:t}`ep-DraineSutin1987` `ds87` focusing $+$ {cite:t}`ep-Gerrits2020` friction (**DFT/LDA**) |
| `Params.knockout_t0` | `"stockett15"` ($23.3\,\mathrm{eV}$ C, $9.0\,\mathrm{eV}$ H) | Semi-empirical cation displacement (**measured** $+$ MD, {cite:t}`ep-Stockett2015`; opt-in `"micelotta10"` $7.5\,\mathrm{eV}$) |
| `Params.passage_multifragmentation` | `"grid_top"`; `"hybrid"` opt-in | Single-cascade default; opt-in `"hybrid"` extrapolates $\mathrm{C_{60}}$ ($1.3\,\mathrm{eV\,C^{-1}}$, $7.4\,\mathrm{eV}$) (**assumption**) |
| `Params.passage_charge_separation` | `False` | Opt-in $\mathrm{C_2H_2^+}$ via {eq}`eq-ep-charge-sep` ({cite:t}`ep-Huo2022` $+$ {cite:t}`ep-Holm2011`; **assumption** above $N_{\rm C} = 24$) |
::::

## Validation

Unit and integration invariants verify exact probability and passage conservation to $10^{-12}\text{–}10^{-16}$, zero overhead when $\zeta_{\rm CR} = 0$, complete independence of gas heat and electron balance from passage routing, full schema consistency with CALIMA's grain-size solver, and quantitative reproduction of literature benchmarks ({numref}`tbl-ep-validation`).

::::{table} Quantitative comparison against experimental and literature energetic-particle benchmarks
:name: tbl-ep-validation

| Benchmark | Published reference | CALIMA result and status |
|---|---|---|
| Electronic stopping ({cite:t}`ep-NISTSTAR`) | NIST PSTAR/ASTAR/ESTAR polystyrene ($I_{\rm ex} = 68.7\,\mathrm{eV}$) | **Reproduced within $\le 7\%$** from $3\times 10^5\,\mathrm{eV\,u^{-1}}$ ($+2.1\%$ at $1\,\mathrm{MeV}$ for $\mathrm{C_{24}}$; $I_{\rm ex} = 61.2\text{–}63.4\,\mathrm{eV}$) |
| Thomas–Reiche–Kuhn sum rule | Exact $6 N_{\rm C} + N_{\rm H}$ | **Within $0.2\text{–}2.0\%$** (`0.980–0.998` for $N_{\rm C} = 24\text{–}216$) |
| Cosmic-ray $\zeta({\rm H_2})$ at $10^{21}\,\mathrm{cm^{-2}}$ | CRISpy `L` ($2.75\times 10^{-17}$), `H` ($5.84\times 10^{-16}\,\mathrm{s^{-1}}$) | **Within $< 1\%$** ($2.77\times 10^{-17}$ and $5.84\times 10^{-16}\,\mathrm{s^{-1}}$) |
| Electron-impact $\sigma_{\rm ion}$ | HF BEB peaks (`28.14`, `30.99` $\text{\AA}^2$, {cite:t}`ep-Krishnadas2024`); {cite:t}`ep-Bull2014` | **BEB(HF) within $1\text{–}3\%$** (`28.49`, `31.87` $\text{\AA}^2$); dipole $1.16\text{–}1.50\times$ above BEB(HF) |
| CR-UV generation ({cite:t}`ep-Heays2017`) | $0.36$ photons per total ionisation ($15\%$ Ly$\alpha$); {cite:t}`ep-Draine2003` dust | **Reproduced:** $0.3627$ ($13.5\%$ Ly$\alpha$); $\sigma_{\rm abs}$ agrees to $10^{-4}$; $\Phi_{\rm CRUV} = 3893\,\mathrm{cm^{-2}\,s^{-1}}$ ($\times 1.75$ primary scale) |
| Hot-gas cluster lifetimes ({cite:t}`ep-Micelotta2010b` Table 3) | $\mathrm{C_{216}H_{36}}$ in M82 ($162\,\mathrm{yr}$), M17 ($8.2\,\mathrm{yr}$), N132D ($0.3\,\mathrm{yr}$), Orion ($1.3\times 10^7\,\mathrm{yr}$) | **Within $0.73\text{–}1.46\times$** ($184\,\mathrm{yr}$, $7.5\,\mathrm{yr}$, $0.22\,\mathrm{yr}$, $1.9\times 10^7\,\mathrm{yr}$) |
| Hot-gas rate curves vs. {cite:t}`ep-Micelotta2010b` | $n_e = n(\mathrm{H^+}) = 1\,\mathrm{cm^{-3}}$, $T_{\rm gas} = 3\times 10^4\text{–}10^8\,\mathrm{K}$ | **Physically explained divergence:** $632\times$ at $3\times 10^4\,\mathrm{K}$ ($\mathrm{C_3}$ sublimation on $\mathrm{C_{54}}$), $0.0008\text{–}0.12\times$ on $\mathrm{C_{96}/C_{216}}$ below $10^6\,\mathrm{K}$ ($\Delta N_{\rm C} = 0$ folding), up to $18.5\times$ ($\mathrm{C_{54}}$) and $76.9\times$ ($\mathrm{C_{96}}$) at $3.2\times 10^7\,\mathrm{K}$ ($Z_{\rm top}$ explosions) |
::::

Remaining open items—including dipole vs. BEB ionisation measurements above $N_{\rm C} = 24$, close-collision hole energy partitioning, charge-beyond routing on large PAHs, secondary gas electron transport, CRISpy CR-UV unification, hot-gas collision yields, and $\mathrm{C_2H_2^+}$ vs. high-$E^*$ passage destruction—are collected in {doc}`open-questions`.

## References

```{bibliography}
:filter: docname in docnames
:style: plain
:keyprefix: ep-
:labelprefix: ep-
```
