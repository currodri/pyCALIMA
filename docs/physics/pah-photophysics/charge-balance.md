(pah-photophysics-charge-balance)=
# Charge balance with the gas

Electron capture and attachment, collisions with gas-phase ions (charge transfer, mutual neutralisation, associative detachment), the steady-state charge distribution—including why dianions ($Z = -2$) remain excluded below $N_{\rm C} \sim 200\text{–}400$—quantitative comparisons against published PAH charge models and Draine & Li diffuse-ISM ionised fractions, and the energy exchanged with the gas.

## What sets a PAH's charge

Each PAH molecule occupies a Markov chain of integer charge states $Z \in \{Z_{\min}, \dots, Z_{\max}\}$. Photoionisation and anion photodetachment ({doc}`photoionisation`), associative detachment on anions, charge transfer from cations onto neutrals, and mutual neutralisation move $Z$ upward, whereas electron capture and (in extreme fields) proton emission from hot cations ({doc}`destruction`) move $Z$ downward. Because single-photon photoionisation scales linearly with the Habing far-ultraviolet (FUV) scaling factor $G_0$ ({eq}`eq-abs-g0` in {doc}`absorption`) while electron capture scales with the electron density $n_e$ and roughly as $T^{-1/2}$, the steady-state charge balance is organised primarily by the charging parameter

$$
\psi = \frac{G_0\sqrt{T}}{n_e} \qquad [\mathrm{K^{1/2}\,cm^{3}}],
$$ (eq-cb-psi)

where $T$ is the gas kinetic temperature ($\mathrm{K}$) and $n_e$ is the free-electron number density ($\mathrm{cm^{-3}}$). Large $\psi$ (intense UV radiation and scarce electrons) drives PAHs to positive charges, whereas small $\psi$ (dense, shielded gas) favours neutrals or anions. The local gas state—$G_0$, spectral shape, $T$, $n_e$, neutral atomic hydrogen number density $n({\rm H})$ (passed as `Environment.n_h`), and gas-phase cation densities $n({\rm X^+})$—is supplied as input via `Environment`; CALIMA computes the resulting PAH charge state and gas coupling rates (`chemistry.py`, `attachment.py`, `population.py`), leaving gas-phase ionisation networks to the host solver.

## Electron capture: the collision rate

Every electron-capture, electron-attachment, and mutual-neutralisation rate in CALIMA is anchored to one classical collisional capture coefficient. For a PAH of charge $Z$ with $N_{\rm C}$ carbon atoms capturing an electron ($q_{\rm proj} = -1$) at gas temperature $T$, `chemistry.electron_capture` evaluates

$$
\alpha_e(Z) = \gamma_{\rm disc}\,s\,\pi a_{\rm disc}^2\,\langle v_e\rangle\,\tilde J(\tau,\nu) \qquad [\mathrm{cm^3\,s^{-1}}],
$$ (eq-cb-capture)

where $\gamma_{\rm disc} = 0.82$ is the uniform disc factor, $s \in [0, 1]$ is the dimensionless sticking probability ($s = 1$ in the classical limit of {cite:t}`cb-BakesTielens1994`), $\langle v_e\rangle = \sqrt{8 k_{\rm B} T / (\pi m_e)}$ is the mean Maxwellian electron speed ($\mathrm{cm\,s^{-1}}$; $k_{\rm B}$ Boltzmann's constant, $m_e$ the electron mass), and

$$
a_{\rm disc} = 0.9\times 10^{-8}\sqrt{N_{\rm C}}\ \mathrm{cm} = 0.9\sqrt{N_{\rm C}}\ \text{Å}
$$ (eq-cb-adisc)

is the effective planar disc radius from {cite:t}`cb-Wolfire2008` (Appendix A: $a_{\rm disc} = (N_{\rm C}/1.222)^{1/2}\,\text{Å}$) and {cite:t}`cb-Andrews2016` (Appendix A.1). The dimensionless thermal-to-Coulomb ratio and charge ratio entering {cite:t}`cb-DraineSutin1987`'s (hereafter DS87) image-charge focusing factor $\tilde J(\tau,\nu)$ are $\tau = a_{\rm disc} k_{\rm B} T / (q_{\rm proj}^2 e_{\rm q}^2)$ and $\nu = Z / q_{\rm proj}$ (with elementary charge $e_{\rm q}$ in statcoulombs and $q_{\rm proj} = -1$ for an electron).

:::{admonition} Extra: Draine & Sutin (1987) image-charge focusing and kinetic-energy moment
:class: calima-extra

A conducting target of radius $a_{\rm disc}$ induces an image-dipole attraction $V_{\rm img}(r) \propto -q_{\rm proj}^2 e_{\rm q}^2 a_{\rm disc}^3 / [2r^2(r^2 - a_{\rm disc}^2)]$ in addition to the monopole Coulomb term $Z q_{\rm proj} e_{\rm q}^2 / r$ ({cite:t}`cb-DraineSutin1987`, Eqs. 3.1–3.10; implemented in `J_function_DS87` and `DS87_lambda_scalar`). Integrating the capture cross section over a thermal Maxwellian yields the dimensionless rate enhancement $\tilde J(\tau,\nu)$ and the kinetic-energy moment $\tilde\Lambda(\tau,\nu)$:

$$
\tilde J(\tau,\nu) =
\begin{cases}
1 + \sqrt{\dfrac{\pi}{2\tau}}, & \nu = 0, \\[6pt]
\left(1 - \dfrac{\nu}{\tau}\right)\!\left(1 + \sqrt{\dfrac{2}{\tau - 2\nu}}\right), & \nu < 0, \\[6pt]
\left[1 + (4\tau + 3\nu)^{-1/2}\right]^2 \exp(-\theta_\nu/\tau), & \nu > 0,
\end{cases}
\qquad
\theta_\nu = \frac{\nu}{1 + \nu^{-1/2}},
$$ (eq-cb-jds87)

with the matching thermal kinetic-energy flux moment

$$
\tilde\Lambda(\tau,\nu) =
\begin{cases}
2 + \dfrac{3}{2}\sqrt{\dfrac{\pi}{2\tau}}, & \nu = 0, \\[6pt]
\left(2 - \dfrac{\nu}{\tau}\right)\!\left(1 + \dfrac{1}{\sqrt{\tau - \nu}}\right), & \nu < 0, \\[6pt]
\left(2 + \dfrac{\nu}{\tau}\right)\!\left[1 + \left(\dfrac{3}{2\tau} + 3\nu\right)^{-1/2}\right] \exp(-\theta_\nu/\tau), & \nu > 0.
\end{cases}
$$ (eq-cb-lambdads87)

Every captured electron removes a mean kinetic energy $\langle E_k\rangle = k_{\rm B} T\,\tilde\Lambda(\tau,\nu)/\tilde J(\tau,\nu)$ from the gas (`population.capture_energy`). At $T = 100\,\mathrm{K}$, $\langle E_k\rangle \approx 1.0\,k_{\rm B}T = 0.0086\,\mathrm{eV}$ for a cation ($\nu = -1$) and $\approx 1.5\,k_{\rm B}T = 0.013\,\mathrm{eV}$ for a neutral ($\nu = 0$).
:::

With {eq}`eq-cb-capture` and $s = 1$, the classical cation capture coefficient ($\nu = -1$) at $100\,\mathrm{K}$ is $2.4\times 10^{-5}$, $3.5\times 10^{-5}$, and $4.7\times 10^{-5}\,\mathrm{cm^3\,s^{-1}}$ for $\mathrm{C_{24}H_{12}^+}$, $\mathrm{C_{54}H_{18}^+}$, and $\mathrm{C_{96}H_{24}^+}$.

:::{admonition} CALIMA modelling choice: Uniform $\gamma_{\rm disc} = 0.82$ capture convention
:class: calima-choice

{cite:t}`cb-Verstraete1990` (Appendix A, Eqs. A.11–A.12) showed that an infinitesimally thin conducting disc of radius $a_{\rm disc}$ oriented isotropically captures $1/r$-attracted electrons with angle-averaged efficiency $\tfrac{1}{2} + \tfrac{1}{\pi} \approx 0.82$ when Coulomb focusing dominates ($e_{\rm q}^2/[a_{\rm disc} k_{\rm B} T] \gg 1$), whereas in the geometric high-temperature or neutral limit ($V(r) \to 0$) the random-projection area average approaches $0.5$. {cite:t}`cb-BakesTielens1994` used a spherical radius $a_{\rm BT} = (2 N_{\rm C})^{1/3}\,\text{Å}$ and explicitly omitted the disc correction. Following {cite:t}`cb-Andrews2016`, CALIMA retains $\gamma_{\rm disc} = 0.82$ on **every** charge state (including $Z = 0$) as a single reference convention against which every empirical cation sticking $s$, neutral attachment fraction $f_{\rm att}$, and mutual-neutralisation efficiency $\varepsilon_{\rm MN}$ is defined. Using $0.5$ on $Z = 0$ would simply rescale the calibrated anchor values of $f_{\rm att}$ by $0.82/0.5 = 1.64$ while leaving the physical neutral attachment rate $\alpha_{\rm att}$ unchanged; only the classical ceiling $\gamma_{\rm disc}^{-1}$ (`CAPTURE_MAX = 1/0.82`) reflects this convention.
:::

## Recombination with cations

An electron captured onto a PAH cation ($Z \ge +1$) does not always remain bound: small cations can autodetach before vibrational redistribution or infrared emission stabilises the product. CALIMA parameterises the cation sticking efficiency (`chemistry.lab_sticking`, default `Params.capture_model = "lab_cold"`) as a two-parameter Weibull curve in carbon number:

$$
s(N_{\rm C}) = 1 - \exp\!\left[-\left(\frac{N_{\rm C}}{N_s}\right)^{b}\right], \qquad N_s = 23.5,\quad b = 2.73,
$$ (eq-cb-cation-s)

yielding $s = 0.30, 0.65, 0.86, 0.99$ at $N_{\rm C} = 16, 24, 30, 40$, and $s \approx 1$ above $N_{\rm C} = 50$.

{numref}`tbl-cb-cation-lab` compiles all $N_{\rm C} \ge 10$ laboratory electron–cation recombination measurements in `pah_electron_recombination.csv` at $300\,\mathrm{K}$. The default parameters $(N_s, b)$ are fitted by weighted nonlinear least squares in $\log_{10} s$ (weighted by quoted measurement uncertainty) strictly to the four photo-ion points measured via the Flowing Afterglow with PhotoIons (FlAPI) technique ({cite:t}`cb-Novotny2005`, {cite:t}`cb-Biennier2006`). Benzene ($\mathrm{C_6H_6^+}$, {cite:t}`cb-Abouelaziz1993`) is excluded because its small-ring recombination is purely dissociative rather than radiative/nondissociative.

:::{table} Laboratory PAH cation electron-recombination coefficients at $300\,\mathrm{K}$, sticking $s$ in CALIMA's {eq}`eq-cb-capture` convention, and ion production method. Only the four FlAPI photo-ion measurements enter the default `"lab_cold"` fit ({eq}`eq-cb-cation-s`).
:name: tbl-cb-cation-lab

| Molecule | $N_{\rm C}$ | $k_{\rm rec}(300\,\mathrm{K})$ ($10^{-6}\,\mathrm{cm^3\,s^{-1}}$) | Sticking $s$ | Cation production | Reference |
|---|---:|---:|---:|---|---|
| Azulene ($\mathrm{C_{10}H_8^+}$) | 10 | 1.1 | 0.13 | Photoionisation (FlAPI, fitted) | {cite:t}`cb-Biennier2006` |
| Acenaphthene ($\mathrm{C_{12}H_{10}^+}$) | 12 | 0.5 | 0.05 | Photoionisation (FlAPI, fitted) | {cite:t}`cb-Biennier2006` |
| Anthracene ($\mathrm{C_{14}H_{10}^+}$) | 14 | 2.4 | 0.23 | Photoionisation (FlAPI, fitted) | {cite:t}`cb-Novotny2005` |
| Pyrene ($\mathrm{C_{16}H_{10}^+}$) | 16 | 4.1 | 0.37 | Photoionisation (FlAPI, fitted) | {cite:t}`cb-Novotny2005` |
| Naphthalene ($\mathrm{C_{10}H_8^+}$) | 10 | 0.3 | 0.03 | Charge transfer (FALP-MS, unfitted) | {cite:t}`cb-Abouelaziz1993` |
| Naphthalene ($\mathrm{C_{10}H_8^+}$) | 10 | 0.9 | 0.10 | Charge transfer (VENDAMS, unfitted) | {cite:t}`cb-Wiens2015` |
| Phenanthrene ($\mathrm{C_{14}H_{10}^+}$) | 14 | 1.7 | 0.16 | Charge transfer (FALP-MS, unfitted) | {cite:t}`cb-Hassouna2003`, {cite:t}`cb-Biennier2006` |
| Fluoranthene ($\mathrm{C_{16}H_{10}^+}$) | 16 | 2.5 | 0.22 | Charge transfer, mixed ions (unfitted) | {cite:t}`cb-RebrionRowe2003` |

:::

:::{figure} ../../_static/pah_photophysics/04-charge-balance/cation_sticking.png
:name: fig-cb-cation-sticking
:width: 72%
:alt: Cation sticking against the number of carbon atoms: measured points, the default fit, two comparison curves, and the modelled C60 cation.

Cation electron sticking $s$ at $300\,\mathrm{K}$ relative to classical capture ({eq}`eq-cb-capture` with $s = 1$). Filled circles show the four fitted FlAPI photo-ion measurements; open circles and squares show unfitted charge-transfer ion runs (FALP-MS, VENDAMS); the shaded region marks the extrapolation beyond pyrene ($N_{\rm C} > 16$). Also shown are the all-PAH fit (`"lab_pahs"`), {cite:t}`cb-WeingartnerDraine2001`'s (hereafter WD01a) graphite sphere (`"wd01"`), and {cite:t}`cb-Gatchell2024`'s Landau–Zener model for $\mathrm{C_{60}^+}$.
:::

:::{admonition} CALIMA modelling choice: Photo-ion-only fit (`"lab_cold"`) and multiply charged cations
:class: calima-choice

FlAPI photo-ions are generated $0.11\text{–}0.5\,\mathrm{eV}$ above threshold, keeping them close to the cold ground-state population expected in interstellar gas, whereas FALP-MS and VENDAMS produce cations via exothermic charge transfer from $\mathrm{Ar^+}$ or $\mathrm{Xe^+}$ ($4\text{–}8\,\mathrm{eV}$ excess energy; {cite:t}`cb-Wiens2015`). {cite:t}`cb-Biennier2006` showed directly that charge-transfer acenaphthene$^+$ recombines $3\times$ faster than photo-ionised acenaphthene$^+$, alongside an independent factor-3 spread between the two charge-transfer naphthalene measurements ({numref}`tbl-cb-cation-lab`). CALIMA therefore excludes charge-transfer points from the default fit (`"lab_cold"`). Including all eight PAH points (`Params.capture_model = "lab_pahs"`) changes $s$ by at most $0.04$, while WD01a's graphite-sphere sticking ($s_{\rm WD} = 0.5[1 - \exp(-a_{\rm sph}/10\,\text{Å})] = 0.16\text{–}0.23$ for $N_{\rm C} = 24\text{–}100$, already including the $0.5$ reflection factor) falls well below CALIMA's saturation above $N_{\rm C} \approx 25$; after the sphere-to-disc area conversion built into `population.wd01_capture_ratio` (`"wd01"`), the effective sticking against {eq}`eq-cb-capture` is lower still ($0.14\text{–}0.19$). No recombination rates have been measured for dications ($Z \ge +2$) or at gas temperatures away from $300\,\mathrm{K}$ for PAHs; CALIMA applies the same $s(N_{\rm C})$ to every $Z \ge +1$ (scaling only through $\tilde J$ in {eq}`eq-cb-capture`, which makes $\alpha_e(+2) = 1.71\,\alpha_e(+1)$ for $\mathrm{C_{24}H_{12}}$ at $100\,\mathrm{K}$). The optional `Params.capture_t_power` ($\gamma_T$) multiplies cation capture by $(T/300\,\mathrm{K})^{-\gamma_T}$ (with $\gamma_T = 0.25$ steepening {eq}`eq-cb-capture` from $T^{-1/2}$ to $T^{-0.75}$, the mean of two benzene-type ions in {cite:t}`cb-Hamberg2011`), clipped at $\eta_{\rm max} = 1/\gamma_{\rm disc}$ (`CAPTURE_MAX`) with a one-time warning when the classical limit binds.
:::

:::{admonition} Open question: Cation recombination above $N_{\rm C} = 16$ and temperature dependence
:class: calima-open

Measured PAH recombination stops at pyrene ($N_{\rm C} = 16$, $s = 0.37$; {numref}`fig-cb-cation-sticking`). The saturation to $s = 1$ by $N_{\rm C} \approx 40$ is imposed by the Weibull functional form ({eq}`eq-cb-cation-s`), not measured; counting the $0.3\times 10^{-6}\,\mathrm{cm^3\,s^{-1}}$ naphthalene point as cold shifts $s(24)$ from $0.65$ to $0.82$. For $\mathrm{C_{60}^+}$, {cite:t}`cb-Gatchell2024`'s Landau–Zener model gives $9.6\times 10^{-6}\,\mathrm{cm^3\,s^{-1}}$ at $300\,\mathrm{K}$, which is $0.44$ of CALIMA's classical capture in {eq}`eq-cb-capture` (or $0.71$ of a sphere with $\mathrm{C_{60}}$'s physical cage radius $3.54\,\text{Å}$)—supporting $s \sim 0.5\text{–}1$ at large sizes without fixing its exact onset. Recombination measurements on isolated photo-ions of $N_{\rm C} \ge 24$ (coronene$^+$ or larger) and storage-ring measurements of its $T$-dependence would settle the extrapolation ({doc}`open-questions`).
:::

## Electron attachment to neutrals

Neutral PAHs form stable anions only when an incoming electron excites a temporary negative ion (TNI) that cools below the electron affinity $\mathrm{EA}_1$ by infrared emission before re-ejecting the electron. CALIMA factorises `population.attachment_sticking` into an empirical temporary-anion capture share $f_{\rm att}$ and an exact statistical vibrational survival probability $s_e$ (`attachment.Attachment`):

$$
\alpha_{\rm att} = f_{\rm att}(N_{\rm C})\,s_e\,\gamma_{\rm disc}\,\pi a_{\rm disc}^2\,\langle v_e\rangle\,\tilde J(\tau, 0),
\qquad
f_{\rm att}(N_{\rm C}) = f_{\rm low} + \frac{1 - f_{\rm low}}{1 + (N_{1/2}/N_{\rm C})^{p_{\rm att}}},
$$ (eq-cb-attach)

with default size-logistic parameters (`Params.attachment_model = "size"`) $f_{\rm low} = 0.003$, $N_{1/2} = 50$, and $p_{\rm att} = 10$.

:::{admonition} Extra: Detailed-balance autodetachment and IR stabilisation (`attachment.Attachment`)
:class: calima-extra

An electron of kinetic energy $E_e$ captured by a neutral with vibrational energy $E_{\rm vib,0}$ forms a hot anion at internal energy $E_{\rm a} = \mathrm{EA}_1 + E_{\rm vib,0} + E_e$ above its ground state. By microreversibility with the neutral's electron-capture cross section $f_{\rm att}\sigma_c(E_e)$ (where $\sigma_c(E_e) = \gamma_{\rm disc}\pi a_{\rm disc}^2 [1 + \sqrt{2 e_{\rm q}^2/(a_{\rm disc} E_e)}]$, whose Maxwellian flux average gives $\tilde J(\tau, 0)$ in {eq}`eq-cb-jds87`), the statistical microcanonical autodetachment rate (`Attachment.k_detach`) is

$$
k_d(E_{\rm a}) = \frac{2\,m_e\,g_{\rm n}}{g_{\rm a}\,\pi^2\,\hbar^3\,\rho_{\rm a}(E_{\rm a})}
\int_0^{E_{\rm a} - \mathrm{EA}_1} f_{\rm att}\,\sigma_c(E_e)\,E_e\,\rho_{\rm n}(E_{\rm a} - \mathrm{EA}_1 - E_e)\,\mathrm{d}E_e
\qquad [\mathrm{s^{-1}}],
$$ (eq-cb-autodetach)

where $g_{\rm n} = 1$ and $g_{\rm a} = 2$ are the neutral (closed-shell) and anion (doublet) electronic degeneracies, and $\rho_{\rm n}, \rho_{\rm a}$ are {cite:t}`cb-BeyerSwinehart1973` harmonic vibrational densities of states ({doc}`molecules-cascade`). Competing against $k_d(E_{\rm a})$ are single-photon infrared emission steps $k_{\rm IR,m}(E_{\rm a})$ of mode quantum $E_m$ across the anion's harmonic modes ($m$), yielding a downward-cascade survival recursion ($P_{\rm stab}(E_{\rm a}) = 1$ for $E_{\rm a} \le \mathrm{EA}_1$):

$$
P_{\rm stab}(E_{\rm a}) = \frac{\sum_m k_{\rm IR,m}(E_{\rm a})\,P_{\rm stab}(E_{\rm a} - E_m)}{\sum_m k_{\rm IR,m}(E_{\rm a}) + k_d(E_{\rm a})}.
$$ (eq-cb-pstab)

The survival factor $s_e$ entering {eq}`eq-cb-attach` is the average of $P_{\rm stab}(\mathrm{EA}_1 + E_{\rm vib,0} + E_e)$ over the capture flux $\sigma_c(E_e)\,E_e\,\exp(-E_e/k_{\rm B}T)\,\mathrm{d}E_e$ (assuming $E_{\rm vib,0} = 0$ in `Population`, whereas `BaselineModel` averages over the radiative steady-state distribution $P_{\rm rad}(E)$ at $G_0 = 1$; for $\mathrm{C_{24}H_{12}}$ at $10\text{–}1000\,\mathrm{K}$, $P_{\rm rad}(E)$ lowers $s_e$ by $20\text{–}23\%$, and for larger PAHs with $\mathrm{EA}_1 \gtrsim 1.4\,\mathrm{eV}$ the difference vanishes). Scaling $\sigma_c \to f_{\rm att}\sigma_c$ rescales $k_d \propto f_{\rm att}$, so larger $f_{\rm att}$ lowers $P_{\rm stab}$ while increasing $\alpha_{\rm att}$ overall ({eq}`eq-cb-attach`). At $300\,\mathrm{K}$, $s_e = 0.33$ for coronene ($\mathrm{EA}_1 = 0.484\,\mathrm{eV}$, $f_{\rm att} = 0.00365$, giving $f_{\rm att} s_e = 1.2\times 10^{-3}$) and $s_e \to 1$ for $\mathrm{EA}_1 \ge 1.5\,\mathrm{eV}$ ($N_{\rm C} \ge 54$). The same $f_{\rm att}$ and $1 - P_{\rm stab}(E_{\rm a})$ govern the delayed thermionic branch of anion photodetachment ({eq}`eq-pi-anion-yield` in {doc}`photoionisation`; thermionic mechanism demonstrated on deprotonated tetracene anions by {cite:t}`cb-Bull2015`). No electronic recurrent fluorescence is currently included in anion cooling.
:::

As noted by {cite:t}`cb-Tielens2021` (§8.7.2), no laboratory attachment cross sections or thermal rate coefficients exist anywhere between coronene ($N_{\rm C} = 24$) and $\mathrm{C_{60}}$ ($N_{\rm C} = 60$). The logistic {eq}`eq-cb-attach` therefore interpolates between the two measured ends listed in {numref}`tbl-cb-attach-anchors` and plotted in {numref}`fig-cb-attachment`.

:::{table} Laboratory and theoretical anchors constraining the attachment fraction $f_{\rm att}$ and stabilised factor $f_{\rm att} s_e$ in CALIMA's {eq}`eq-cb-capture` convention.
:name: tbl-cb-attach-anchors

| Molecule | $N_{\rm C}$ | Measurement / method | Implied anchor | Model ($f_{\rm att}$ / $f_{\rm att} s_e$) | Source |
|---|---:|---|---|---|---|
| Anthracene ($\mathrm{C_{14}H_{10}}$) | 14 | Flow tubes ($48\text{–}300\,\mathrm{K}$, saturated) | $f_{\rm att} \approx 0.002\text{–}0.005$ | $f_{\rm att} = 0.003$ | {cite:t}`cb-Canosa1994`, {cite:t}`cb-Moustefaoui1998` |
| Pentacene ($\mathrm{C_{22}H_{14}^-}$) | 22 | Storage-ring survival vs. $E_{\rm a}$ | $f_{\rm att} \approx 0.009\text{–}0.08$ (stand-in modes) | $f_{\rm att} = 0.0033$ | {cite:t}`cb-Iida2021` |
| Coronene ($\mathrm{C_{24}H_{12}}$) | 24 | Beam $\sigma(\approx 0\,\mathrm{eV}) \approx 3.8\times 10^{-16}\,\mathrm{cm^2}$ ($\times 10$) | $f_{\rm att} s_e \approx 0.005$ ($\times 10$) | $f_{\rm att} s_e = 1.2\times 10^{-3}$ | {cite:t}`cb-Denifl2005` |
| $\mathrm{C_{60}}$ | 60 | Flow tube ($400$ and $625\,\mathrm{K}$, scale $\times 3$) | $f_{\rm att} \approx 0.72, 0.47$ ($1.68, 1.10$ at cage radius $3.54\,\text{Å}$) | $f_{\rm att} = 0.86$ | {cite:t}`cb-Viggiano2010` |

:::

The scattering calculations of {cite:t}`cb-Carelli2013` yield TNI formation upper bounds corresponding to $f_{\rm att} \approx 0.003$ for anthracene, perylene, and coronene—within a factor $\sim 2$ of {cite:t}`cb-Denifl2005`—but {cite:t}`cb-Flower2026` argue those theoretical rates underestimate attachment by two to three orders of magnitude, so CALIMA anchors the low-mass end directly to the flow-tube and coronene-beam data. Notice also that {cite:t}`cb-Viggiano2010`'s $\mathrm{C_{60}}$ rates ($\approx 1.2\times 10^{-6}$ and $8\times 10^{-7}\,\mathrm{cm^3\,s^{-1}}$ at $400$ and $625\,\mathrm{K}$) give $f_{\rm att} = 0.72$ and $0.47$ against {eq}`eq-cb-capture` ($a_{\rm disc} = 0.9\sqrt{60}\,\text{Å}$), but $1.68$ and $1.10$ against a spherical capture rate at $\mathrm{C_{60}}$'s physical cage radius ($3.54\,\text{Å}$, $\gamma_{\rm disc} = 1$): the experiment therefore establishes $f_{\rm att} \sim 1$ at $N_{\rm C} = 60$ within its $\times 3$ absolute calibration uncertainty rather than pinning an exact sub-unity plateau.

:::{figure} ../../_static/pah_photophysics/04-charge-balance/attachment.png
:name: fig-cb-attachment
:width: 100%
:alt: Left, the attachment fraction against the number of carbon atoms with the anchors; right, the same multiplied by the survival of the anion.

(a) Temporary-anion attachment fraction $f_{\rm att}$ (vertical axis label $f$): default size logistic ({eq}`eq-cb-attach`), opt-in electron-affinity logistic (`attachment_model = "ea"`, one point per library anion from NASA Ames PAHdb v4.00; {cite:t}`cb-Bauschlicher2018`, {cite:t}`cb-Mattioda2020`), and laboratory anchors ({numref}`tbl-cb-attach-anchors`); filled and open $\mathrm{C_{60}}$ symbols compare {eq}`eq-cb-adisc` against the physical $3.54\,\text{Å}$ cage sphere. (b) Combined factor $f_{\rm att} s_e$ at $300\,\mathrm{K}$ across PAHdb v4.00 anions. Shaded region marks the unmeasured $N_{\rm C} = 24\text{–}60$ interval.
:::

As an independent check on {eq}`eq-cb-autodetach`–{eq}`eq-cb-pstab`, {numref}`fig-cb-pentacene` compares `Attachment.p_stab` against the electrostatic storage-ring survival curve of hot pentacene anions ($\mathrm{C_{22}H_{14}^-}$, $\mathrm{EA}_1 = 1.43\,\mathrm{eV}$; {cite:t}`cb-Iida2021`). Because PAHdb v4.00 lacks pentacene$^-$, neutral and cation modes bracket its unknown vibrational spectrum. The energy slope agrees closely: $k_d(3.5\,\mathrm{eV})/k_d(2.0\,\mathrm{eV})$ reaches $0.67\text{–}0.70$ of {cite:t}`cb-Iida2021`'s $8.4\times 10^4$, and {cite:t}`cb-Khatymov2017`'s $41\,\mu\mathrm{s}$ anthracene$^-$ autoneutralisation lifetime similarly bounds $f_{\rm att} \lesssim 0.4$. However, reproducing the observed $50\%$ survival midpoint near $E_{\rm a} \approx 2.52\,\mathrm{eV}$ requires $f_{\rm att} = 0.0088$ (neutral modes) to $0.081$ (cation modes)—$2.7\times\text{–}25\times$ above the default logistic ($f_{\rm att} = 0.0033$, whose midpoint shifts high to $2.66\text{–}3.01\,\mathrm{eV}$), while $f_{\rm att} = 1$ detaches too early ($2.04\text{–}2.24\,\mathrm{eV}$). For comparison only, `Params.attachment_model = "ea"` replaces {eq}`eq-cb-attach` with a logistic in $\mathrm{EA}_1$ (midpoint $2.0\,\mathrm{eV}$, width $0.2\,\mathrm{eV}$, giving $f_{\rm att} = 0.049$ for pentacene), `"constant"` fixes `Params.attachment_fraction`, and `Params.sticking_neutral` fixes $f_{\rm att} s_e$ in `BaselineModel` only (`Population` raises if `sticking_neutral != "statistical"`).

:::{figure} ../../_static/pah_photophysics/04-charge-balance/pentacene_survival.png
:name: fig-cb-pentacene
:width: 70%
:alt: Survival of hot pentacene anions against internal energy, the measurement and the model at three values of f with two sets of stand-in modes.

Survival probability $P_{\rm stab}(E_{\rm a})$ of hot pentacene$^-$ against autodetachment: {cite:t}`cb-Iida2021` (black solid, Monte Carlo curve) versus `Attachment` at $f_{\rm att} \in \{1, 0.049, 0.0033\}$ (labelled $f$) using neutral (solid) and cation (dashed) stand-in modes.
:::

:::{admonition} CALIMA modelling choice: Steep size logistic vs. WD01a and EA-based attachment
:class: calima-choice

WD01a (Eq. 28 of {cite:t}`cb-WeingartnerDraine2001`) matched the $N_{\rm C} \le 20$ laboratory data with $s_{\rm WD}(Z=0) = 0.5[1 - \exp(-a_{\rm sph}/10\,\text{Å})] / [1 + \exp(20 - N_{\rm C})]$, turning on by $N_{\rm C} \approx 20$. Because {cite:t}`cb-Denifl2005` show coronene ($N_{\rm C} = 24$) attaches at $f_{\rm att} s_e \sim 10^{-3}$ whereas WD01a Eq. 28 gives $\approx 0.15$ there, CALIMA places the transition at $N_{1/2} = 50$ ($p_{\rm att} = 10$). This keeps $N_{\rm C} \lesssim 35$ PAHs predominantly neutral in diffuse clouds, whereas {cite:t}`cb-Andrews2016` effectively adopt an EA-governed onset that produces anions already at $N_{\rm C} = 24\text{–}54$ ({numref}`fig-cb-models-psi`).
:::

:::{admonition} Open question: The unmeasured $N_{\rm C} = 24\text{–}60$ attachment gap and missing anion RF
:class: calima-open

Both $(N_{1/2}, p_{\rm att})$ in {eq}`eq-cb-attach` and whether attachment scales primarily with carbon count or electron affinity ($\mathrm{EA}_1$) remain unconstrained between $N_{\rm C} = 24$ and $\mathrm{C_{60}}$: the EA logistic gives $f_{\rm att} = 0.049$ for pentacene ($N_{\rm C} = 22$, $\mathrm{EA}_1 = 1.43\,\mathrm{eV}$), squarely inside {cite:t}`cb-Iida2021`'s bracket, while `size` gives $0.0033$. In addition, {cite:t}`cb-Iida2021` infer an effective IR rate enhancement $S_v = 1.7$ for pentacene$^-$, and `Attachment` currently omits recurrent fluorescence from excited electronic states of anions. Thermal attachment measurements on mass-selected PAHs spanning $N_{\rm C} = 24\text{–}60$ and PAHdb vibrational/electronic spectra for pentacene$^-$ and larger anions are needed to settle this regime ({doc}`open-questions`).
:::

## Dianions ($Z = -2$): stability, Coulomb barrier, and roadmap

CALIMA currently terminates every molecule's charge chain at the monoanion ($Z_{\min} = -1$) because (1) `uvlib.per_carbon` covers $Z = -1$ to $+2$ ($Z \ge +3$ takes the dication's spectrum, and no PAHdb v4.00 molecule includes $Z = -2$), and (2) adding a second electron to an already negatively charged PAH faces both an electronic stability threshold and a large electrostatic Coulomb repulsion barrier.

1. **Electronic stability ($\mathrm{EA}_2 > 0$ only for large PAHs).** Using the uncalibrated DFT step fit to dications (`LADDER_STEP_FIT` from {doc}`photoionisation`, extrapolated to the anion side), adding each successive electron reduces the binding energy by $\Delta_{\rm step}(N_{\rm C}) = 0.5785 + 16.0541/\sqrt{N_{\rm C}}\ \mathrm{eV}$, so the second electron affinity scales as $\mathrm{EA}_2 \equiv \mathrm{IP}_{-2} \approx \mathrm{EA}_1 - \Delta_{\rm step}(N_{\rm C})$. {numref}`tbl-cb-dianions` evaluates $\mathrm{EA}_2$ across $N_{\rm C} = 24\text{–}400$ using library-median $\mathrm{EA}_1$ values per $N_{\rm C}$ bin (or the conducting-disc asymptote $4.4 - 0.5\times 25.1/\sqrt{N_{\rm C}}\,\mathrm{eV}$, where work function $W = 4.4\,\mathrm{eV}$ and $25.1/\sqrt{N_{\rm C}}\,\mathrm{eV} = \pi e_{\rm q}^2/[2 a_{\rm disc}]$ is the conducting-disc charging energy; {cite:t}`cb-BakesTielens1994`, {cite:t}`cb-Wolfire2008`). For small and medium PAHs—including individual benchmarks coronene ($\mathrm{C_{24}H_{12}}$: $\mathrm{EA}_1 = 0.48\,\mathrm{eV} \Rightarrow \mathrm{EA}_2 \approx -3.37\,\mathrm{eV}$) and circumcoronene ($\mathrm{C_{54}H_{18}}$: $1.52\,\mathrm{eV} \Rightarrow -1.25\,\mathrm{eV}$)—adiabatic $\mathrm{EA}_2$ is strictly **negative**, meaning an isolated dianion cannot exist as a bound electronic ground state. Even for $\mathrm{C_{96}H_{24}}$ ($\mathrm{EA}_1 = 2.14\,\mathrm{eV}$), $\mathrm{EA}_2 \approx -0.08\,\mathrm{eV}$, while library medians only cross above zero around $N_{\rm C} \sim 96\text{–}150$ ($\mathrm{EA}_2 \approx +0.23$ to $+0.50\,\mathrm{eV}$). Once $\mathrm{EA}_2 > 0$, the ground state is electronically bound, but hot-dianion IR survival $s_e$ following capture remains low unless $\mathrm{EA}_2 \gtrsim 1\,\mathrm{eV}$ ($N_{\rm C} \gtrsim 200$). For comparison, WD01a's WKB autoionisation tunnelling limit ($U_{\rm ait}$, {cite:t}`cb-WeingartnerDraine2001` Eqs. 23–24, evaluated via `murga_charge.z_min_wd01`) gives $Z_{\min} = -2$ starting at $a_{\rm sph} = 5.83\,\text{Å}$ ($N_{\rm C} \approx 93$) under `rounding = "floor"` (corresponding to `int[x]` = greatest integer $< x$ as stated in WD01a text) versus $a_{\rm sph} = 8.40\,\text{Å}$ ($N_{\rm C} \approx 277$, first sampled at $8.7\,\text{Å}$ in the Figshare files of {cite:t}`cb-Murga2022`) under `rounding = "int"` (truncation toward zero), whereas {cite:t}`cb-Andrews2016` Table A.1 assign $Z = -2$ only to $\mathrm{C_{96}H_{24}}$ (though their Python reproduction transcribes Table A.1 onto $-1\dots Z_{\max}$).
2. **Kinetic Coulomb repulsion barrier ($\theta = e_{\rm q}^2 / 2a_{\rm disc}$).** Even when $\mathrm{EA}_2 > 0$, an electron ($q_{\rm proj} = -1$) approaching a monoanion ($Z = -1$, so $\nu = +1$) must climb the repulsive Coulomb barrier before image-dipole attraction takes over. From {eq}`eq-cb-jds87` with $\nu = +1$, $\theta_\nu = 1/(1 + 1) = 1/2$, giving the reduced barrier height and exponentially suppressed focusing factor

$$
\theta = \frac{e_{\rm q}^2}{2\,a_{\rm disc}} \approx \frac{7.20\,\mathrm{eV\,\text{Å}}}{0.9\sqrt{N_{\rm C}}} \approx \frac{8.00}{\sqrt{N_{\rm C}}}\,\mathrm{eV},
\qquad
\tilde J(\tau, +1) = \left[1 + (4\tau + 3)^{-1/2}\right]^2 \exp\!\left(-\frac{\theta}{k_{\rm B}T}\right).
$$ (eq-cb-dianion-barrier)

As {numref}`tbl-cb-dianions` shows, $\theta / k_{\rm B}$ exceeds $6{,}300\,\mathrm{K}$ up to $N_{\rm C} = 216$ ($\theta = 0.544\,\mathrm{eV}$), keeping $\tilde J(\tau, +1) \lesssim 10^{-27}$ at $T \le 100\,\mathrm{K}$ in cold neutral or molecular clouds and $\lesssim 4.3\times 10^{-3}$ at $T = 1000\,\mathrm{K}$. Consequently, dianions are energetically unbound for $N_{\rm C} \lesssim 80$ and kinetically suppressed ($\tilde J \lesssim 10^{-27}$ at $T \le 100\,\mathrm{K}$) throughout the current library ($N_{\rm C} \le 270$). Only for **giant PAHs ($N_{\rm C} \gtrsim 200\text{–}400$)** in **warm ($T \gtrsim 3000\text{–}6000\,\mathrm{K}$), UV-shielded gas** ($\psi \lesssim 10^3\,\mathrm{K^{1/2}\,cm^3}$) could dianion formation compete with photodetachment.

:::{table} Estimated second electron affinity $\mathrm{EA}_2 \approx \mathrm{EA}_1 - \Delta_{\rm step}$ using PAHdb v4.00 library-median $\mathrm{EA}_1$ (disc asymptote above library size), repulsive Coulomb barrier $\theta = e_{\rm q}^2/(2a_{\rm disc})$ ({eq}`eq-cb-dianion-barrier`), and DS87 focusing factor $\tilde J(\tau, +1)$ for $e^- + \mathrm{PAH^-}$.
:name: tbl-cb-dianions

| $N_{\rm C}$ (library median) | $a_{\rm disc}$ ($\text{Å}$) | Est. $\mathrm{EA}_1$ ($\mathrm{eV}$) | $\mathrm{EA}_2$ ($\mathrm{eV}$) | $\theta$ ($\mathrm{eV}$) / $\theta/k_{\rm B}$ ($\mathrm{K}$) | $\tilde J(100\,\mathrm{K})$ | $\tilde J(1000\,\mathrm{K})$ | $\tilde J(3000\,\mathrm{K})$ | $\tilde J(6000\,\mathrm{K})$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 24 | 4.41 | 1.13 | $-2.73$ | $1.633$ / $18{,}950$ | $1.3\times 10^{-82}$ | $1.5\times 10^{-8}$ | $4.3\times 10^{-3}$ | $9.9\times 10^{-2}$ |
| 54 | 6.61 | 1.98 | $-0.78$ | $1.089$ / $12{,}633$ | $3.4\times 10^{-55}$ | $8.0\times 10^{-6}$ | $3.5\times 10^{-2}$ | $2.8\times 10^{-1}$ |
| 96 | 8.82 | 2.45 | $+0.23$ | $0.816$ / $9{,}475$ | $1.8\times 10^{-41}$ | $1.9\times 10^{-4}$ | $9.9\times 10^{-2}$ | $4.5\times 10^{-1}$ |
| 150 | 11.02 | 2.39 | $+0.50$ | $0.653$ / $7{,}580$ | $3.0\times 10^{-33}$ | $1.2\times 10^{-3}$ | $1.8\times 10^{-1}$ | $6.1\times 10^{-1}$ |
| 216 | 13.23 | 3.11 | $+1.44$ | $0.544$ / $6{,}317$ | $9.2\times 10^{-28}$ | $4.3\times 10^{-3}$ | $2.8\times 10^{-1}$ | $7.4\times 10^{-1}$ |
| 300 | 15.59 | 3.68 | $+2.17$ | $0.462$ / $5{,}360$ | $1.3\times 10^{-23}$ | $1.1\times 10^{-2}$ | $3.7\times 10^{-1}$ | $8.5\times 10^{-1}$ |
| 400 | 18.00 | 3.77 | $+2.39$ | $0.400$ / $4{,}642$ | $1.7\times 10^{-20}$ | $2.3\times 10^{-2}$ | $4.7\times 10^{-1}$ | $9.3\times 10^{-1}$ |

:::

:::{admonition} Open question: When and how to extend CALIMA to dianions ($Z = -2$)
:class: calima-open

To model giant PAHs ($N_{\rm C} \gtrsim 200\text{–}400$) in warm shielded environments where $\mathrm{EA}_2 > 0$ and $T \gtrsim 3000\,\mathrm{K}$, extending CALIMA requires: (1) adding $Z = -2$ thresholds $\mathrm{EA}_2 = \mathrm{EA}_1 - \Delta_{\rm step}(N_{\rm C})$ (or hybrid-DFT calculations where $\mathrm{EA}_2 > 0$) and defining $Z_{\min} = -2$ above the $\mathrm{EA}_2 > 0$ onset; (2) adding $Z = -2$ UV cross-section anchors in `uvlib` ({doc}`absorption`); (3) pairing `chemistry.electron_capture(nc, -1, T)` (which already handles $\nu = +1$ via {eq}`eq-cb-jds87`) with an `Attachment`-like statistical survival probability over $\sigma_c(E_e) \propto \tilde J$ above the barrier $\theta$, including WKB electron tunnelling through the Coulomb barrier (metastable and tunnelling-limited when $-\theta < \mathrm{EA}_2 < 0$; {cite:t}`cb-WeingartnerDraine2001`); and (4) extending photodetachment ({eq}`eq-pi-pdt` with $|Z|=2$) and mutual neutralisation (`mutual_neutralisation` with $\nu = -2$ on $Z = -2$ plus a $\Delta Z = +1$ ionisation step to $Z = -1$).
:::

## Collisions with ions and dense-gas associative detachment

Gas-phase cations (`Environment.ions`, supporting $\mathrm{H^+}$, $\mathrm{He^+}$, $\mathrm{C^+}$, $\mathrm{N^+}$, $\mathrm{O^+}$, $\mathrm{Si^+}$, $\mathrm{S^+}$, $\mathrm{Mg^+}$, $\mathrm{Fe^+}$, $\mathrm{Na^+}$, $\mathrm{Ne^+}$) alter PAH charge and exchange internal and atomic excitation energy below $10^4\,\mathrm{K}$ through three channels ({numref}`tbl-cb-ions`).

**Charge transfer onto a neutral ($\mathrm{X^+ + PAH^0 \to X + PAH^+}$).** Active whenever the neutral atom's ionisation potential exceeds the PAH's first threshold, $\mathrm{IP}({\rm X}) > \mathrm{IP}_0$, `chemistry.ion_neutral_rate` adopts the temperature-independent Langevin capture rate of a polarisable molecule:

$$
k_{\rm CT} = \varepsilon_{\rm CT}\,2\pi e_{\rm q}\sqrt{\frac{\alpha_{\rm pol}}{\mu}},
\qquad
\alpha_{\rm pol} = 1.75\times 10^{-24}\,N_{\rm C}\ \mathrm{cm^3},\quad \varepsilon_{\rm CT} = 0.9,
$$ (eq-cb-ct)

where $\mu$ is the reduced mass ($\mathrm{g}$) of the atom–PAH pair. The constant $1.75\,\text{Å}^3/\mathrm{C}$ matches pyrene ($1.76$) and coronene ($1.77$; {cite:t}`cb-Tielens2021`, Table 6.5) and underestimates circumcoronene ($2.31\,\text{Å}^3/\mathrm{C}$) by $\sim 25\%$ (lowering $\sqrt{\alpha_{\rm pol}}$ by $13\%$). The efficiency $\varepsilon_{\rm CT} = 0.9$ comes from $\mathrm{He^+}$ and $\mathrm{C^+}$ collisions with anthracene at $293\,\mathrm{K}$ ({cite:t}`cb-Canosa1995`, where $\mathrm{Ar^+}$ gives $0.4\text{–}0.6$); for $\mathrm{C^+}$, $60\%$ of collisions transfer charge and $40\%$ bind carbon (`carbon_accretion` in `gas_rates`).

**Mutual neutralisation ($\mathrm{X^+ + PAH^- \to X + PAH^0}$).** Below $10^4\,\mathrm{K}$, singly charged ions ($\mathrm{X^+}$) neutralise anions via attractive Coulomb focusing (`chemistry.mutual_neutralisation`):

$$
k_{\rm MN} = \varepsilon_{\rm MN}\,\gamma_{\rm disc}\,\pi a_{\rm disc}^2\,\langle v_\mu\rangle\,\tilde J(\tau_{\rm ion}, -1),
\qquad \varepsilon_{\rm MN} = 0.58,
$$ (eq-cb-mn)

where $\langle v_\mu\rangle = \sqrt{8 k_{\rm B} T / (\pi \mu)}$ is the ion–PAH mean thermal speed and $\tau_{\rm ion} = a_{\rm disc} k_{\rm B} T / e_{\rm q}^2$ for $q_{\rm proj} = +1, Z = -1$ ($\nu = -1$). No laboratory $\mathrm{PAH^- + X^+}$ mutual-neutralisation rate exists; $\varepsilon_{\rm MN} = 0.58$ anchors {eq}`eq-cb-mn` at $N_{\rm C} = 50$ ($7.9\times 10^{-8}\,\mathrm{cm^3\,s^{-1}}$ for $\mathrm{C^+}$ at $300\,\mathrm{K}$) to {cite:t}`cb-Shuman2014`'s measured $2.7\times 10^{-7}(\mu/\mathrm{amu})^{-1/2}\,\mathrm{cm^3\,s^{-1}}$ across halide anions with polyatomic cations ($0.77$ of {cite:t}`cb-Hickman1979`'s scaling-formula limit, using the model's $T^{-1/2}$ scaling because data exist only at $300\,\mathrm{K}$). For comparison, {cite:t}`cb-Gatchell2024` obtain $k_{\rm MN} = 2.52\times 10^{-8}\,\mathrm{cm^3\,s^{-1}}$ for $\mathrm{C_{60}^+ + C_{60}^-}$ ($0.62\times$ CALIMA's value with {eq}`eq-cb-mn`). Positive PAHs ($Z \ge +1$) do not react with gas ions below $\sim 10^4\,\mathrm{K}$ due to Coulomb repulsion (hot-gas ion–cation transfer is described in {doc}`energetic-particles`).

**Metal adducts (opt-in).** With `Params.metal_adducts = True`, $\mathrm{Na^+}$, $\mathrm{Mg^+}$, $\mathrm{Fe^+}$, and $\mathrm{Si^+}$ bind to neutrals below the charge-transfer threshold at the Langevin rate {eq}`eq-cb-ct` as a $+1$ step. It is off by default because {cite:t}`cb-Caraiman2003` measured only three-body ligation of preformed $\mathrm{Fe^+\text{-}coronene}$, leaving low-density radiative association unmeasured. For $\mathrm{C_{54}H_{18}}$ with $\mathrm{C^+}$, {eq}`eq-cb-ct` gives $k_{\rm CT} = 6.0\times 10^{-9}\,\mathrm{cm^3\,s^{-1}}$ (independent of $T$) and {eq}`eq-cb-mn` gives $k_{\rm MN} = 1.4\times 10^{-7}\,\mathrm{cm^3\,s^{-1}}$ at $100\,\mathrm{K}$.

:::{table} Gas-phase ion and atomic-hydrogen reactions with PAHs below $10^4\,\mathrm{K}$, their default CALIMA efficiencies, sources, and energy destinations.
:name: tbl-cb-ions

| Reaction | Rate law | Default efficiency | Empirical anchor | Energy deposited in PAH |
|---|---|---|---|---|
| $\mathrm{X^+ + PAH^0 \to X + PAH^+}$ ($\mathrm{IP}({\rm X}) > \mathrm{IP}_0$) | Langevin {eq}`eq-cb-ct` ($\alpha_{\rm pol} = 1.75\,N_{\rm C}\,\text{Å}^3$) | $\varepsilon_{\rm CT} = 0.9$ (`ion_neutral_efficiency`) | {cite:t}`cb-Canosa1995` | $\mathrm{IP}({\rm X}) - \mathrm{IP}_0$ (upper bound; $40\%$ C-accretion included) |
| $\mathrm{X^+ + PAH^- \to X + PAH^0}$ | DS87 capture {eq}`eq-cb-mn` | $\varepsilon_{\rm MN} = 0.58$ (`mn_efficiency`) | {cite:t}`cb-Shuman2014` | $0$ (assumed to excite the neutralised atom) |
| $\mathrm{PAH^- + H \to PAH\text{-}H + e^-}$ | $k_{\rm AD} = 7.8\times 10^{-10}\,\mathrm{cm^3\,s^{-1}}$ | `associative_detachment = "dehydrogenated"` | {cite:t}`cb-Demarais2012` | $0$ (excess carried by detached electron) |
| $[\mathrm{M\text{-}PAH}]^+$ metal adduct (opt-in) | Langevin {eq}`eq-cb-ct` | $\varepsilon_{\rm CT} = 0.9$ | Unmeasured ({cite:t}`cb-Caraiman2003`) | $0$ |

:::

:::{admonition} CALIMA modelling choice: Exothermic heat destination in ion reactions
:class: calima-choice

In charge transfer onto neutrals ($\mathrm{X^+ + PAH^0}$), `Population._ion_heat` deposits the **entire** reaction exothermicity $\mathrm{IP}({\rm X}) - \mathrm{IP}_0$ into the internal vibrational cascade of $\mathrm{PAH^+}$ (matching the hot-gas cation rule), and applies the same deposit to the $40\%$ of $\mathrm{C^+}$ collisions that accrete carbon. Because unmeasured kinetic-energy release and electronic/fine-structure excitation of the escaping neutral atom reduce the PAH's share, this is an explicit upper bound. Conversely, mutual neutralisation ($\mathrm{X^+ + PAH^-}$) deposits zero energy into $\mathrm{PAH^0}$, assuming $\mathrm{IP}({\rm X}) - \mathrm{EA}_1$ populates excited levels of the neutralised atom ({cite:t}`cb-Shuman2014`, {cite:t}`cb-Gatchell2024`).
:::

:::{admonition} Open question: Product-state energy branching in ion–PAH collisions
:class: calima-open

Mutual neutralisation releases $160\times$ more power than charge transfer in translucent cloud conditions ({numref}`tbl-cb-budget`), yet no product-resolved branching measurements exist for $\mathrm{PAH^- + X^+}$ or $\mathrm{PAH^0 + X^+}$ at thermal energies to verify what fraction of $\mathrm{IP}({\rm X}) - \mathrm{EA}_1$ or $\mathrm{IP}({\rm X}) - \mathrm{IP}_0$ stays in molecular vibrations versus atomic excitation and translational recoil ({doc}`open-questions`).
:::

### Associative detachment in dense, shielded gas

In dark and dense molecular clouds where FUV photodetachment vanishes, associative detachment ($\mathrm{PAH^- + H \to PAH\text{-}H + e^-}$) competes directly with mutual neutralisation and sets whether PAHs sequester nearly all free electrons or remain neutral/sparse anions. {cite:t}`cb-Demarais2012` measured $k_{\rm AD} = 7.8\times 10^{-10}\,\mathrm{cm^3\,s^{-1}}$ ($\pm 50\%$) at $300\,\mathrm{K}$ for the dehydrogenated anthracene/phenanthrene-size anion $\mathrm{C_{14}H_9^- + H}$, alongside $1.01\times 10^{-9}$ for phenide ($\mathrm{C_6H_5^-}$) and $8.6\times 10^{-10}\,\mathrm{cm^3\,s^{-1}}$ for naphthalenide ($\mathrm{C_{10}H_7^-}$) — reaction efficiencies of $0.42$, $0.34$, and $0.30$ for $\mathrm{C_6H_5^-}$, $\mathrm{C_{10}H_7^-}$, and $\mathrm{C_{14}H_9^-}$, declining monotonically with size. Crucially, **no measurement or quantum-chemical rate calculation exists for an intact, closed-shell-parent anion** ($\mathrm{PAH_{N_{H,0}}^- + H}$).

The thermochemistry separates the two regimes sharply:
- **Dehydrogenated anions ($N_{\rm H} < N_{\rm H,0}$):** The arriving hydrogen atom binds covalently at the deprotonated $\sigma$ site ($D \approx 4.7\,\mathrm{eV}$), giving reaction enthalpy $\Delta H = \mathrm{EA}_1(\mathrm{R}^\bullet) - D \approx -3$ to $-3.6\,\mathrm{eV}$ (strongly exothermic at every PAH size).
- **Intact parent anions ($N_{\rm H} \ge N_{\rm H,0}$):** Forming $\mathrm{PAH_{N_{H,0}+1} + e^-}$ forms a weaker out-of-plane $\pi$-radical $\mathrm{C\text{–}H}$ bond whose binding energy is taken as $D = 1.40\,\mathrm{eV}$ for the first extra H ({cite:t}`cb-Andrews2016` Table 2; radical-forming step). Comparing against CALIMA's calibrated $\mathrm{EA}_1$ values ({doc}`photoionisation`), $\Delta H \approx \mathrm{EA}_1 - D$ is **exothermic** for small PAHs ($\mathrm{C_{24}H_{12}^-}: \mathrm{EA}_1 = 0.48\,\mathrm{eV}, \Delta H \approx -0.92\,\mathrm{eV}$), but **endothermic** for large dense-cloud PAHs ($\mathrm{C_{54}H_{18}^-}: +0.12\,\mathrm{eV}$; $\mathrm{C_{96}H_{24}^-}: +0.74\,\mathrm{eV}$; $\mathrm{C_{150}H_{30}^-}: +1.17\,\mathrm{eV}$). At $T = 10\text{–}50\,\mathrm{K}$, endothermic associative detachment is Boltzmann-suppressed by $\exp(-\Delta H / k_{\rm B}T) \to 0$ (though note $D = 1.40\,\mathrm{eV}$ is a lower bound: shell-closing second-H additions bind by $2.1\text{–}3.25\,\mathrm{eV}$; {cite:t}`cb-RaulsHornekaer2008`, so holding one fixed $D$ over-suppresses even-step super-H anions), while the alternative outcome—radiative association forming super-hydrogenated $\mathrm{PAH\text{-}H^-}$ or releasing $\mathrm{H_2}$—remains unmeasured.

:::{figure} ../../_static/pah_photophysics/04-charge-balance/anion_vs_nH.png
:name: fig-cb-anion-nh
:width: 100%
:alt: Anion fraction of three PAHs against the hydrogen density, for the default associative detachment and for every anion, with and without old-star light.

Steady-state anion fraction $f(-1)$ for $\mathrm{C_{24}H_{12}}$, $\mathrm{C_{54}H_{18}}$, and $\mathrm{C_{96}H_{24}}$ in a dense, shielded cell ($G_0 = 10^{-3}$, $n_e = 10^{-3}\,\mathrm{cm^{-3}}$, $T = 10\,\mathrm{K}$) against atomic hydrogen density $n({\rm H})$. Solid lines: default (`associative_detachment = "dehydrogenated"`, intact distribution without $k_{\rm AD}$); dashed: `"all"` ($k_{\rm AD} = 7.8\times 10^{-10}\,\mathrm{cm^3\,s^{-1}}$ applied to every anion). Dotted vertical lines mark where $k_{\rm AD}\,n({\rm H})$ equals the photodetachment rate. Left: Draine field with unscaled old-star optical light; right: without old-star light.
:::

:::{admonition} CALIMA modelling choice: Default `"dehydrogenated"` associative detachment vs. `"all"`
:class: calima-choice

Because {cite:t}`cb-Demarais2012` tested dehydrogenated anions exclusively and associative detachment on intact $\mathrm{EA}_1 > 1.4\,\mathrm{eV}$ anions is endothermic, CALIMA defaults to `Params.associative_detachment = "dehydrogenated"`: in the charge-distribution solver, dehydrogenated molecules ($N_{\rm H} < N_{\rm H,0}$) carry $k_{\rm AD} = 7.8\times 10^{-10}\,\mathrm{cm^3\,s^{-1}}$ on $f_{\rm deh}(-1)$ while the intact parent distribution $f(-1)$ omits it. Setting `"all"` applies $7.8\times 10^{-10}\,\mathrm{cm^3\,s^{-1}}$ to intact anions as well (under `hydrogen_chain = "joint"`, `"all"` weights intact and super-H associative detachment by $\exp[-\max(\mathrm{EA}_1 - 1.40\,\mathrm{eV}, 0)/(k_{\rm B}T)]$, so cold endothermic PAHs stay protected while small exothermic $\mathrm{C_{24}H_{12}^-}$ detaches; {doc}`hydrogenation`).
:::

In shielded dense gas at fixed $n_e$ ({numref}`fig-cb-anion-nh`), $k_{\rm AD}\,n({\rm H})$ overtakes photodetachment at $n({\rm H}) = 9\text{–}84\,\mathrm{cm^{-3}}$ with unscaled old-star light (and $0.03\text{–}0.05\,\mathrm{cm^{-3}}$ without). At $n({\rm H}) = 10^4\,\mathrm{cm^{-3}}$ with old stars, $f(-1)$ spans $3.6\times 10^{-5}\text{–}0.24$ across $\mathrm{C_{24}H_{12}}\text{–}\mathrm{C_{96}H_{24}}$ under `"dehydrogenated"` versus $3.0\times 10^{-7}\text{–}2.8\times 10^{-4}$ under `"all"`; without old-star light, $f(-1)$ spans $0.099\text{–}0.99$ under `"dehydrogenated"` versus $3.1\times 10^{-7}\text{–}2.8\times 10^{-4}$ under `"all"`. When $n_e$ is instead solved self-consistently in a dark molecular cloud ($T = 10\,\mathrm{K}$, cosmic-ray ionisation rate $\zeta = 3\times 10^{-17}\,\mathrm{s^{-1}}$, grain $\mathrm{H_2}$-formation rate coefficient $R_{\rm gr} = 3\times 10^{-17}(T/100\,\mathrm{K})^{1/2}\,\mathrm{cm^3\,s^{-1}} = 9.5\times 10^{-18}\,\mathrm{cm^3\,s^{-1}}$ at $10\,\mathrm{K}$ giving $n({\rm H}) = \zeta/R_{\rm gr} \approx 3.2\,\mathrm{cm^{-3}}$, $N_{\rm C} = 50\text{–}100$, $x_{\rm PAH} = 10^{-7}$; {cite:t}`cb-Tielens2021` §10.5.3; {cite:t}`cb-Flower2026`), omitting intact $k_{\rm AD}$ lets $\mathrm{PAH^-}$ outnumber free electrons above $n({\rm H_2}) \approx 1.3\times 10^2\,\mathrm{cm^{-3}}$ (vs. $\sim 3\times 10^3\,\mathrm{cm^{-3}}$ in {cite:t}`cb-Tielens2021` Fig. 10.22 and $\approx 8.3\times 10^3\,\mathrm{cm^{-3}}$ when `"all"` is active), suppressing $x_e$ at $n({\rm H_2}) = 10^4\,\mathrm{cm^{-3}}$ by $63\times$ (vs. $14\text{–}19\times$ under `"all"`).

:::{admonition} Open question: Resolving intact $\mathrm{PAH^- + H}$ associative detachment and association
:class: calima-open

Whether intact $\mathrm{PAH^-}$ in dark clouds loses its electron upon H impact ($k_{\rm AD}$), radiatively associates into $\mathrm{PAH\text{-}H^-}$ ({cite:t}`cb-Demarais2012` saw no association product on small $N_{\rm C} \le 14$ radicals), or skips reaction at cold temperatures directly controls dark-cloud $n(\mathrm{PAH^-})/n_e$, ambipolar diffusion resistivities, and cation–anion mutual neutralisation rates ({cite:t}`cb-Flower2026`). Resolving this requires: (1) flow-tube or cryogenic ion-trap measurements of H + an intact, high-$\mathrm{EA}_1$ PAH anion (e.g., pentacene$^-$, ovalene$^-$, or $\mathrm{C_{54}H_{18}^-}$), and (2) quantum-chemical transition-state barriers and branching ratios between associative detachment and radiative stabilisation for intact $\mathrm{PAH^- + H}$ and $\mathrm{PAH\text{-}H^- + H}$ ({doc}`open-questions`).
:::

## The charge distribution

Combining every photo-rate, ion collision, electron capture, and (when active) hot-cation proton emission yields the steady-state birth–death balance across every cut between adjacent charge states $Z$ and $Z + 1$ (`Population._charge_solve`):

$$
f(Z+1)\,d(Z+1) = \sum_{j \ge 1}\ \sum_{m=0}^{j-1} f(Z-m)\,k_j(Z-m),
$$ (eq-cb-flux-cut)

where $f(Z)$ is the steady-state probability of charge $Z$, $d(Z)$ is the single-step down-rate from $Z$ (electron capture $n_e\,\alpha_e(Z)$ plus proton emission when `Params.fission = True`), and $k_j(Z)$ is the rate of all upward transitions taking $Z \to Z + j$ ($j = 1$ holds single photoionisation/photodetachment, associative detachment, mutual neutralisation, charge transfer, and metal adducts; $j \ge 2$ adds EUV double photoionisation, C $1s$ Auger cascades, and opt-in cosmic-ray or hot-gas passages from {doc}`photoionisation` and {doc}`energetic-particles`). The recursion solves {eq}`eq-cb-flux-cut` upward in log-probability space across every live state (requiring $n_e > 0$; `charge_matrix` raises if $n_e \le 0$): steps overshooting an emission-limited top state land on the top (shedding the excess charge as a proton or $\mathrm{C^+}$; {doc}`destruction`), while others exit the chain. Across all $\psi$ and both single-step and K-shell jump chains, {eq}`eq-cb-flux-cut` agrees with arbitrary-precision (`mpmath`, 40-digit) dense null-space solutions to $\le 3.7\times 10^{-10}$ (relative error for $f(Z) > 10^{-6}$, and $\le 1.6\times 10^{-11}$ above $10^{-10}$ in multi-jump tests) and closes every flux cut to $\le 5.2\times 10^{-13}$.

:::{figure} ../../_static/pah_photophysics/04-charge-balance/charge_distribution.png
:name: fig-cb-charge-dist
:width: 100%
:alt: Left, mean charge against psi for three sizes, and for one size at 20 and 1000 kelvin; right, the fractions of each charge of C54H18 against psi.

(a) Mean charge $\langle Z\rangle = \sum_Z Z\,f(Z)$ against $\psi$ in a Draine field with old-star light for $\mathrm{C_{24}H_{12}}$, $\mathrm{C_{54}H_{18}}$, and $\mathrm{C_{96}H_{24}}$ at $100\,\mathrm{K}$ (solid), plus $\mathrm{C_{54}H_{18}}$ at $20\,\mathrm{K}$ (dotted) and $1000\,\mathrm{K}$ (dashed). (b) Individual charge-state fractions $f(Z)$ of $\mathrm{C_{54}H_{18}}$ at $100\,\mathrm{K}$.
:::

Under the Draine field with unscaled old-star light at $100\,\mathrm{K}$ ({numref}`fig-cb-charge-dist`), $\langle Z\rangle = 0$ occurs at $\psi_0 = 120$, $2984$, and $4590\,\mathrm{K^{1/2}\,cm^3}$ for $\mathrm{C_{24}H_{12}}$, $\mathrm{C_{54}H_{18}}$, and $\mathrm{C_{96}H_{24}}$. Below $\psi_0$, large PAHs become overwhelmingly anionic ($f(-1) = 0.96$ for $\mathrm{C_{54}H_{18}}$ at $\psi = 10\,\mathrm{K^{1/2}\,cm^3}$), whereas $\mathrm{C_{24}H_{12}}$ remains nearly neutral ($\langle Z\rangle \ge -0.03$) because $f_{\rm att} s_e \sim 10^{-3}$. At $\psi = 10^5\,\mathrm{K^{1/2}\,cm^3}$, $\langle Z\rangle = 0.80, 1.09, 1.30$. Raising $T$ from $20$ to $1000\,\mathrm{K}$ leaves $\langle Z\rangle(\psi)$ nearly invariant above $\psi \approx 10^4\,\mathrm{K^{1/2}\,cm^3}$, but shifts $\langle Z\rangle$ of $\mathrm{C_{54}H_{18}}$ by up to $0.3$ at low $\psi$ through the temperature dependence of anion survival $s_e$. Truncating photons below $1\,\mathrm{eV}$ instead of $0.5\,\mathrm{eV}$ raises $f(-1)$ of $\mathrm{C_{24}H_{12}}$ by $9\text{–}15\%$ (via optical old-star photodetachment) and leaves $\mathrm{C_{54}H_{18}}$ and larger PAHs unchanged because their $\mathrm{EA}_1 > 1\,\mathrm{eV}$.

## Comparison with published charge models

Because PDR, galaxy, and dust-evolution codes differ strongly in their capture, attachment, cross-section, and charge-ladder assumptions, {numref}`fig-cb-models-psi` and {numref}`tbl-cb-model-comp` compare CALIMA's pure photo–recombination balance at $T = 100\,\mathrm{K}$ ($n({\rm H}) = 0$, $G_0 = 1.7$, zero gas ions) directly against four widely used models evaluated with pyCALIMA's own implementations (`montillaud13`, `andrews16`, `murga_charge`):

1. **{cite:t}`cb-Montillaud2013`:** Restricted to $Z \in \{0, +1\}$ (no anions, no dications), using {cite:t}`cb-Malloci2007` $\sigma_{\rm UV}$, {cite:t}`cb-LePage2001` yields, the {cite:t}`cb-Mathis1983` field ($G_0 = 1.7$), and a fixed empirical recombination rate $\alpha_{300}\,(300\,\mathrm{K}/T)^{1/2}$ per parent.
2. **{cite:t}`cb-Andrews2016`:** Intact ladder $Z \in \{-1, \dots, Z_{\max}\}$ (transcribing their Table A.1, which lists $\mathrm{EA}_1 = 0.56\,\mathrm{eV}$ for $\mathrm{C_{96}H_{24}}$ instead of BT94's $3.11\,\mathrm{eV}$ and omits $Z = -2$ in `andrews16.IONISATION`), Kurucz $15{,}000\,\mathrm{K}$ stellar template (`kp00_15000`; {doc}`absorption`) scaled to $G_0 = 1.7$, {cite:t}`cb-Malloci2007` $\sigma_{\rm UV}$, {cite:t}`cb-Jochims1996` yields, {eq}`eq-cb-capture` with $s = 1$ on cations, and statistical `Attachment` with $f_{\rm att} = 1$ on neutrals.
3. **{cite:t}`cb-Murga2020`, {cite:t}`cb-Murga2022`:** Evaluated using the configuration fitted to {cite:t}`cb-Murga2022`'s Figshare data (`MURGA2022`, assumed here for {cite:t}`cb-Murga2020` as well): fixed WD01a carbonaceous sphere ($a_{\rm sph} = 10\,(N_{\rm C}/468)^{1/3}\,\text{Å}$) on $Z \in \{-2, \dots, 9\}$, {cite:t}`cb-LiDraine2001` neutral PAH absorption, WD01a photoemission/photodetachment yields, {cite:t}`cb-Mathis1983` ISRF ($G_{\rm MMP83} = G_0/1.13$), $s = 1$ electron sticking on every charge, and `rounding = "int"` (truncation toward zero) in `murga_charge.z_min_wd01` ($Z_{\min} = 0$ for $\mathrm{C_{24}}$ and $\mathrm{C_{54}}$, $Z_{\min} = -1$ for $\mathrm{C_{96}}$).
4. **WD01a ({cite:t}`cb-WeingartnerDraine2001`):** Same spherical radius, optics, and yields as `MURGA2022`, but with WD01a's empirical electron sticking $s_{\rm WD}(Z > 0) = 0.5[1 - \exp(-a_{\rm sph}/10\,\text{Å})] = 0.16\text{–}0.22$ and $s_{\rm WD}(Z=0) = s_{\rm WD}(Z>0)/[1 + \exp(20-N_{\rm C})]$, plus `rounding = "floor"` (the printed "greatest integer less than $x$" definition in WD01a Eq. 24, giving $Z_{\min} = -1$ for $\mathrm{C_{24}}$ and $\mathrm{C_{54}}$, and $Z_{\min} = -2$ for $\mathrm{C_{96}}$ since $a_{\rm sph} = 5.90\,\text{Å} > 5.83\,\text{Å}$).

:::{figure} ../../_static/pah_photophysics/04-charge-balance/charge_models_vs_psi.png
:name: fig-cb-models-psi
:width: 100%
:alt: Mean charge versus psi at 100 K for C24H12, C54H18, and C96H24 comparing CALIMA, Montillaud+13, Andrews+16, Murga+20/22, and Weingartner & Draine (2001a).

Mean charge $\langle Z\rangle$ vs. $\psi$ at $T = 100\,\mathrm{K}$ ($G_0 = 1.7$, $n({\rm H}) = 0$, no ions) across $\mathrm{C_{24}H_{12}}$ (left), $\mathrm{C_{54}H_{18}}$ (middle), and $\mathrm{C_{96}H_{24}}$ (right) comparing CALIMA (default) against {cite:t}`cb-Montillaud2013`, {cite:t}`cb-Andrews2016`, {cite:t}`cb-Murga2020` / {cite:t}`cb-Murga2022`, and {cite:t}`cb-WeingartnerDraine2001`.
:::

:::{table} Structural comparison and resulting $\psi_0$ ($\langle Z\rangle = 0$, $\mathrm{K^{1/2}\,cm^3}$) and $\langle Z\rangle$ at $\psi = 10^2$ and $10^5\,\mathrm{K^{1/2}\,cm^3}$ ($T = 100\,\mathrm{K}$, $G_0 = 1.7$) across PAH charge models.
:name: tbl-cb-model-comp

| Model | $Z$ bounds ($\mathrm{C_{24}}/\mathrm{C_{54}}/\mathrm{C_{96}}$) | Capture $s(Z \ge 1)$ & geometry | Attachment $f_{\rm att} s_e$ | $\psi_0$ ($\mathrm{C_{24}}/\mathrm{C_{54}}/\mathrm{C_{96}}$) | $\langle Z\rangle(10^2)$ / $\langle Z\rangle(10^5)$ ($\mathrm{C_{54}H_{18}}$) |
|---|---|---|---|---:|---|
| CALIMA (default) | $-1\dots Z_{\max}$ | Weibull {eq}`eq-cb-cation-s`, $0.82\pi a_{\rm disc}^2$ | Size logistic {eq}`eq-cb-attach` $\times$ `Attachment` | $120 / 2984 / 4590$ | $-0.695$ / $+1.086$ |
| {cite:t}`cb-Montillaud2013` | $0, +1$ (all sizes) | Fixed empirical $\alpha_{300}$ ($\approx 0.7$) | $0$ (no anions) | — | $+0.004$ / $+0.780$ |
| {cite:t}`cb-Andrews2016` | $-1\dots Z_{\max}$ | $s = 1$, $0.82\pi a_{\rm disc}^2$ | $f_{\rm att} = 1$ $\times$ `Attachment` | $488 / 5266 / 3596$ | $-0.824$ / $+0.817$ |
| {cite:t}`cb-Murga2020`, {cite:t}`cb-Murga2022` | $0\dots 9$ / $0\dots 9$ / $-1\dots 9$ | $s = 1$, $\pi a_{\rm sph}^2$ | $s_{\rm WD} = 1$ above $Z_{\min} = -1$ | — / — / $2200$ | $+0.004$ / $+1.105$ |
| WD01a ({cite:t}`cb-WeingartnerDraine2001`) | $-1\dots Z_{\max}$ / $-1\dots Z_{\max}$ / $-2\dots Z_{\max}$ | $s_{\rm WD} \approx 0.16\text{–}0.22$, $\pi a_{\rm sph}^2$ | $0.15\text{–}0.22$ (`floor` $Z_{\min}$) | $631 / 587 / 490$ | $-0.417$ / $+1.673$ |

:::

Four physical differences explain the spreads in {numref}`fig-cb-models-psi` and {numref}`tbl-cb-model-comp`:

- **Why WD01a sits $+0.5$ to $+0.9$ higher than CALIMA at $\psi \ge 10^3\,\mathrm{K^{1/2}\,cm^3}$:** WD01a's spherical sticking $s_{\rm WD}(Z \ge 1) \approx 0.17\text{–}0.22$ for $\mathrm{C_{54}}\text{–}\mathrm{C_{96}}$ is $4\text{–}6\times$ smaller than CALIMA's $s \to 1$ ({eq}`eq-cb-cation-s`), and its spherical area $\pi a_{\rm sph}^2$ is smaller than $0.82\pi a_{\rm disc}^2$, suppressing recombination by an order of magnitude at large sizes while keeping $\psi_0 = 490\text{–}631\,\mathrm{K^{1/2}\,cm^3}$.
- **Why {cite:t}`cb-Andrews2016` differs by size ($\mathrm{C_{24}}/\mathrm{C_{54}}$ vs. $\mathrm{C_{96}}$):** Their $15{,}000\,\mathrm{K}$ Kurucz field (compared at equal Habing $G_0 = 1.7$) carries fewer high-energy $9\text{–}13.6\,\mathrm{eV}$ ionising photons than Draine/{cite:t}`cb-Mathis1983` (switching Andrews+16 to the {cite:t}`cb-Mathis1983` field raises $\langle Z\rangle(10^5\,\mathrm{K^{1/2}\,cm^3})$ of $\mathrm{C_{54}H_{18}}$ from $0.82$ to $1.03$). Combined with $f_{\rm att} = 1$ (vs. CALIMA's $0.0036$ at $\mathrm{C_{24}}$ and $0.68$ at $\mathrm{C_{54}}$) and $s = 1$ on cations, Andrews+16 sits more negative than CALIMA for $\mathrm{C_{24}H_{12}}$ and $\mathrm{C_{54}H_{18}}$ ($\psi_0 = 488, 5266\,\mathrm{K^{1/2}\,cm^3}$), whereas for $\mathrm{C_{96}H_{24}}$ the smaller tabulated $\mathrm{EA}_1 = 0.56\,\mathrm{eV}$ (Table A.1 of {cite:t}`cb-Andrews2016`) leaves it slightly less negative ($\psi_0 = 3596$ vs. $4590\,\mathrm{K^{1/2}\,cm^3}$). Switching CALIMA itself from Draine+old-stars to pure {cite:t}`cb-Mathis1983` changes $\langle Z\rangle$ by at most $0.08$ ($\psi_0 = 100, 2727, 4127\,\mathrm{K^{1/2}\,cm^3}$).
- **Why {cite:t}`cb-Montillaud2013` plateaus at $+1$ and lacks negative charges:** Dropping anions leaves $\langle Z\rangle \ge 0$ everywhere at low $\psi$, while omitting $+2$ caps $\langle Z\rangle \to +1$ at high $\psi$ despite matching CALIMA closely for $\mathrm{C_{24}H_{12}}$ around $\psi \sim 10^3\text{–}10^4\,\mathrm{K^{1/2}\,cm^3}$.
- **Why {cite:t}`cb-Murga2022` tracks CALIMA's cation curve above $\psi \sim 10^4\,\mathrm{K^{1/2}\,cm^3}$:** Taking $s = 1$ on cations puts {cite:t}`cb-Murga2022` within $0.1\text{–}0.2$ of CALIMA at high $\psi$ (reflecting $\pi a_{\rm sph}^2$ vs. $0.82\pi a_{\rm disc}^2$ and calibrated DFT IPs vs. WD01a spheres), whereas its `"int"` $Z_{\min} = 0$ eliminates anions entirely below $N_{\rm C} \approx 93$ ($\mathrm{C_{24}}$, $\mathrm{C_{54}}$ stay at $+0.004$ at $\psi = 10^2\,\mathrm{K^{1/2}\,cm^3}$).

## Diffuse-ISM ionised fraction against Draine & Li

Astrophysical dust-SED models ({cite:t}`cb-LiDraine2001`, {cite:t}`cb-DraineLi2007`, {cite:t}`cb-Draine2021`) characterise the optical split between neutral (`PAHneu`) and charged (`PAHion`) mid-IR templates through a single size-dependent **ionised fraction**:

$$
f_{\rm ion}(N_{\rm C}) \equiv 1 - f(Z = 0) = f(Z \le -1) + \sum_{Z \ge +1} f(Z),
$$ (eq-cb-fion)

which counts **both cations and anions** inside the ionised pool. Across {cite:t}`cb-LiDraine2001` (Table 2) and {cite:t}`cb-DraineLi2007` (§2.2), $f_{\rm ion}$ is defined as the mass-weighted average of three idealised diffuse-ISM phases illuminated by the $G_{\rm MMP83} = 1$ ($G_0 = 1.13$) ISRF:
- **CNM ($43\%$ weight):** $n({\rm H}) = 30\,\mathrm{cm^{-3}}$, $T = 100\,\mathrm{K}$, $n_e = 0.045\,\mathrm{cm^{-3}}$ ($\psi = 251\,\mathrm{K^{1/2}\,cm^3}$), ions $\mathrm{C^+}$ ($4.2\times 10^{-3}\,\mathrm{cm^{-3}}$) and $\mathrm{H^+}$ ($0.0408\,\mathrm{cm^{-3}}$);
- **WNM ($43\%$ weight):** $n({\rm H}) = 0.4\,\mathrm{cm^{-3}}$, $T = 6000\,\mathrm{K}$, $n_e = 0.04\,\mathrm{cm^{-3}}$ ($\psi = 2.19\times 10^3\,\mathrm{K^{1/2}\,cm^3}$), ion $\mathrm{H^+}$ ($0.04\,\mathrm{cm^{-3}}$);
- **WIM ($14\%$ weight):** $n({\rm H}) = 0.1\,\mathrm{cm^{-3}}$, $T = 8000\,\mathrm{K}$, $n_e = 0.099\,\mathrm{cm^{-3}}$ ($\psi = 1.02\times 10^3\,\mathrm{K^{1/2}\,cm^3}$), ion $\mathrm{H^+}$ ($0.099\,\mathrm{cm^{-3}}$). (Note: CALIMA's `Environment.n_h` passes $n({\rm H}) = 0.1\,\mathrm{cm^{-3}}$ in WIM, which is inactive for intact molecules under default `"dehydrogenated"`.)

{cite:t}`cb-Draine2021` (Eq. 2) approximate that three-phase diffuse-ISM standard with the smooth formula

$$
f_{\rm ion}^{\rm DL21}(a_{\rm sph}) = 1 - \frac{1}{1 + a_{\rm sph}/10\,\text{Å}},
\qquad
a_{\rm sph} = 10\,\left(\frac{N_{\rm C}}{468}\right)^{1/3}\ \text{Å}.
$$ (eq-cb-dl21-fion)

{numref}`fig-cb-diffuse-fion` and {numref}`tbl-cb-diffuse-fion` compare CALIMA across all $709$ complete PAHdb v4.00 molecules ($20 \le N_{\rm C} \le 270$, all charges $-1\dots+2$ present, Draine 1978 shape at $G_0 = 1.13$ with solar-circle old stars $1.13/1.7$ and full $\mathrm{C^+/H^+}$ ions; verified identical between default `Params` and `fission = False` to $2.2\times 10^{-16}$) against the three-phase WD01a benchmark (`murga_charge.f_wd01` with `rounding = "floor"`, {cite:t}`cb-Mathis1983` ISRF at $G_{\rm MMP83} = 1$, and $\mathrm{C^+}$ ions in CNM while WNM/WIM omit $\mathrm{H^+}$ collisions) and {eq}`eq-cb-dl21-fion`.

:::{figure} ../../_static/pah_photophysics/04-charge-balance/diffuse_fion_vs_dl.png
:name: fig-cb-diffuse-fion
:width: 100%
:alt: Diffuse-ISM ionised fraction f_ion against N_C comparing CALIMA's 709 complete PAHdb molecules with Li & Draine (2001), Draine & Li (2007), and Draine et al. (2021).

Diffuse-ISM ionised fraction {eq}`eq-cb-fion` across the $709$ complete PAHdb v4.00 molecules ($20 \le N_{\rm C} \le 270$, top axis $a_{\rm sph}$) under the three-phase conditions of {cite:t}`cb-LiDraine2001` (Table 2; $G_{\rm MMP83} = 1, G_0 = 1.13$). (a) Composite ($0.43\,\mathrm{CNM} + 0.43\,\mathrm{WNM} + 0.14\,\mathrm{WIM}$): CALIMA individual molecules (dots), binned median and $16\text{–}84\%$ band (solid blue), cation/anion decomposition (dot-dashed red / dotted gold), {cite:t}`cb-LiDraine2001` / {cite:t}`cb-DraineLi2007` WD01a three-phase curve (dashed purple), and {cite:t}`cb-Draine2021`'s standard law {eq}`eq-cb-dl21-fion` (dash-dotted grey). (b) Phase-by-phase $f_{\rm ion}$ comparing CALIMA medians (solid) and WD01a (dashed).
:::

:::{table} Diffuse-ISM ionised fraction $f_{\rm ion}$ (with negative $f(Z \le -1)$ and cation $f(Z \ge +1)$ breakdown; CALIMA medians are taken separately per channel, so anion and cation medians need not sum to $f_{\rm ion}$) predicted by CALIMA vs. {cite:t}`cb-LiDraine2001` / {cite:t}`cb-DraineLi2007` (WD01a three-phase) and {cite:t}`cb-Draine2021` ({eq}`eq-cb-dl21-fion`) at $G_{\rm MMP83} = 1$ ($G_0 = 1.13$).
:name: tbl-cb-diffuse-fion

| $N_{\rm C}$ ($a_{\rm sph}$) | Phase | CALIMA $f_{\rm ion}$ ($f(-1)$ / $f(\ge +1)$) | WD01a $f_{\rm ion}$ ($f(\le -1)$ / $f(\ge +1)$) | DL21 {eq}`eq-cb-dl21-fion` |
|---|---|---:|---:|---:|
| $\sim 24$ ($3.72\,\text{Å}$) | CNM / WNM / WIM | $0.009$ / $0.054$ / $0.030$ | $0.176$ / $0.307$ / $0.390$ | — |
|  | Composite | **$0.031$** ($0.001$ / $0.029$) | **$0.262$** ($0.173$ / $0.090$) | **$0.271$** |
| $\sim 35$ ($4.21\,\text{Å}$) | Composite | **$0.054$** ($0.029$ / $0.023$) | **$0.330$** ($0.221$ / $0.109$) | **$0.296$** |
| $\sim 54$ ($4.87\,\text{Å}$) | CNM / WNM / WIM | $0.363$ / $0.461$ / $0.656$ | $0.261$ / $0.439$ / $0.520$ | — |
|  | Composite | **$0.446$** ($0.433$ / $0.014$) | **$0.374$** ($0.239$ / $0.135$) | **$0.327$** |
| $\sim 96$ ($5.90\,\text{Å}$) | Composite | **$0.690$** ($0.680$ / $0.008$) | **$0.410$** ($0.233$ / $0.178$) | **$0.371$** |
| $\sim 150$ ($6.84\,\text{Å}$) | Composite | **$0.724$** ($0.715$ / $0.009$) | **$0.436$** ($0.222$ / $0.215$) | **$0.406$** |
| $\sim 216$ ($7.73\,\text{Å}$) | CNM / WNM / WIM | $0.599$ / $0.729$ / $0.861$ | $0.289$ / $0.584$ / $0.583$ | — |
|  | Composite | **$0.691$** ($0.677$ / $0.014$) | **$0.457$** ($0.209$ / $0.248$) | **$0.436$** |

:::

Three key results emerge from comparing CALIMA against Draine & Li:

1. **Steep step instead of a gradual rise:** {cite:t}`cb-LiDraine2001` / {cite:t}`cb-DraineLi2007` (and {eq}`eq-cb-dl21-fion`) rise smoothly from $f_{\rm ion} = 0.26$ ($N_{\rm C} \approx 24$) to $0.46$ ($N_{\rm C} \approx 216$), whereas CALIMA predicts a sharp transition around $N_{1/2} = 50$ driven by {eq}`eq-cb-attach`—staying almost completely neutral at $N_{\rm C} \le 35$ ($f_{\rm ion} = 0.03\text{–}0.05$) and jumping to $0.45\text{–}0.72$ at $N_{\rm C} = 54\text{–}216$.
2. **Anion-dominated vs. balanced charge split:** Whereas WD01a's diffuse-ISM $f_{\rm ion}$ above $N_{\rm C} = 50$ splits nearly evenly between negative charges ($0.21\text{–}0.24$) and cations ($0.14\text{–}0.25$), CALIMA's composite $f_{\rm ion}$ above $N_{\rm C} = 50$ is **overwhelmingly anionic** ($f(-1) = 0.43\text{–}0.72$, $f(\ge +1) \approx 0.01$; {numref}`fig-cb-diffuse-fion`a). Two factors produce this: (i) in all three standard {cite:t}`cb-LiDraine2001` diffuse phases ($\psi = 251, 2190, 1020\,\mathrm{K^{1/2}\,cm^3}$), $\psi$ lies below CALIMA's neutral crossing $\psi_0 \approx 3000\text{–}4600\,\mathrm{K^{1/2}\,cm^3}$ ({numref}`fig-cb-models-psi`), and (ii) for $\mathrm{EA}_1 \gtrsim 1.5\,\mathrm{eV}$ ($N_{\rm C} \ge 54$), `Attachment` keeps $s_e = 0.98\text{–}1.00$ even at $6000\text{–}8000\,\mathrm{K}$, making $f_{\rm att} s_e \approx 0.67\text{–}1.00$ ($2.5\text{–}5\times$ WD01a's $s_{\rm WD} = 0.19\text{–}0.27$ over $N_{\rm C} = 54\text{–}216$) while $s(N_{\rm C}) \to 1$ rapidly neutralises cations. Even adopting $G_0 = 1.7$ lowers the single-molecule composite $f_{\rm ion}$ of $\mathrm{C_{54}H_{18}}$ and $\mathrm{C_{96}H_{24}}$ only slightly ($0.490 \to 0.413$ and $0.713 \to 0.650$, vs. the $\pm 15\%$-bin medians $0.446$ and $0.690$ at $G_0 = 1.13$).
3. **Observational implication:** Because PAH anions and cations share strong $6\text{–}9\,\mu\mathrm{m}$ CC bands relative to $11.2\,\mu\mathrm{m}$ CH emission ({doc}`emission`), an anion-heavy diffuse-ISM $f_{\rm ion}$ may mimic a cation-rich SED in broad mid-IR band ratios despite opposite net grain charge, while strongly affecting gas-phase recombination onto $\mathrm{C^+}$ and $\mathrm{H^+}$ ({numref}`tbl-cb-validation`).

## Energy exchanged with the gas

The charge balance transfers energy between free gas particles, the molecule's vibrational reservoir, and colliding atoms. Every electron capture onto charge $Z \ge 0$ (producing charge $Z - 1$) deposits into the product PAH its threshold energy $\mathrm{IP}_{Z-1}$ ($\mathrm{EA}_1$ for $Z = 0 \to -1$) plus the captured electron's thermal kinetic energy $\langle E_k\rangle = k_{\rm B} T\,\tilde\Lambda/\tilde J$ ({eq}`eq-cb-jds87`–{eq}`eq-cb-lambdads87`). When `Params.recombination_heating = True` (default), that deposit enters the molecular cascade, radiating as IR emission ({doc}`emission`) and driving H and $\mathrm{H_2}$ loss when `Params.recombination_dissociation = True` ({doc}`hydrogenation`, {doc}`destruction`). Simultaneously, the gas loses only the captured electron's kinetic energy as recombination cooling (`Population.recombination_cooling`):

$$
\Lambda_{\rm rec} = n_e \sum_Z f(Z)\,\alpha_e(Z)\,\langle E_k\rangle(Z) \qquad [\mathrm{erg\,s^{-1}\ per\ molecule}],
$$ (eq-cb-rec-cool)

while gaining the outgoing photoelectron kinetic energy as photoelectric heating $\Gamma_{\rm pe}$ ({doc}`photoionisation`; gas cooling by fast electrons at $T \ge 10^4\,\mathrm{K}$ enters `lambda_coll` in {doc}`energetic-particles`).

Because dehydrogenated molecules carry associative detachment while intact molecules do not ({numref}`fig-cb-anion-nh`), `Population.gas_rates` evaluates all gas-coupling rates on the hydrogenation-weighted mixture

$$
f_{\rm mix}(Z) = p_{\rm H}(N_{\rm H,0})\,f(Z) + [1 - p_{\rm H}(N_{\rm H,0})]\,f_{\rm deh}(Z),
$$ (eq-cb-fmix)

where $p_{\rm H}(N_{\rm H,0})$ is the intact fraction from the hydrogenation chain ({doc}`hydrogenation`) and $f_{\rm deh}(Z)$ is the dehydrogenated molecules' charge distribution. Using `f_mix` instead of intact `f` moves $\Gamma_{\rm pe}$ by up to $4\%$ and $\Lambda_{\rm rec}$ by up to $0.6\%$ for $\mathrm{C_{24}H_{12}}$ near its hydrogenation transition, and by $< 10^{-4}$ for $\mathrm{C_{54}H_{18}}$ and larger PAHs.

:::{table} Charge-balance power channels of $\mathrm{C_{54}H_{18}}$ per absorbed photon power in a diffuse cloud ($G_0 = 1.7$, $n({\rm H}) = 50\,\mathrm{cm^{-3}}$, $n_e = 8\times 10^{-3}\,\mathrm{cm^{-3}}$, $T = 80\,\mathrm{K}$, $n({\rm C^+}) = 7\times 10^{-3}$, $n({\rm H^+}) = 10^{-3}\,\mathrm{cm^{-3}}$, actual $\psi = 1900\,\mathrm{K^{1/2}\,cm^3}$, nearest plotted grid point $1.8\times 10^3\,\mathrm{K^{1/2}\,cm^3}$) and a translucent cloud ($G_0 = 0.1$, $n({\rm H}) = 500\,\mathrm{cm^{-3}}$, $n_e = 0.07\,\mathrm{cm^{-3}}$, $T = 50\,\mathrm{K}$, $n({\rm C^+}) = 0.07$, $n({\rm Mg^+}) = 10^{-3}\,\mathrm{cm^{-3}}$, slightly non-neutral sum $0.071$, actual $\psi = 10\,\mathrm{K^{1/2}\,cm^3}$, nearest grid point $12\,\mathrm{K^{1/2}\,cm^3}$), both under the Draine field.
:name: tbl-cb-budget

| Channel | Carrier | Diffuse ($\psi = 1.8\times 10^3\,\mathrm{K^{1/2}\,cm^3}$) | Translucent ($\psi = 12\,\mathrm{K^{1/2}\,cm^3}$) |
|---|---|---:|---:|
| Photoelectric heating $\Gamma_{\rm pe}$ | Gas gains | $3.9\times 10^{-2}$ | $1.8\times 10^{-2}$ |
| Recombination cooling $\Lambda_{\rm rec}$ | Gas loses | $1.8\times 10^{-4}$ | $1.9\times 10^{-4}$ |
| Recombination deposit ($\mathrm{IP}_{Z-1} + \langle E_k\rangle$) | Molecule | $0.10$ | $0.049$ |
| Charge transfer, deposited ($\mathrm{IP}({\rm X}) - \mathrm{IP}_0$) | Molecule | $3.3\times 10^{-4}$ | $8.4\times 10^{-4}$ |
| Mutual neutralisation (not deposited) | Escaping atom | $1.9\times 10^{-3}$ | $0.14$ |

:::

As {numref}`tbl-cb-budget` and {numref}`fig-cb-energy-budget` show, recombination returns $5\text{–}10\%$ of the absorbed UV photon power to the molecule as internal heat (undone ionisation work), exceeding gas recombination cooling $\Lambda_{\rm rec}$ by several hundred times. In the ion-rich translucent cloud, mutual neutralisation liberates $14\%$ of absorbed photon power ($160\times$ the charge-transfer heat), routed entirely to the neutralised atom rather than PAH IR emission.

:::{figure} ../../_static/pah_photophysics/04-charge-balance/energy_budget.png
:name: fig-cb-energy-budget
:width: 100%
:alt: Powers of the charge balance relative to the absorbed photon power of C54H18 against psi, in a diffuse and a translucent cloud.

Charge-balance energy channels of $\mathrm{C_{54}H_{18}}$ normalised by absorbed photon power against $\psi$ in the diffuse (left) and translucent (right) benchmark clouds ({numref}`tbl-cb-budget`). Ion densities scale linearly with $n_e$, and dotted vertical lines mark each cloud's nominal $\psi$.
:::

For population abundances $x_s$ per H nucleus, `Population.gas_rates` returns per-H rates evaluated consistently on {eq}`eq-cb-fmix` (not implemented under `hydrogen_chain = "joint"`, where it raises `NotImplementedError`):
- `alpha_mn[ion]` ($\alpha_{\rm MN}^{\rm H}$) and `alpha_ct[ion]` ($\alpha_{\rm CT}^{\rm H}$, $\mathrm{cm^3\,s^{-1}}$): gas-ion destruction rate coefficients entering $\mathrm{d}n({\rm X^+})/\mathrm{d}t = -(\alpha_{\rm MN}^{\rm H} + \alpha_{\rm CT}^{\rm H})\,n({\rm X^+})\,n_{\rm H}$ (`alpha_ct_cations` in hot gas);
- `carbon_accretion`: $40\%$ of `alpha_ct["C+"]` retained as carbon accretion onto neutrals ({cite:t}`cb-Canosa1995`);
- `electron_source`, `proton_source`, `carbon_ion_source`: net free electrons released per H nucleus (photoionisation + photodetachment + associative detachment minus captures, plus passage ejecta) and hot-ion proton/$\mathrm{C^+}$ emission rates;
- `gamma_pe`, `lambda_rec` ($\mathrm{erg\,s^{-1}}$ per H nucleus): photoelectric heating and recombination cooling (plus `lambda_coll` in hot gas);
- `f`, `f_deh`, `f_mix`: intact, dehydrogenated, and hydrogenation-mixed charge matrices;
- `h2_source`, `h_sink`: photolytic $\mathrm{H_2}$ release and net H uptake ({doc}`hydrogenation`).

All conservation identities close to machine precision: `electron_source` matches `proton_source` minus the ion-driven upward flux inside the chain to $\le 2\times 10^{-15}$ of the capture flux; total recombination heating closes $\mathrm{IP}_{Z-1} + \langle E_k\rangle$ and $\Lambda_{\rm rec}$ closes $\langle E_k\rangle$ to $\le 4\times 10^{-16}$; and the translucent cloud IR emission rises by $99.98\text{–}100.0\%$ of the deposited charge-transfer power.

## Parameters

{numref}`tbl-cb-params` summarises all `Params` fields governing electron capture, attachment, ion–PAH reactions, and recombination heating.

:::{table} Charge-balance and gas-coupling parameters in `Params`.
:name: tbl-cb-params

| Parameter | Default | Options | Notes and empirical anchor |
|---|---|---|---|
| `Params.capture_model` | `"lab_cold"` | `"lab_pahs"`, `"bt94"`, `"lab_trend"`, `"wd01"` | Default fits $4$ FlAPI photo-ions ({eq}`eq-cb-cation-s`); others are comparisons (`"bt94"` sets $s = 1$, `"lab_trend"` power law capped by `capture_cap`, `"wd01"` sphere) |
| `Params.capture_scale` | `1.0` | float $\le 1/0.82$ | Ad hoc sensitivity multiplier $\eta_c$ on all captures, including neutral attachment |
| `Params.capture_t_power` | `0.0` | float (e.g. $0.25$) | Ad hoc $(T/300\,\mathrm{K})^{-\gamma_T}$ on cation capture ($\gamma_T = 0.25$ gives $T^{-0.75}$, {cite:t}`cb-Hamberg2011`), clipped at $1/0.82$ with warning |
| `Params.attachment_model` | `"size"` | `"ea"`, `"constant"` | $f_{\rm att}$ size logistic ({eq}`eq-cb-attach`); `"ea"` logistic in $\mathrm{EA}_1$ (`attachment_ea_half`, `attachment_ea_width`) and `"constant"` (`attachment_fraction`) are comparisons |
| `Params.attachment_f_low`, `attachment_nc_half`, `attachment_nc_power` | `0.003`, `50`, `10` | float | Parameters $(f_{\rm low}, N_{1/2}, p_{\rm att})$ of {eq}`eq-cb-attach` |
| `Params.sticking_neutral` | `"statistical"` | float (`BaselineModel`) | Fixed $f_{\rm att} s_e$ in `BaselineModel` only (`Population` raises if altered) |
| `Params.mn_efficiency` | `0.58` | float | Mutual neutralisation $\varepsilon_{\rm MN}$ ({eq}`eq-cb-mn`; {cite:t}`cb-Shuman2014`) |
| `Params.ion_neutral_efficiency` | `0.9` | float | Ion–neutral charge transfer $\varepsilon_{\rm CT}$ ({eq}`eq-cb-ct`; {cite:t}`cb-Canosa1995`) |
| `Params.associative_detachment` | `"dehydrogenated"` | `"all"` | Default restricts {cite:t}`cb-Demarais2012` $k_{\rm AD}$ to $N_{\rm H} < N_{\rm H,0}$; `"all"` includes intact anions |
| `Params.metal_adducts` | `False` | `True` | Opt-in $\mathrm{Na^+/Mg^+/Fe^+/Si^+}$ Langevin binding ({cite:t}`cb-Caraiman2003` unmeasured rate) |
| `Params.recombination_heating` | `True` | `False` | Deposits $\mathrm{IP}_{Z-1} + \langle E_k\rangle$ into product PAH per capture |
| `Params.recombination_dissociation` | `True` | `False` | Lets recombination deposits drive $\mathrm{H}/\mathrm{H_2}$ loss (`False`: IR cooling only) |

:::

## Validation

CALIMA's charge-balance module is anchored across laboratory experiments, diffuse and dark ISM observations, published model benchmarks, and numerical conservation tests ({numref}`tbl-cb-validation`):

:::{table} Summary of laboratory, astrophysical, and numerical validation checks for charge balance with the gas. Here $\Phi_{\rm PAH}$ denotes {cite:t}`cb-Wolfire2008`'s empirical PAH–$\mathrm{C^+}$ scaling factor and $x_{\rm PAH}$ denotes PAH abundance per H nucleus.
:name: tbl-cb-validation

| Benchmark | Target / reference | CALIMA result | Status & script |
|---|---|---|---|
| FlAPI photo-ion recombination | $4$ points ($N_{\rm C} = 10\text{–}16$, $300\,\mathrm{K}$; {cite:t}`cb-Novotny2005`, {cite:t}`cb-Biennier2006`) | $N_s = 23.51, b = 2.732$; model/data ratios $0.74\text{–}2.85$ | Pass (`test_pahchem_charge_invariants.py`) |
| Pentacene$^-$ survival | Storage ring $50\%$ at $2.52\,\mathrm{eV}$, $k_d$ slope $8.4\times 10^4$ ({cite:t}`cb-Iida2021`) | $k_d(3.5)/k_d(2.0)$ is $0.67\text{–}0.70\times$ data; $50\%$ point needs $f_{\rm att} = 0.009\text{–}0.08$ (vs. $0.0033$) | Slope pass (`check_iida21_pentacene.py`) |
| Coronene attachment | $\sigma \approx 3.8\times 10^{-16}\,\mathrm{cm^2}$ ($\times 10$, {cite:t}`cb-Denifl2005`) | $f_{\rm att} s_e(300\,\mathrm{K}) = 1.2\times 10^{-3}$ vs. $0.005$ ($\times 10$) | Within uncertainty (`04_charge_balance.py`) |
| $\mathrm{C\,I/C\,II}$ diffuse gas | {cite:t}`cb-Wolfire2008` $\Phi_{\rm PAH} \approx 0.2\text{–}0.4$ ($N_{\rm C}=50\text{–}100$) | Effective $\Phi_{\rm PAH} = 0.36$; $28$-line median obs/model $= 1.01$ | Pass (`check_diffuse_ionisation.py`) |
| Diffuse-cloud metals | {cite:t}`cb-Lepp1988` $\zeta\,\mathrm{Per}$ ($x_{\rm PAH}\sim 10^{-7}$) & $\zeta\,\mathrm{Oph}$ ($6\times 10^{-7}$) | Fitted $x_{\rm PAH} = 1.4\times 10^{-7}$ ($\zeta\,\mathrm{Per}$), $7.0\times 10^{-7}$ ($\zeta\,\mathrm{Oph}$) for $N_{\rm C}=32\text{–}40$ | Pass (`check_diffuse_ionisation.py`) |
| Diffuse $x_e$ balance | {cite:t}`cb-WeingartnerDraine2001b` Sect. 7 ($n_{\rm H} = 30\,\mathrm{cm^{-3}}, 100\,\mathrm{K}$) | $x_e = 3.07\times 10^{-4}$ vs. $3.12\times 10^{-4}$ (published WD01b $\alpha_g({\rm H^+})$) | Pass (`check_diffuse_ionisation.py`) |
| Dark-cloud charge | {cite:t}`cb-Tielens2021` Fig. 10.22; {cite:t}`cb-Flower2026` criterion | Crossover $n(\mathrm{H_2}) = 1.3\times 10^2\,\mathrm{cm^{-3}}$ (`"dehydrogenated"`) vs. $8.3\times 10^3$ (`"all"`) | Bracket (`check_dense_cloud_charge.py`) |
| Numerical solver & budgets | Exact $40$-digit `mpmath` stationary solve, energy/electron closure | Relative diff $\le 1.6\times 10^{-11}$ ($f > 10^{-10}$), budgets $\le 2\times 10^{-15}$ | Pass (`test_pahchem_charge_invariants.py`) |

:::

Across diffuse-cloud benchmarks (`check_diffuse_ionisation.py`), pairing CALIMA's size-logistic $f_{\rm att}$ with $N_{\rm C} = 50\text{–}100$ reproduces {cite:t}`cb-Wolfire2008`'s observed $\mathrm{C\,I/C\,II}$ ratios ($\Phi_{\rm PAH} \approx 0.36$) without free parameters, while $N_{\rm C} = 32\text{–}40$ closely recovers {cite:t}`cb-Lepp1988`'s inferred $x_{\rm PAH}$ toward $\zeta\,\mathrm{Per}$ and $\zeta\,\mathrm{Oph}$ and {cite:t}`cb-WeingartnerDraine2001b`'s electron fraction $x_e$. Meanwhile, the sharp contrast with {cite:t}`cb-LiDraine2001` / {cite:t}`cb-DraineLi2007` in {numref}`fig-cb-diffuse-fion` highlights why measuring attachment across $N_{\rm C} = 24\text{–}60$ and intact $\mathrm{PAH^- + H}$ rates in cold clouds remain the highest-leverage empirical priorities for interstellar PAH charging.

## References

:::{bibliography}
:filter: docname in docnames
:keyprefix: cb-
:labelprefix: cb-
:::
