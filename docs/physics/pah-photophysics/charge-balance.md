(pah-photophysics-charge-balance)=
# Charge balance with the gas

Electron capture and attachment, collisions with ions (charge transfer, mutual neutralisation), the steady-state charge distribution, and the heating and cooling of the gas through the PAHs.

## What sets a PAH's charge

Each PAH is a chain of charge states. Photoionisation and photodetachment ({doc}`photoionisation`) move it up the
chain, and electron capture and collisions with ions move it down toward balance. This page gives the rates that
pull the charge down, the steady state of the whole chain, and the energy exchanged with the gas on the way.

The photoionisation rate is proportional to the radiation field $G_0$, and the capture rate to the electron density
$n_e$ and, weakly, to the temperature $T$. The steady state therefore depends mostly on the single number

$$
\psi = \frac{G_0\sqrt{T}}{n_e}\quad[{\rm K^{1/2}\,cm^{3}}],
$$

which is large where the field is strong and electrons are scarce, so PAHs are positive, and small in dense
shielded gas, where they are negative. The conditions $G_0$, $T$, $n_e$, $n_{\rm H}$ and the ion densities are inputs.
pahchem does not predict them.

## Electron capture: the collision rate

Every capture, attachment and ion rate below is a fraction of one classical collision rate. This section defines it.

An electron is captured by a PAH of charge $Z$ at the rate coefficient

$$
\alpha_e(Z) = s\;0.82\,\pi a^2\,\langle v_e\rangle\,\tilde J(\tau,\nu),
\qquad \langle v_e\rangle = \sqrt{\frac{8kT}{\pi m_e}},\quad a = 0.9\sqrt{N_{\rm C}}\ {\rm \AA},
$$

with $\tau = a k T/e^2$ and $\nu = Z$. The factor $\tilde J$ of Draine & Sutin (1987) holds the Coulomb focusing
on a cation and the image-charge attraction on a neutral (for $Z = 0$, $\tilde J = 1 + \sqrt{\pi/2\tau}$). The
sticking $s$ is the share of collisions that end with the electron bound. It is 1 for the classical capture of
Bakes & Tielens (1994), and the next two sections give it for cations and neutrals.

**The convention.** The capture area is a disc of radius $a$ (Wolfire et al. 2008, Appendix A; Andrews et al. 2016,
Appendix A) times 0.82. The 0.82 is the limit of Verstraete et al. (1990, Appendix A) for a disc whose capture is
dominated by a $1/r$ attraction, $\tfrac12 + 1/\pi$. For a neutral, with no Coulomb term, the geometric disc
would give 0.5. pahchem keeps 0.82 on every charge as one convention, and every sticking, attachment fraction and ion
efficiency on this page is stated against it. Their anchors were derived in it, so a different disc factor would only
rescale them. With this convention the classical capture of a cation at 100 K is
$2.4\times10^{-5}$, $3.5\times10^{-5}$ and $4.7\times10^{-5}$ cm$^3$ s$^{-1}$ for C$_{24}$H$_{12}$,
C$_{54}$H$_{18}$ and C$_{96}$H$_{24}$.

## Recombination with cations

A cation that meets an electron does not always keep it. This section gives the share $s$ that does, as a function
of size, and what constrains it.

$$
s(N_{\rm C}) = 1 - \exp\!\left[-\left(\frac{N_{\rm C}}{N_s}\right)^{b}\right],
\qquad N_s = 23.5,\quad b = 2.73 .
$$

The two parameters are fitted, in the logarithm of the rate and weighted by the quoted errors, to the four photo-ion
measurements of the table. Those ions are made 0.1 to 0.5 eV above their ionisation threshold, so they are near
their ground state, as interstellar cations are. The ions of the charge-transfer experiments (FALP-MS, and VENDAMS, in which the cations
were made by charge transfer from Ar$^+$ and Xe$^+$ with 4 to 8 eV of excess energy) can be internally hot, and are
shown but not fitted. The two naphthalene values from charge-transfer ions differ by a factor 3, and Biennier et al. (2006) find
charge-transfer ions of acenaphthene recombining three times faster than photo-ions. Benzene (6 carbon atoms) is left out, since its recombination is
dissociative.

| Molecule | $N_{\rm C}$ | $k$ at 300 K ($10^{-6}$ cm$^3$ s$^{-1}$) | $s$ | Cations made by | Reference |
|---|---|---|---|---|---|
| azulene | 10 | 1.1 | 0.13 | photoionisation (fitted) | Biennier et al. (2006) |
| acenaphthene | 12 | 0.5 | 0.05 | photoionisation (fitted) | Biennier et al. (2006) |
| anthracene | 14 | 2.4 | 0.23 | photoionisation (fitted) | Novotný et al. (2005) |
| pyrene | 16 | 4.1 | 0.37 | photoionisation (fitted) | Novotný et al. (2005) |
| naphthalene | 10 | 0.3 | 0.03 | charge transfer (FALP-MS) | Abouelaziz et al. (1993) |
| naphthalene | 10 | 0.9 | 0.10 | charge transfer (VENDAMS) | Wiens et al. (2015) |
| phenanthrene | 14 | 1.7 | 0.16 | charge transfer (FALP-MS) | Hassouna et al. (2003), as quoted by Biennier et al. (2006) |
| fluoranthene | 16 | 2.5 | 0.22 | charge transfer, mixed ions | Rebrion-Rowe et al. (2003) |

The fit gives $s = 0.30$, 0.65, 0.86 and 0.99 at $N_{\rm C}$ = 16, 24, 30 and 40, and 1 above 50.

**What is measured and what is not.** The data end at $s = 0.37$ (pyrene, $N_{\rm C}$ = 16). The rise to unity
beyond is the shape of the function, and the saturation at $s = 1$ is assumed, not measured. For
comparison the figure shows Gatchell et al.'s (2024) modelled electron capture by C$_{60}^+$ (a
Landau-Zener model, not a measurement), $9.6\times10^{-6}$ cm$^3$ s$^{-1}$ at 300 K, which is 0.44 of the
curve at $N_{\rm C}$ = 60: an $s$ of order 0.5 to 1 is plausible there, but not tested. A fit to every PAH point
(`capture_model="lab_pahs"`) is within 0.04 of the default at every size. WD01's graphite
sphere gives a flat 0.14 to 0.19 and meets the smallest points only.

```{figure} ../../_static/pah_photophysics/04-charge-balance/cation_sticking.png
:width: 70%
:alt: Cation sticking against the number of carbon atoms: measured points, the default fit, two comparison curves, and the modelled C60 cation.

The sticking $s$ of electrons on PAH cations at 300 K, relative to the classical capture. Filled circles are the
photo-ion measurements that are fitted; open symbols are charge-transfer ions, shown but not fitted. The shaded
region is the extrapolation.
```

**Dications and higher.** No capture on a dication is measured. The code applies the same $s$ to every positive
charge, with the larger Coulomb focusing of $\tilde J$ for the higher charge (the rate of C$_{24}$H$_{12}^{2+}$ is
1.7 times that of the cation at 100 K). An anion does not capture a second electron.

## Electron attachment to neutrals

A neutral PAH can catch an electron into a bound anion, but only if the anion survives. This section splits the
process into the share of collisions that form a temporary anion and the share of those that stay bound.

The attachment coefficient is the classical capture of a neutral multiplied by $f\,s_e$:

$$
\alpha_{\rm att} = f\,s_e\;0.82\,\pi a^2\,\langle v_e\rangle\,\tilde J(\tau,0),
\qquad f = f_{\rm low} + \frac{1 - f_{\rm low}}{1 + (N_{1/2}/N_{\rm C})^{p}},
$$

with $f_{\rm low} = 0.003$, $N_{1/2} = 50$ and $p = 10$.

- **$f$** is the share of the classical captures that form the temporary anion, the rest scatter. It is a logistic
  in $N_{\rm C}$ (`attachment_model="size"`), chosen to join the two groups of anchors below.
- **$s_e$** is the statistical survival of the hot anion (`attachment.Attachment`). The captured electron leaves the
  anion with the internal energy EA $+$ $E_n$ $+$ $\varepsilon$ (the electron affinity, the neutral's vibrational
  energy and the electron's kinetic energy). The anion either re-emits the electron, with the rate fixed by
  detailed balance with the capture cross section $f\,\sigma_c$, or cools by infrared emission of its harmonic
  modes below the EA, where it is bound. $s_e$ is the probability of the second outcome averaged over the electrons'
  energies. It is near 1 for EA above 1.5 eV ($N_{\rm C} \ge 54$) and 0.3 for coronene (EA 0.48 eV, $f\,s_e$ = 1.2$\times10^{-3}$
  at 300 K). The same $f$ sets the delayed part of the anion's photodetachment
  ({doc}`photoionisation`). The anion's cooling has no electronic transitions and no recurrent fluorescence.

**Anchors.** Nothing is measured for $N_{\rm C}$ between 24 and 60 (Tielens 2021, Sect. 8.7.2), so the logistic rests
on the two ends. The table gives them in the convention above.

| Molecule | $N_{\rm C}$ | Measurement | Constraint on $f$ or $f\,s_e$ | Logistic |
|---|---|---|---|---|
| anthracene | 14 | flow tubes, 48 to 300 K, collisionally stabilised (Canosa et al. 1994; Moustefaoui et al. 1998) | $f \approx 0.002$ to 0.005 | 0.003 |
| coronene | 24 | parent-anion cross section near 0 eV, $3.8\times10^{-16}$ cm$^2$, calibrated to a factor 10 (Denifl et al. 2005) | $f\,s_e \approx 0.005$ ($\times$ or $\div$ 10) | $f\,s_e$ = 1.2$\times10^{-3}$ |
| pentacene$^-$ | 22 | survival of the hot anion in a storage ring (Iida et al. 2021) | $f \approx 0.009$ to 0.08 (stand-in modes) | 0.0033 |
| C$_{60}$ | 60 | flow tube, $\sim 10^{-6}$ cm$^3$ s$^{-1}$ at 400 and 625 K, scale uncertain by 3 (Viggiano et al. 2010) | $f \approx 0.72$ and 0.47; 1.7 and 1.1 with the cage radius 3.54 Å | 0.86 |

Carelli et al. (2013) give temporary-anion rates for anthracene, perylene and coronene that correspond to
$f \approx 0.003$, as upper bounds from theory. Flower & Pineau des Forêts (2026) argue they are too low by two to
three orders of magnitude, so they are not used as an anchor. The C$_{60}$ value depends on the convention: the real cage radius, with no disc factor, gives an $f$ above 1,
so C$_{60}$ shows that $f$ is of order unity there, not that it is 0.5 to 0.7. WD01's own logistic ($s_e$ of eq. 28, centred at
$N_{\rm C}$ = 20 with a steepness of one per atom, fitted to $N_{\rm C} \le 20$) describes the same low-mass data, so the data do not
fix the centre of the logistic.

```{figure} ../../_static/pah_photophysics/04-charge-balance/attachment.png
:width: 100%
:alt: Left, the attachment fraction against the number of carbon atoms with the anchors; right, the same multiplied by the survival of the anion.

(a) The attachment fraction $f$: the default size logistic, the opt-in logistic in the electron affinity (one
point per library anion), and the anchors; filled and open C$_{60}$ symbols are the two radius conventions. (b) The
factor $f\,s_e$ on the capture rate at 300 K for the library's anions. The shaded band is the size range with no
measurement.
```

**Pentacene$^-$.** Iida et al. (2021) stored hot pentacene anions (EA 1.43 eV) and measured the fraction that
survives against its internal energy: half survive at about 2.5 eV and none above 2.9 eV. PAHdb has no
pentacene anion, so the neutral's and the cation's modes stand in for it, which brackets the answer. The energy
dependence agrees: the ratio of the detachment rates at 3.5 and 2.0 eV is 0.67 to 0.70 of Iida et al.'s $8.4\times10^4$.
The absolute level fixes $f$: the survival reaches one half at 2.0 to 2.2 eV for $f = 1$, and at 2.65 to 3.0 eV for the
default logistic ($f = 0.0033$). Iida et al.'s curve needs $f = 0.009$ (neutral's modes) to 0.08 (cation's modes), 2.7 to 25
times the logistic, and the logistic is not fitted to it.

```{figure} ../../_static/pah_photophysics/04-charge-balance/pentacene_survival.png
:width: 70%
:alt: Survival of hot pentacene anions against internal energy, the measurement and the model at three values of f with two sets of stand-in modes.

Survival of hot pentacene$^-$ against detachment as a function of its internal energy: Iida et al. (2021, black,
read from their figure) and the model at three values of $f$, with the neutral's modes (solid) and the cation's
modes (dashed) standing in for the anion's.
```

Two other options are kept for comparison: `attachment_model="ea"` makes $f$ a logistic in the electron affinity
(centre 2.0 eV, width 0.2 eV), and `"constant"` sets $f$ to `attachment_fraction`. `sticking_neutral` fixes
$f\,s_e$ to a number, but only in the baseline model (`BaselineModel`); the population raises if it is set to
anything but `"statistical"`.

## Collisions with ions

Ions in the gas also change a PAH's charge. This section gives the three reactions that matter below $10^4$ K, the
ions that take part, and where each reaction's energy goes. The ions and their densities are inputs
(`Environment.ions`; H$^+$, He$^+$, C$^+$, N$^+$, O$^+$, Si$^+$, S$^+$, Mg$^+$, Fe$^+$, Na$^+$, Ne$^+$).

**Charge transfer onto a neutral.** X$^+$ + PAH$^0$ $\to$ X + PAH$^+$ happens when the ionisation energy of the atom
exceeds the PAH's, IP(X) $>$ IP(0). It takes the Langevin rate of a polarisable molecule,

$$
k_{\rm CT} = \varepsilon_{\rm CT}\,2\pi e\sqrt{\frac{\alpha_{\rm pol}}{\mu}},\qquad
\alpha_{\rm pol} = 1.75\,N_{\rm C}\ {\rm \AA^3},\quad \varepsilon_{\rm CT} = 0.9,
$$

with $\mu$ the reduced mass. The polarisability per carbon atom matches pyrene and coronene (Tielens 2021, Table 6.5)
and is about 25 % low at $N_{\rm C}$ = 54, which lowers the rate by 13 %. The efficiency 0.9 is the total reaction efficiency of He$^+$ and C$^+$ on anthracene (Canosa et al.
1995); Ar$^+$ gives 0.4 to 0.6, and the 0.9 is used for every ion. With C$^+$, 60 % of the collisions transfer the charge and 40 % keep the carbon
atom (`carbon_accretion` of `gas_rates`).

**Mutual neutralisation.** X$^+$ + PAH$^-$ $\to$ X + PAH is the Coulomb-focused capture of the ion by the anion,

$$
k_{\rm MN} = \varepsilon_{\rm MN}\;0.82\,\pi a^2\,\langle v_\mu\rangle\,\tilde J,
\qquad \varepsilon_{\rm MN} = 0.58,
$$

with the ion's reduced mass in $\langle v_\mu\rangle$ and $\tilde J$ of Draine & Sutin (1987) for a $+1$ ion on a molecule of charge $-1$. The efficiency scales this to Shuman et al.'s (2014) measured
$2.7\times10^{-7}\,\mu^{-1/2}$ cm$^3$ s$^{-1}$ at 300 K (halide anions with polyatomic cations; 0.77 of Hickman's limit).
Their $T^{-1/2}$ is the model's, since they measured at 300 K only. No PAH$^-$ + X$^+$ rate is measured. Cations do not react with ions below about $10^4$ K, for lack of
a way over the Coulomb barrier (hot gas is in {doc}`energetic-particles`).

**Associative detachment.** PAH$^-$ + H $\to$ PAH-H + e$^-$ at $7.8\times10^{-10}$ cm$^3$ s$^{-1}$ (Demarais et al. 2012,
$\pm$ 50 %) frees an electron. It was measured on dehydrogenated anions only (C$_6$H$_5^-$, C$_{10}$H$_7^-$, C$_{14}$H$_9^-$), with
efficiencies of 0.42, 0.34 and 0.30 falling with size, and nothing is measured for an intact anion. The default
(`associative_detachment="dehydrogenated"`) therefore applies it to the dehydrogenated anions only. The molecules that have lost H
($N_{\rm H} < N_{\rm H,0}$) get their own charge distribution, which includes the reaction; the intact molecule's does not, unless
`"all"` applies it to every anion. The hydrogenation distribution says which share of a molecule is intact
({doc}`hydrogenation`).

**Metal adducts.** With `metal_adducts=True`, Na$^+$, Mg$^+$, Fe$^+$ and Si$^+$ also bind to a neutral below the
charge-transfer threshold, as a $+1$ step at the same Langevin rate. No formation rate is measured: Caraiman & Böhme
(2003) measured only the ligation of preformed Fe$^+$-coronene. It is off by default.

| Reaction | Rate | Efficiency | Source | Energy to the PAH |
|---|---|---|---|---|
| X$^+$ + PAH$^0$ $\to$ X + PAH$^+$, IP(X) $>$ IP(0) | Langevin, $\alpha_{\rm pol}$ = 1.75 $N_{\rm C}$ Å$^3$ | 0.9 (`ion_neutral_efficiency`) | Canosa et al. (1995) | IP(X) $-$ IP(0), all of it, an upper bound |
| X$^+$ + PAH$^-$ $\to$ X + PAH | Coulomb-focused capture of the ion | 0.58 (`mn_efficiency`) | Shuman et al. (2014) | none: the atom takes IP(X) $-$ EA |
| PAH$^-$ + H $\to$ PAH-H + e$^-$ | $7.8\times10^{-10}$ cm$^3$ s$^{-1}$ | | Demarais et al. (2012) | none |
| [M-PAH]$^+$ adduct (opt-in) | Langevin | 0.9 | none | none |

For C$_{54}$H$_{18}$ the rates with C$^+$ are $6.0\times10^{-9}$ cm$^3$ s$^{-1}$ for charge transfer onto the neutral
(independent of $T$) and $1.4\times10^{-7}$ for mutual neutralisation at 100 K.

**Where the energy goes.** In a charge transfer the PAH$^+$ keeps IP(X) $-$ IP(0). That is an upper bound, since the
atom's excitation and the pair's kinetic energy are not measured, and the same amount is given to the 40 % of C$^+$
collisions that keep the carbon. A mutual neutralisation puts nothing into the PAH: its energy goes mostly to
exciting the atom. The deposits are followed in the IR emission and the loss rates of the product ({doc}`hydrogenation`,
{doc}`destruction`).

**Dense gas.** Associative detachment decides the anion fraction when photodetachment is weak. Equal to the photodetachment
rate at $n({\rm H})$ of 9 to 84 cm$^{-3}$ with old-star light and 0.03 to 0.05 cm$^{-3}$ without, it can empty the anions
of dense shielded gas if it applies to the intact molecule, as the figure shows. There almost every molecule is intact, so the
default distribution is the intact one. This is not settled ({doc}`open-questions`).

```{figure} ../../_static/pah_photophysics/04-charge-balance/anion_vs_nH.png
:width: 100%
:alt: Anion fraction of three PAHs against the hydrogen density, for the default associative detachment and for every anion, with and without old-star light.

The anion fraction of three PAHs in a dense, shielded cell ($G_0 = 10^{-3}$, $n_e = 10^{-3}$ cm$^{-3}$, 10 K) against
$n({\rm H})$. Solid lines: the default, the intact molecule's distribution, which has no associative detachment (the dehydrogenated molecules' has it).
Dashed: it applies to every anion. Dotted lines: where $7.8\times10^{-10}\,n({\rm H})$ equals the photodetachment rate. The
left panel has the Draine field with old-star light, the right panel without.
```

## The charge distribution

All the steps above are combined into one chain per molecule, which is solved for its steady state. This section gives
the steps and the balance.

The steps up are photoionisation and photodetachment, associative detachment, mutual neutralisation and charge transfer
from ions. The steps down are electron captures and, for internally hot cations, proton emission ({doc}`destruction`). Some processes jump
several charges at once: the carbon 1s absorption and its Auger decay (`kshell="auger"`, in fields that reach 282 eV),
the opt-in double ionisation, and the opt-in cosmic-ray and hot-gas passages ({doc}`photoionisation`,
{doc}`energetic-particles`). No net flux crosses any cut between charge $i$ and $i+1$:

$$
f(i+1)\,d(i+1) = \sum_{j\ge1}\ \sum_{m=0}^{j-1} f(i-m)\,k_j(i-m),
$$

where $d$ is the single down step (capture, plus proton emission) and $k_j(i)$ the rate of a step from $i$ up by $j$. The
recursion gives every $f(i)$ exactly in logarithms, from the lowest charge the field can reach. A step past the top
charge lands on the top where the top is the emission limit of the molecule (it then sheds the extra charge as a
proton or C$^+$, {doc}`destruction`), and is a loss from the chain elsewhere. The solution
agrees with an exact solution of the whole chain to $2\times10^{-11}$ (relative, for fractions above $10^{-10}$) and
balances each state to better than $10^{-12}$. The chain needs $n_e > 0$.

```{figure} ../../_static/pah_photophysics/04-charge-balance/charge_distribution.png
:width: 100%
:alt: Left, mean charge against psi for three sizes, and for one size at 20 and 1000 kelvin; right, the fractions of each charge of C54H18 against psi.

(a) The mean charge against $\psi$ in a Draine field with old-star light, for three sizes at 100 K, and for
C$_{54}$H$_{18}$ at 20 and 1000 K (dotted and dashed). (b) The fractions of the charge states of C$_{54}$H$_{18}$ at 100 K.
```

The mean charge is zero at $\psi$ = 120, 3000 and 4600 for C$_{24}$H$_{12}$, C$_{54}$H$_{18}$ and C$_{96}$H$_{24}$. Below that
the larger molecules are anions (96 % of C$_{54}$H$_{18}$ at $\psi = 10$), while C$_{24}$H$_{12}$ stays neutral (its
$f\,s_e$ is $10^{-3}$, so its mean charge is above $-0.03$). At $\psi = 10^5$ the mean charges are 0.8, 1.1 and 1.3. The curves
at different temperatures coincide above $\psi \approx 10^4$ and differ by up to 0.3 at lower $\psi$, where the anions'
attachment depends on $T$. Light below 1 eV matters for the charge only through the smallest anions: starting the field at
1 eV instead of 0.5 eV changes $f(-1)$ of C$_{24}$H$_{12}$ by 9 to 15 % and nothing from C$_{54}$H$_{18}$ up.

## Energy exchanged with the gas

The charge balance moves energy between the gas, the molecule and, in ion reactions, the atom. This section follows each
channel, and the quantities `Population.gas_rates` gives to a gas network.

A capture into charge $z$ leaves in the molecule its threshold, ${\rm IP}(z\to z+1)$ (the EA for the anion), plus the kinetic
energy of the electron. That energy is heat in the molecule, which it sheds as infrared emission, and where it is enough,
as the loss of H and H$_2$ ({doc}`hydrogenation`, {doc}`destruction`). The mean kinetic energy of a captured electron is the
Coulomb-weighted one of Draine & Sutin (1987), $\langle E_k\rangle = kT\,\tilde\Lambda/\tilde J$, which is $\approx 1.0\,kT$ on a cation and $1.5\,kT$ on a neutral (0.0086 and 0.013 eV at 100 K). This energy is taken from
the gas as the recombination cooling $\Lambda_{\rm rec} = \sum n_e f(z)\,\alpha_e(z)\,\langle E_k\rangle$. The gas gains
the kinetic energy of the photoelectrons as the photoelectric heating $\Gamma_{\rm pe}$ ({doc}`photoionisation`). In gas of
$10^4$ K or hotter the stopping of fast captured electrons is in {doc}`energetic-particles`.

The figure and the table give the channels per absorbed photon power for C$_{54}$H$_{18}$ in two clouds. The table
reads them at the grid points nearest each cloud's own $\psi$ (1900 and 10).

| Channel | Gas or molecule | Diffuse cloud, $\psi = 1.8\times10^3$ | Translucent cloud, $\psi = 12$ |
|---|---|---|---|
| photoelectric heating $\Gamma_{\rm pe}$ | gas gains | $3.9\times10^{-2}$ | $1.8\times10^{-2}$ |
| recombination cooling $\Lambda_{\rm rec}$ | gas loses | $1.8\times10^{-4}$ | $1.9\times10^{-4}$ |
| recombination deposit (IP $+\ E_k$) | molecule | 0.10 | 0.049 |
| charge transfer, deposited | molecule | $3.3\times10^{-4}$ | $8.4\times10^{-4}$ |
| mutual neutralisation | atom | $1.9\times10^{-3}$ | 0.14 |

The diffuse cloud has $G_0 = 1.7$, $n_{\rm H}$ = 50 cm$^{-3}$, $n_e = 8\times10^{-3}$ cm$^{-3}$, $T = 80$ K, C$^+$ and H$^+$ at
$7\times10^{-3}$ and $10^{-3}$ cm$^{-3}$. The translucent cloud has $G_0 = 0.1$, $n_{\rm H}$ = 500 cm$^{-3}$, $n_e = 0.07$ cm$^{-3}$, $T = 50$ K,
C$^+$ and Mg$^+$ at 0.07 and $10^{-3}$ cm$^{-3}$. Both have the Draine field. The recombination deposit is large
(5 to 10 % of the absorbed power) because each ionisation is undone by a capture that returns the ionisation energy to the molecule. The
cooling of the gas by the captured electrons is several hundred times smaller than the deposit. In the translucent
cloud, where ions are numerous, mutual neutralisation releases 160 times the charge-transfer energy, and none of it is
deposited in the PAH.

```{figure} ../../_static/pah_photophysics/04-charge-balance/energy_budget.png
:width: 100%
:alt: Powers of the charge balance relative to the absorbed photon power of C54H18 against psi, in a diffuse and a translucent cloud.

Photoelectric heating, recombination cooling, the recombination and charge-transfer deposits in the molecule, and the
mutual-neutralisation energy that is not deposited, per absorbed photon power of C$_{54}$H$_{18}$ against $\psi$. The ion densities scale with $n_e$, and the dotted lines mark
each cloud's own $\psi$.
```

`gas_rates` returns, per H nucleus and for given abundances of the molecules:

- the ion destruction rates `alpha_mn` and `alpha_ct` (mutual neutralisation on anions, ion-neutral reactions on neutrals;
  `alpha_ct_cations` in hot gas);
- `electron_source`, the electrons freed by photoionisation, photodetachment and associative detachment minus those captured,
  with `proton_source` and `carbon_ion_source` for the hot ions' emission, and `carbon_accretion`;
- the energies `gamma_pe` and `lambda_rec`, and `lambda_coll` in hot gas;
- the charge fractions `f` (the intact molecules'), `f_deh` (the dehydrogenated molecules', with associative detachment) and
  `f_mix`, their mixture weighted by the intact share, $f_{\rm mix} = p(N_{\rm H,0})\,f + [1 - p(N_{\rm H,0})]\,f_{\rm deh}$. The
  ion rates, `electron_source` (which includes the electrons of the dehydrogenated anions' associative detachment), `gamma_pe` and
  `lambda_rec` are evaluated on `f_mix`. It changes the heating of C$_{24}$H$_{12}$ near its
  transition by up to 4 % and the cooling by up to 0.6 %, and both by less than $10^{-4}$ for C$_{54}$H$_{18}$ and larger, so the figure and table above stand;
- `h2_source` and `h_sink`, the H$_2$ released and the net H taken up by the hydrogenation chain ({doc}`hydrogenation`).

The budgets close to round-off. The electrons freed, less those captured, equal the protons emitted less the charge the
ions take, to $2\times10^{-15}$ of the capture flux. The recombination deposit equals the number of captures times
IP $+ \langle E_k\rangle$, and the cooling equals the captures times $\langle E_k\rangle$, to $4\times10^{-16}$. In the translucent cloud
the infrared power rises by exactly the deposited charge-transfer energy, to 0.02 %. `gas_rates` is not available for the joint charge and hydrogenation
chain (`hydrogen_chain="joint"`).

## Parameters

| Parameter | Default | Options | Source and remarks |
|---|---|---|---|
| `Params.capture_model` | `"lab_cold"` | `"lab_pahs"`, `"bt94"`, `"lab_trend"`, `"wd01"` | cation sticking fitted to the four photo-ion points; `"lab_pahs"` fits every PAH point, `"bt94"` has $s = 1$, `"lab_trend"` a power law over all lab points (capped by `capture_cap`), `"wd01"` WD01's graphite sphere: all comparisons |
| `Params.capture_scale` | 1.0 | a number up to $1/0.82$ | ad hoc sensitivity factor on every capture, the neutral attachment included |
| `Params.capture_t_power` | 0.0 | e.g. 0.25 | ad hoc: cation capture times $(T/300\,{\rm K})^{-p}$; 0.25 gives $T^{-0.75}$, the mean of two benzene-type ions (Hamberg et al. 2011), no PAH measured. Clipped at $1/0.82$, with a warning |
| `Params.attachment_model` | `"size"` | `"ea"`, `"constant"` | $f$ logistic in $N_{\rm C}$; `"ea"` logistic in the EA (`attachment_ea_half`, `attachment_ea_width`) and `"constant"` ($f$ = `attachment_fraction`, default 1): comparisons |
| `Params.attachment_f_low`, `attachment_nc_half`, `attachment_nc_power` | 0.003, 50, 10 | any | logistic of $f$, set by the anchors of the table |
| `Params.sticking_neutral` | `"statistical"` | a number | `BaselineModel` only: a fixed $f\,s_e$ (ad hoc); the population raises |
| `Params.mn_efficiency` | 0.58 | any | mutual neutralisation, Shuman et al. (2014) |
| `Params.ion_neutral_efficiency` | 0.9 | any | charge transfer onto neutrals, Canosa et al. (1995) |
| `Params.associative_detachment` | `"dehydrogenated"` | `"all"` | PAH$^-$ + H on the dehydrogenated molecules' anions only, not the intact molecule's (Demarais et al. 2012); `"all"` applies it to every anion |
| `Params.metal_adducts` | `False` | `True` | Na$^+$, Mg$^+$, Fe$^+$, Si$^+$ binding below the charge-transfer threshold; unmeasured |
| `Params.recombination_heating` | `True` | `False` | each capture deposits IP $+\ \langle E_k\rangle$ in the molecule |
| `Params.recombination_dissociation` | `True` | `False` | those deposits also drive the loss of H and H$_2$; `False` leaves them as infrared emission only |
