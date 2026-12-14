(pah-photophysics-photoionisation)=
# Photoionisation, photodetachment and photoelectrons

The photoionisation yields, the ionisation-potential ladder of each molecule, anion photodetachment, inner-shell (C 1s) ionisation and Auger decay, and the energy the photoelectrons carry away into the gas.

## What happens above the threshold

A PAH that absorbs a photon above its ionisation threshold either loses an electron or keeps all the energy as
heat; an anion does the same above its detachment threshold. The share that loses an electron is the yield
$Y(E)$. The electron then carries part of the excess energy $E - {\rm IP}$ into the gas, which is the
photoelectric heating, and the ion keeps the rest as internal energy, which the cascade
({doc}`molecules-cascade`) then follows. The absorption cross section $\sigma(E)$ comes from
{doc}`absorption`; the ionisation rate of a state is $\int \sigma\,Y\,F\,{\rm d}E$.

This page sets where the thresholds are (the *charge ladder*), what $Y(E)$ is for each charge, how the excess
energy is shared, how anions detach, and what happens to a carbon 1s absorption.

## Ionisation thresholds and the charge ladder

The thresholds are the ionisation potentials IP$(Z\to Z+1)$ of each charge, and the electron affinity (EA) for
the anion. They decide where the yield starts and how much energy each ionisation costs.

The starting values are PAHdb v4.00's B3LYP/6-31G* thresholds for each charge. These are too low, and by
different amounts for each step, so each step is shifted to the measured values:

| Step | Shift (eV) | Measured set | $n$ | Measured $-$ DFT, median (rms) | Measured $-$ model, median (rms) |
|---|---|---|---|---|---|
| EA | +0.37 | measured electron affinities (NIST) | 6 | +0.39 (0.47) | +0.02 (0.47) |
| IP$(0\to+1)$ | +0.60 | measured first ionisation potentials (NIST) | 25 | +0.59 (0.24) | $-0.01$ (0.24) |
| IP$(+1\to+2)$ | +0.33 | cation to dication appearance energies (Zhen et al. 2016, Wenzel et al. 2020) | 9 | +0.33 (0.16) | 0.00 (0.16) |
| IP$(+2\to+3)$ and above | +0.64 | dication to trication appearance energies (Wenzel et al. 2020, Zhen et al. 2016) | 4 values | +0.99 (0.35) | +0.35 (0.35) |

Comparisons are made molecule by molecule against PAHdb entries of the same formula; where a formula has several
isomers the one whose DFT first IP is nearest the compiled adiabatic value is taken, and the dibenzopyrene and C$_{36}$H$_{18}$
points, whose isomers are not identified, are compared with every isomer (9 comparisons for the 4 values of the last
row). The second step is calibrated on appearance energies, which lie between the adiabatic and the vertical
threshold, so its adiabatic shift is between +0.16 and +0.33 eV and the larger value is used. The third step is the
least certain: only ovalene is an unambiguous match (it is within 0.06 eV), and the isomer-resolved comparisons
scatter by about $\pm0.5$ eV. The measured third step is 0.2 to 0.6 eV larger than the second, while DFT ladders
have nearly constant steps ({doc}`open-questions`).

**Charges above the computed ones.** PAHdb computes charges up to $+1$ to $+3$ depending on the molecule. Beyond
them the ladder continues on the DFT step, as for a charged conductor where each charge adds the same $e^2/C$,

$$
{\rm IP}(Z+1\to Z+2) - {\rm IP}(Z\to Z+1) = a + \frac{b}{\sqrt{N_{\rm C}}},
\qquad (a, b) = (0.5785,\ 16.054)\ {\rm eV},
$$

a fit to the DFT steps of the library molecules (rms 0.16 eV; 3.86, 2.76 and 2.22 eV at $N_{\rm C}$ = 24, 54 and 96).
A molecule uses its own last computed DFT step when that is within 25 % of the fit, and the fit otherwise (for
molecules with no computed dication, and for odd-hydrogen radicals whose charge states PAHdb computed with mixed
methods). Each extended threshold then takes the calibration shift of its own step, +0.64 eV for every step from
$+2\to+3$ upward, which no measurement reaches. Ovalene's IP$(+2\to+3)$ comes out at 13.84 eV against the measured
13.9 eV. States above the highest computed charge take that charge's vibrational modes and UV cross section.

The ladder ends at the highest charge a cold molecule survives (`impact.coulomb_limit`: $0.2\,N_{\rm C}$ below about
100 carbon atoms, then an emission limit); see {doc}`destruction`. The option
`threshold_calibration="measured_v1"` keeps an alternative calibration (+0.64 eV on every step above the first,
the ladder continued on the calibrated step) for comparison.

```{figure} ../../_static/pah_photophysics/03-photoionisation/thresholds.png
:width: 80%
:alt: Ionisation thresholds of the first three steps against the number of carbon atoms, DFT and calibrated, with measured points.

The first three ionisation thresholds against $N_{\rm C}$: the median of the library at each size, DFT (dashed) and
calibrated (solid), with the measured values (open circles: first ionisation potentials, and appearance energies of
the second and third step).
```

## Ionisation yields

For each state the yield is a law of the photon energy that starts at the state's own threshold $T$, taken from the
ladder above.

**Neutrals and anions' valence electrons** follow Jochims et al. (1996), a linear rise from the threshold to unity
9.2 eV above it,

$$
Y(E) = \min\!\left[1,\ \frac{E - T}{9.2\ {\rm eV}}\right] \quad (E > T).
$$

It was measured on six neutrals of C$_6$ to C$_{18}$ between 5 and 25 eV; its extension to 50 carbon atoms or more is
the authors' conjecture, and pahchem uses it for every charge. It lies below the one measurement on a large molecule:
Verstraete et al.'s (1990) coronene yield is 0.625 at 11 eV, against 0.40 here.

**Cations** ($Z = +1$, ionising to the dication) follow Wenzel et al. (2020) where they apply, namely for
$N_{\rm C} \ge 32$ and IP$_2$ below 11.3 eV, and Jochims et al. otherwise:

| Energy | Yield |
|---|---|
| below IP$_2$ | 0 |
| IP$_2$ to 11.3 eV | rises linearly to the plateau 0.3 |
| 11.3 to 12.9 eV | 0.3 |
| 12.9 to 15 eV | rises linearly to $\beta$ |
| above 15 eV | $\beta = 0.59 + 8.1\times10^{-3}N_{\rm C}$ for $32 \le N_{\rm C} < 50$; 1 for $N_{\rm C} \ge 50$ |

The law was fitted to the trapped-cation yields of C$_{30}$H$_{14}^+$ to C$_{48}$H$_{20}^+$ up to 20 eV. Their
$\beta$ is a branching ratio (0.87 to 0.98 at 20 eV, 0.8 to 0.9 at 18 eV in Zhen et al. 2016), so it is an upper
bound on the yield, not a measured yield of 1. The paper applies it at the measured appearance energy; pahchem
applies it at the calibrated IP$_2$.

**Above 20 eV the default takes unit yield for every charge,** and a state whose threshold lies above 20 eV ionises
with unit yield from its threshold. Nothing is measured for $Z \ge +2$ at any energy, and nothing above 20 eV for
any cation, so this is an assumption, not a measurement. The highest state of the ladder follows the same rule,
and its ionisations leave the chain ({doc}`charge-balance`).

```{figure} ../../_static/pah_photophysics/03-photoionisation/yields.png
:width: 100%
:alt: Ionisation yield against photon energy for charges 0 to +10 of C54H18, with unit yield above 20 eV (left) and each law continued to its end (right).

The yield of C$_{54}$H$_{18}$ at six charges. Left: the default, with unit yield above 20 eV (or above the
threshold, for states whose threshold is higher). Right: the opt-in `yield_euv="continued"`, in which each law runs
to its own end. The dotted line is 13.6 eV. The cation ($Z = +1$) takes Wenzel et al.'s law, with its plateau at 0.3.
```

The opt-in `yield_euv="continued"` instead lets each law run to its own end: Jochims et al.'s ramp to unity at
$T + 9.2$ eV, Wenzel et al.'s $\beta$ above 15 eV, and for the highest state Jochims et al. from its threshold. It
is not the default for two reasons:

- Wenzel et al.'s $\beta$ is measured only to 20 eV. Held constant into the X-rays it leaves 1 to 15 % of the X-ray
  absorptions of a cation of 32 to 49 carbons without ionising, so that each such absorption deposits 300 to 500 eV
  as heat: a non-ionising share with no data behind it.
- For some library molecules the highest state's Jochims ramp starts below 13.6 eV, so that far-UV photons would
  push them out of the top of the chain.

Where "continued" matters, it matters at high charge: in a 40 000 K field cut at 100 eV the ionisation rates of the
highest charges are 0.2 to 0.4 times the default's, and in a power-law field 0.6 to 0.75 times; the mean charge in
the most extreme EUV case tested falls by 1 to 2 charges (C$_{54}$ from 6.9 to 5.7, C$_{216}$ from 12.7 to 10.9).

**Opt-ins.** These are comparisons and bounds, not defaults:

| Option | What it does | Basis |
|---|---|---|
| `yield_model="lepage"` | Le Page et al.'s law in Montillaud et al.'s eV form, $Y = 0.8\exp\{-b[c(E-d)]^4\}$ with $b = 0.00128$, $d = 14.89$ eV and $c = (d - {\rm IP}_{\rm cor})/(d - T)$ scaling the threshold to coronene's; fitted below 13.6 eV, and above it a ramp to unity at 20 eV | the form that fits Verstraete et al.'s coronene yields (0.15, 0.60, 0.80 at 8.9, 11, 13.6 eV, against 0.1, 0.625, 0.78 measured); Le Page et al.'s printed form (energies in $\mu{\rm m}^{-1}$, `photo.yield_lepage2001(form="lepage01")`) gives 0.40, 0.71, 0.80 |
| `yield_cation="jochims"` | Jochims et al.'s law for the cation too | comparison |
| `coulomb_escape="window"` | for $Z \ge +2$, caps the yield by the chance that the photoelectron escapes the Coulomb field of the ion: the electron's energy at infinity follows Weingartner & Draine's parabolic distribution; those left bound autoionise with probability $p(u) = 1/[1 + (u_c/u)^{1.5}]$ against relaxation into vibrations | $u_c = 0.357$, one calibration point (C$_{30}$H$_{14}^+$ at 0.83 at 15 eV); a bound, not validated |
| `coulomb_escape="y2"` | the same with no bound electron autoionising (Weingartner & Draine's escape fraction) | an extreme lower bound; excluded at $Z = +1$ by the measurements |
| `double_ionisation="knockout"` | removes two electrons in a share $P_2$ of the ionisations above ${\rm IP}(Z) + {\rm IP}(Z+1)$, from $Z \ge 0$ | next paragraph |

**Double ionisation.** Above ${\rm IP}(Z)+{\rm IP}(Z+1)$ a share of the ionisations removes two electrons. The
opt-in curve is

$$
P_2(x) = 0.25\,\frac{x^2}{x^2 + (22\ {\rm eV})^2}, \qquad x = E - {\rm IP}(Z) - {\rm IP}(Z+1),
$$

the same at every size and charge. It meets Hartman et al.'s (2013) coronene ratios to 0.01 for $x$ = 5 to 30 eV.
Those ratios are lower limits (the dications fragment before detection). It lies 1.04 to 1.6 times above
Baral et al.'s (2016) C$_{60}^+$ points at $x \ge 35$ eV, and below Kafle et al.'s (2008) C$_{60}$ above
$x \approx 26$ eV (0.5 times at 60 to 100 eV) and Hartman et al.'s pentacene limits (0.43 times at 10 eV): the
measurements disagree with each other, and none is above $+1$. Pyrene's ratio shows a resonance 10 eV above the
threshold (Wehlitz et al. 2019), so one saturating curve is a rough average.

```{figure} ../../_static/pah_photophysics/03-photoionisation/double_ionisation.png
:width: 70%
:alt: Measured double-to-total ionisation shares of coronene, pentacene, C60 and C60+ against excess energy, with the opt-in curve.

The measured share of double ionisation, double over single plus double, against the excess energy $x$ over the
double-ionisation threshold, and the opt-in curve. Open symbols are lower limits.
```

## Photoelectron energies

Of the excess energy $E - {\rm IP}$, the electron carries away a share $f$ and the ion keeps the rest as internal
energy, $E_{\rm int} = E - {\rm IP} - \langle E_k\rangle$. The share is measured on neutrals only.

**Below 13.6 eV** the share is constant,

$$
\langle E_k\rangle = f\,(E - {\rm IP}), \qquad f = 0.46 \quad (E \le 13.6\ {\rm eV}),
$$

Berné et al.'s (2022) mean of the photoelectron spectra of coronene (Bréchignac et al. 2014: every electron below
4.7 eV collected) over 7.3 to 10.5 eV, $0.46 \pm 0.06$. Coronene is the only measurement in the size range of the
library. The nine molecules of C$_{13}$ to C$_{20}$ measured by Hrodmarsson et al. (2025) give more, and the share
falls with excess energy, from 0.86 at 0.5 eV to 0.48 at 6 eV, with no size trend within C$_{13}$ to C$_{20}$.
Their paper warns that extrapolating to larger PAHs is not trivial (more electronic states should lower the share).

**From 13.6 to 21.9 eV** the share follows the same nine molecules, by linear interpolation between

| $E$ (eV) | 13.6 | 15 | 18 | 20 | 21.9 |
|---|---|---|---|---|---|
| $f$ | 0.46 | 0.49 | 0.56 | 0.58 | 0.58 |

(the measured means are 0.47 at 13.6 eV, and the node is set to 0.46 so the two parts join).

**Above 21.9 eV** the ion keeps the internal energy it has at 21.9 eV, the *hole energy* (about 6 eV for these
molecules, $0.42\,(21.9\ {\rm eV} - {\rm IP}_0)$), and the electron takes everything else,
$\langle E_k\rangle = E - {\rm IP} - E_{\rm int}$. This is the molecular limit (kinetic energy = photon energy
minus binding energy); no PAH photoelectron spectrum above 22 eV resolves the partition, so the rule is untested.
In every case the share is capped at 1.

**The neutral reference.** The shares were measured on neutrals, at photon energies. For a state of threshold
${\rm IP}(Z)$ the occupied levels all move by the same amount as the charge changes (to $\pm0.05$ eV across
the library's TD-LDA ladders), so its holes at a given excess energy are the neutral's. pahchem therefore reads the
share at the photon energy $E - [{\rm IP}(Z) - {\rm IP}(0)]$, where the neutral has the same excess. This is
`photoelectron_reference="neutral"`; `"photon"` reads the share at $E$ itself, the same for every charge.

**The Hrodmarsson curve.** The opt-in `photoelectron_partition="hrodmarsson25"` replaces the constant by the
nine-molecule mean as a function of the excess energy ($f$ = 0.86, 0.78, 0.74, 0.68, 0.65, 0.57, 0.53, 0.48 at
0.5, 1, 1.5, 2, 3, 4, 5, 6 eV), joined to the nodes above. It raises the heating of the gas below 13.6 eV by up to
1.8 times. A plain number (for instance 0.55, the paper's own linear law
$\langle E_k\rangle = 0.55\,(h\nu - 7.74\ {\rm eV})$) is also accepted. The partition does not reach the electron
collisions of the C 1s electrons, cosmic rays and hot gas ({doc}`energetic-particles`), which use 0.46.

```{figure} ../../_static/pah_photophysics/03-photoionisation/photoelectron_share.png
:width: 100%
:alt: Photoelectron share of the excess energy against photon energy and against excess energy, the default and the Hrodmarsson curve, with the nine measured molecules.

The photoelectron share of the excess energy, for a neutral of IP 7.3 eV: the default (red), the opt-in
Hrodmarsson curve (blue, dashed, with its nodes), the nine measured molecules of C$_{13}$ to C$_{20}$ (grey), and the
coronene value over its measured window (orange).
```

## Anion photodetachment

An anion can lose its extra electron in three ways, and the model sums them. This section gives the three parts and
what changes above 13.6 eV.

- **Prompt.** The extra electron leaves at once, with Weingartner & Draine's (2001) photodetachment cross section,

  $$
  \sigma_{\rm pdt}(E) = 1.2\times10^{-17}\,\frac{x}{(1 + x^2/3)^2}\ {\rm cm^2}, \qquad x = \frac{E - {\rm EA}}{3\ {\rm eV}},
  $$

  and takes $E - {\rm EA}$. The prompt share of the absorption is $y_p = \sigma_{\rm pdt}/\sigma_{\rm abs}$. The
  expression was fitted roughly to C$_6$F$_6^-$, not to a PAH: no absolute PAH-anion photodetachment cross section
  is measured. Because it is part of the absorption, the anion's $\sigma_{\rm abs}$ is at least $\sigma_{\rm pdt}$
  (the WD01 floor), which matters only for the smallest anions.
- **Valence.** Of the other absorptions a share $y_v$ removes a valence electron promptly, leaving the neutral
  excited. It is Jochims et al.'s law above the *valence threshold*, one Coulomb step below the neutral's,
  ${\rm IP}(0) - $ (DFT step), at least the EA (3.55, 3.75 and 3.88 eV for C$_{24}$H$_{12}^-$, C$_{54}$H$_{18}^-$ and
  C$_{96}$H$_{24}^-$), with the photoelectron share of the excess above.
- **Delayed.** Every other absorption converts to vibrational energy, and the hot anion autodetaches with the
  detailed-balance probability $P_{\rm det}(E)$ before infrared emission cools it below the EA. The electron takes
  the mean energy of the autodetachment spectrum, a few tenths of an eV.

The yield is

$$
Y = y_p + (1 - y_p)\,y_v + (1 - y_p)(1 - y_v)\,P_{\rm det},
$$

and the mean electron energy is the yield-weighted mean of the three. The default `detachment="valence"` includes
all three. The opt-in `"statistical"` has no valence part; without it a large anion, whose delayed detachment loses
to infrared emission, keeps its electron in the UV and is far too abundant in a diffuse cloud (C$_{96}$H$_{24}^-$ at
0.75 of the molecules, against 0.13 in Tielens' diffuse-cloud model). Two further options (`"jochims"`: Jochims
et al.'s law at the EA with every electron taking $E - {\rm EA}$; `"unity"`: unit yield above the EA) are
comparisons.

**Above 13.6 eV** the yield rises linearly to unity at 20 eV. Under `"valence"` the electrons take the
photoelectron share of the excess over the valence threshold, continuously through 13.6 eV (5.49 and 5.46 eV just
below and above for C$_{24}^-$). Under `"statistical"` the share already detached at 13.6 eV keeps its mean internal
energy there, $E_{\rm int}(13.6) = 13.6 - {\rm EA} - \langle E_k\rangle(13.6)$, so its electron takes
$E - {\rm EA} - E_{\rm int}(13.6)$; only the increase of the yield above 13.6 eV takes the photoemission energy.
This keeps the energy budget closed and $\langle E_k\rangle$ continuous (0.33 eV on both sides for C$_{24}^-$).

```{figure} ../../_static/pah_photophysics/03-photoionisation/anion_detachment.png
:width: 100%
:alt: Detachment yield and mean electron energy against photon energy for three anions, under valence and statistical detachment.

Photodetachment of C$_{24}$H$_{12}^-$, C$_{54}$H$_{18}^-$ and C$_{96}$H$_{24}^-$ under the default `valence` (solid)
and the opt-in `statistical` (dashed) detachment. Left: the yield. Right: the mean electron energy, drawn
where the yield exceeds 0.1. For C$_{24}^-$ and C$_{54}^-$ the two yields nearly coincide; for C$_{96}^-$ the valence channel makes the
difference.
```

**Below 1 eV.** Many anions have an EA below 1 eV (coronene 0.47, pyrene 0.41, anthracene 0.53 eV), so photons of
0.5 to 1 eV detach them. In the Draine field with old stars about 9 % of the photodetachment rate of
C$_{24}$H$_{12}^-$ comes from photons below 1 eV, and 53 % of that is prompt. The WD01 floor sets the absorption
cross section of C$_{24}^-$ at 0.58 to 2.43 eV (up to 2.9 times the library's) and adds 2.2 % to its rate;
from C$_{54}^-$ upward it changes nothing. Near threshold the detachment of a real PAH anion is dominated by
resonances (tetracene$^-$ shows sharp ones 0.37 and 0.47 eV above its 1.04 eV EA), which the smooth cross section
above does not have. No absolute photodetachment cross section of a PAH anion is measured, so this part is
unconstrained ({doc}`open-questions`).

## Inner-shell (C 1s) ionisation

Photons above 282 eV are absorbed by carbon 1s electrons. The hole then decays by Auger emission, so one absorption
removes up to three electrons. This section gives the branches and the energy each carries.

For a molecule of charge $Z$, the 1s electron needs

$$
E_K(Z) = 291.0\ {\rm eV} + {\rm IP}(Z) - {\rm IP}(0)
$$

to leave freely (291.0 eV is Verner et al.'s atomic C 1s ionisation energy; benzene's gas-phase value is
290.42 eV): the core level shifts with the charge as the valence ones do. The photon is absorbed with the
library's C 1s cross section, and the outcome depends on where it falls:

| Branch | Photon energy | Photoelectron | Auger decay |
|---|---|---|---|
| free | above $E_K(Z)$ | leaves with $E - E_K(Z)$ | one electron at $E_K - {\rm IP}(Z) - {\rm IP}(Z+1) - X$, or two sharing that less ${\rm IP}(Z+2)$ |
| window | within $D$ below $E_K(Z)$ | bound by the Coulomb field; escapes as the valence electrons do there (`coulomb_escape`, all escape by default) | as free, with the Auger electron paying for the bound electron's binding $E_K - E$ |
| stay | below the window ($1{\rm s}\to\pi^*$ resonances, from 282 eV) | stays bound, one charge fewer | one electron at $E - {\rm IP}(Z) - X$, or two sharing that less ${\rm IP}(Z+1)$ |

The window depth is $D = (Z+1)\,[{\rm IP}(Z+1) - {\rm IP}(Z)]$. The hole fluoresces instead of Auger decaying with
the probability $\omega_K$, and double Auger decays eject two electrons. Each electron collides with the molecule on
its way out and can ionise it further ({doc}`energetic-particles`). The product keeps the excitation $X$ and the
collisions' energy as internal energy.

| Constant | Value | Source |
|---|---|---|
| fluorescence yield $\omega_K$ | $2.8\times10^{-3}$ | Krause (1979), atomic C |
| double Auger share | 9 % (7 to 12 %) | C 1s hydrocarbons, Hult Roos et al. (2018): CH$_4$ 6.3, C$_2$H$_2$ 8.2, C$_2$H$_4$ 8.5, C$_2$H$_6$ 8.8 %; their rough fit gives 11 to 12 % for aromatic carbon |
| Auger excitation of the product $X$ | 17.3 eV | mean over benzene's Auger spectrum (Carniato et al. 2020, as averaged by Huo et al. 2023); no PAH Auger spectrum exists |
| photoionisation edge $E_K(0)$ | 291.0 eV | atomic (Verner et al.); the absorption edge of the cross section starts near 284 eV |

The energy budget of each branch closes: the electrons carry what the photon leaves after the product's
excitation, the fluorescence photon and the ionisation work of the charges removed, and the charges' work is priced
on the molecule's own ladder (also beyond its top). The closure holds to round-off (below $2\times10^{-16}$ of the
absorbed power for C$_{24}$, C$_{54}$ and C$_{96}$ at every charge, and to $10^{-12}$ with the collisions of the
outgoing electrons switched off, summed independently). The fluorescence branch (0.3 % of the decays) is given the same product
excitation $X$, an overestimate of 0.2 % of the K absorbed power.

```{figure} ../../_static/pah_photophysics/03-photoionisation/kshell.png
:width: 100%
:alt: Probability of each charge change per carbon 1s absorption of C54H18 at +3 against photon energy, and the electrons' energy against the energy the photon leaves for them.

Carbon 1s absorption of C$_{54}$H$_{18}$ at $Z = +3$ ($E_K = 299.4$ eV, window depth 11.2 eV, shaded). Left: the
probability of each charge change $\Delta z$ per absorption: in the window and above, the photoelectron and one Auger
electron (91 %) or two (9 %), so $\Delta z = 2$ or 3; below it one or two Auger electrons ($\Delta z = 1$ or 2).
Right: the mean energy of the photoelectron and Auger electrons per absorption, before they collide, and the energy
left for them (the two agree to $3\times10^{-14}$ eV).
```

## Where the absorbed energy goes

Every absorbed photon ends as electron kinetic energy (which heats the gas), ionisation work, or internal energy of
the molecule (which leaves as infrared emission or H loss). The table gives the split for C$_{54}$H$_{18}$ at four
charges in two fields: Draine's far-UV field, and a 40 000 K star cut at 100 eV. The rest of the energy, the
internal part, includes the photons that are absorbed without ionising.

| Field | $Z$ | Mean absorbed photon (eV) | Ionisations per absorption | Electrons | Ionisation work | Internal energy |
|---|---|---|---|---|---|---|
| Draine | 0 | 8.13 | 0.21 | 0.051 | 0.165 | 0.785 |
| Draine | +1 | 8.13 | 0.087 | 0.013 | 0.096 | 0.891 |
| Draine | +2 | 8.10 | 0.007 | 0.000 | 0.010 | 0.989 |
| Draine | +3 | 8.10 | 0.000 | 0.000 | 0.000 | 1.000 |
| 40 000 K star | 0 | 12.28 | 0.56 | 0.228 | 0.295 | 0.477 |
| 40 000 K star | +1 | 12.34 | 0.46 | 0.155 | 0.334 | 0.511 |
| 40 000 K star | +2 | 12.45 | 0.24 | 0.071 | 0.237 | 0.692 |
| 40 000 K star | +3 | 12.45 | 0.14 | 0.037 | 0.170 | 0.793 |

The last three columns are shares of the absorbed energy and sum to 1 to $2\times10^{-16}$ at every row; the
internal energy of each ionisation is the one the product's cascade starts from (`ionisation_heating`). The C 1s
absorptions close the same way (previous section). In a far-UV field most of the absorbed energy heats the
molecule, and the gas gets 5 % at most.

## Parameters

| Parameter | Default | Options | Source and remarks |
|---|---|---|---|
| `Params.threshold_calibration` | `"measured"` | `"measured_v1"`, `"none"` | per-step shifts of the table above; `"none"` keeps the DFT values |
| `Params.charge_ladder` | `"cold_limit"` | `"library"` | up to the cold-limit top charge; `"library"` stops at the highest computed charge |
| `Params.yield_model` | `"jochims"` | `"lepage"` | Jochims et al. (1996); Le Page et al. (2001) in Montillaud et al.'s (2013) eV form is a comparison |
| `Params.yield_cation` | `"wenzel"` | `"jochims"` | Wenzel et al. (2020) where $N_{\rm C} \ge 32$ and IP$_2 < 11.3$ eV |
| `Params.yield_euv` | `"unity20"` | `"continued"` | unit yield above max(20 eV, threshold): an assumption (ad hoc step) |
| `Params.coulomb_escape` | `"none"` | `"window"`, `"y2"` | for $Z \ge +2$ and C 1s photoelectrons; `"window"` has one calibration point |
| `Params.double_ionisation` | `"none"` | `"knockout"` | $P_2$ of the text, one curve for every size and charge (ad hoc form) |
| `Params.detachment` | `"valence"` | `"statistical"`, `"jochims"`, `"unity"` | anion photodetachment; prompt part from Weingartner & Draine (2001) |
| `Params.photoelectron_partition` | 0.46 | another number, or `"hrodmarsson25"` | Berné et al. (2022); the nodes above 13.6 eV are Hrodmarsson et al.'s (2025) |
| `Params.photoelectron_reference` | `"neutral"` | `"photon"` | where the measured shares are read for a charged state |
| `Params.ionisation_heating` | `True` | `False` | the product's internal energy $E - {\rm IP} - \langle E_k\rangle$ is followed down its cascade; `False` discards it |
| `Params.ionising_photons_heat` | `False` | `True` | puts that energy in the absorbing molecule's cascade instead, as the baseline model and Montillaud et al. (2013) do; not combined with `ionisation_heating` |
| `Params.kshell` | `"auger"` | `"single"` | C 1s absorption with Auger decay to 10 keV; `"single"` treats it as valence absorption, to 500 eV |
