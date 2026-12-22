(pah-photophysics-energetic-particles)=
# Cosmic rays, cosmic-ray-induced UV and hot gas

Passages of cosmic rays and thermal electrons and ions through a PAH, the energy they deposit, the charge steps they cause, and the cosmic-ray-induced UV field.

## What reaches a PAH besides starlight

Four things can give a PAH energy and charge without being a photon of the stellar field:

| Agent | Where it matters | Switch |
|---|---|---|
| Cosmic-ray nuclei and electrons (MeV to GeV) | everywhere, and alone in dark clouds | `cosmic_rays = True` (default), in cells with $\zeta_{\rm CR} > 0$ |
| The UV that cosmic rays make by exciting H₂ | dark clouds, where it is the only UV | added automatically with the cosmic rays |
| Thermal electrons | ionised gas at $10^4$ K and above | `hot_gas = True` (opt-in) |
| Thermal ions (H⁺, He⁺, C⁺, ...) | the same, and hot, shocked gas | `hot_gas = True` (opt-in) |

The cosmic-ray ionisation rate $\zeta_{\rm CR}$, and for hot gas the temperature, electron density and ion
abundances, are inputs of the environment. pahchem does not predict them.

A fast particle crosses a PAH far faster than any vibrational timescale, and may collide with it several times on
the way. Each passage leaves the molecule with a **charge step** (0, +1, +2, ...) and an **internal energy** $E^*$, which the
vibrational cascade then handles like the energy of an absorbed photon ({doc}`molecules-cascade`,
{doc}`hydrogenation`). The few passages that leave tens to hundreds of eV decide whether the carbon
skeleton survives.

**Not included.** The secondary electrons that the primary particles knock out of the gas (about 30 eV each) are
not followed, which leaves out about a factor 2 of the ionisation and the heat. The UV they excite in H₂ is
included, through the CR-UV field below.

## Energy transfer

The energy a fast charged particle gives to the molecule is the Bethe theory written over the molecule's own
optical oscillator strength $df/dW$, in a delta-oscillator model in the manner of Liljequist (1983). An oscillator
of energy $W$ takes part in two kinds of collision.

- **Distant collisions** (momentum transfer below the oscillator's). The passing charge acts as a pulse of virtual
  photons, and the molecule absorbs one of energy $W$. The cross section is

  $$
  \frac{d\sigma_d}{dW} = \frac{2\pi z^2 e^4}{m c^2 \beta^2}\,\frac{df/dW}{W}\,L_d(W),
  $$

  with $L_d = \ln(2 m c^2 \beta^2\gamma^2/W) - \beta^2$ for heavy particles and $L_d = \ln(W/Q_-)$ for electrons.
  The outcome is the one an absorbed photon of energy $W$ would have, so the photoionisation yields of
  {doc}`photoionisation` apply unchanged.
- **Close collisions**, in which the oscillator's electron recoils as if free with an energy $Q$ between $W$ and
  $Q_{\rm max}$ (with the Møller exchange form for electrons). The electron leaves, and the molecule keeps a hole.
  On a valence or continuum oscillator ($W$ below the carbon K edge) the hole is the same as a distant collision at
  that $W$ leaves, with the same photon partition between the ion and the escaping electron. Only for inner shells
  is the energy kept $W - {\rm IP}$.

Summed over oscillators the two give Bethe's stopping number $\ln(2mc^2\beta^2\gamma^2/I) - \beta^2$, with
$\ln I = \int f \ln W / \int f$. At low speed the theory is corrected to the measured stopping of polystyrene, an
aromatic CH polymer.

$df/dW$ is the molecule's UV cross section (the Octopus TD-DFT library, {doc}`absorption`) up to 130 eV, joined to
the Henke et al. (1993) photoabsorption of atomic C and H above it. It obeys the Thomas-Reiche-Kuhn sum rule,
$\int f\,dW = 6N_{\rm C} + N_{\rm H}$, to 0 to 3 % for $N_{\rm C}$ = 24 to 216. Bethe's mean excitation energy is then
$I$ = 61 to 63 eV for $N_{\rm C}$ = 24 to 96, 10 to 14 % below polystyrene's 68.7 eV. The model's stopping is therefore
about 4 % above NIST's at 1 MeV/u.

The molecule is a disc of radius $0.9\sqrt{N_{\rm C}}$ Å (Micelotta et al. 2011). The `sigma_scale` of the
absorption cross section does not reach the collisions.

```{figure} ../../_static/pah_photophysics/07-energetic-particles/stopping.png
:width: 100%
:alt: Stopping per electron against energy for protons and alphas on C24H12 (left) and electrons on C54H18 (right), from the Octopus and Li and Draine cross sections, with NIST polystyrene.

The stopping per electron of C$_{24}$H$_{12}$ for protons and alphas (left, against the energy per nucleon) and of
C$_{54}$H$_{18}$ for electrons (right), from the Octopus $df/dW$ (solid) and Li & Draine's (dashed), with NIST's
polystyrene (circles). Inset: the sum rule $\int f\,dW/(6N_{\rm C}+N_{\rm H})$ for $N_{\rm C}$ = 24, 54, 96.
```

## Electron-impact ionisation and the K shell

Ionisation by electrons below a few keV is the part of the model with the least data. The default is the dipole
model above. The alternative `electron_ionisation = "beb_hf"` scales the valence ionisations to the
binary-encounter Bethe (BEB; Kim & Rudd 1994) cross section on Hartree-Fock orbitals, from a size fit to eight
computed PAHs, and lets the rest excite.

```{figure} ../../_static/pah_photophysics/07-energetic-particles/beb.png
:width: 100%
:alt: Electron-impact ionisation cross section of four PAHs against electron energy, for the dipole model, its BEB-scaled form, and BEB with Hartree-Fock orbitals.

The cross section of ionisation (a charge step of +1 or +2) by electrons, for anthracene, pyrene, coronene and
circumcoronene: the dipole model (the default), its BEB-scaled form (`beb_hf`, opt-in), our BEB with Hartree-Fock
orbitals, and the published BEB peaks of Krishnadas et al. (2024; Hartree-Fock) and Appl. Sci. 15, 9562 (2025; better
orbitals).
```

No laboratory absolute cross section of any PAH exists, so the test is against theory. Our BEB peaks agree with
Krishnadas et al.'s (2024) to 1 to 2 % (anthracene 28.5 against 28.1 Å$^2$, pyrene 31.6 against 31.0). Hartree-Fock
BEB is 11 to 12 % below BEB on better orbitals, and the spread among theories is 10 to 20 %. The dipole model lies
1.16 to 1.54 times above our BEB between 30 eV and 5 keV, and more for larger PAHs. The nearest laboratory data do
not separate the two: on benzene, toluene and indene (Bull et al. 2014) both give 0.73 to 0.88 of the measurement at
100 to 285 eV, and both overshoot C$_{60}$ (Foltin et al. 1998) 2 to 3 times, as every additivity-type theory does.
The dipole model stays the default (see {doc}`open-questions`).

**The carbon K shell.** A collision above the carbon K onset (284.2 eV) can ionise a 1s electron. The vacancy
decays by Auger emission, and the step depends on where the 1s electron goes, as for photons
({doc}`photoionisation`; Huo et al. 2022). Above the 1s ionisation energy $E_{\rm K}(z)$ it leaves and the decay
gives dz = +2, with 17.3 eV left in the ion (Huo et al. 2023, from benzene). Below it, in the 1s to $\pi^*$
resonances, the electron stays, and the decay removes one charge, dz = +1.

## A passage

A passage at angle $\theta$ to the disc's normal crosses a projected area
$\sigma_g = \pi R^2\cos\theta + 2Rd\sin\theta$ and makes a Poisson number of collisions, with mean
$\nu = \sigma_{\rm tot}/\sigma_g$ (a uniform column across the projection). Passages from an isotropic intensity are
weighted over $\theta$. The $k$-th ionisation costs the ionisation potential of the state it starts from, so a
passage is a chain of collisions on a ladder of charges. The result is, per passage, the probability of each charge
step $\Delta z \le 15$ and of each $E^*$ on a grid of 1 eV up to 320 eV. The sums are exact to $10^{-12}$ and
conserve the passages.

A passage that ends beyond the grid (above 320 eV, or past $\Delta z = 15$) is a **beyond** passage. It is
counted as destroying the molecule. Slow, heavy nuclei dominate it: iron and its neighbours, with their $z^2$
scaling, give most of the cosmic-ray beyond passages.

```{figure} ../../_static/pah_photophysics/07-energetic-particles/estar.png
:width: 100%
:alt: Distribution of the internal energy left by a cosmic-ray passage on C24H12 and C54H18, for protons, electrons, C-O and Fe-Ni nuclei, with the thresholds of each routing.

The distribution of $E^*$ per passage, for cosmic-ray protons, electrons, C-O and Fe-Ni nuclei (Padovani et al.'s L
spectrum), on neutral C$_{24}$H$_{12}$ and C$_{54}$H$_{18}$. Vertical lines: the 320 eV top of the grid (the
default routing's only destruction threshold), Chabot et al.'s (2020) multifragmentation line (the `chabot20` routing; it exists for C$_{24}$H$_{12}$ at
$q = 2$ only, being infinite below $q/N_{\rm C} = 3/60$), and the band over which the hybrid's multifragmentation opens (from $E' = E^* -$ the hydrogen shell = 1.3 $N_{\rm C}$ to three times that, the `hybrid` routing; both opt-in).
```

What a molecule does with each $E^*$ is the cascade of {doc}`hydrogenation` and {doc}`destruction`. The
destruction of the molecule by a *large* $E^*$ is the question of the section "Destruction by passages" below.

## Cosmic rays

**Spectra.** Protons and electrons follow Padovani et al.'s (2018) interstellar fits
$j(E) = C E^a/(E+E_0)^b$ (their Table 1): the protons in a lower (L, the Voyager extrapolation) and an upper (H)
model, which differ by H's excess at low energy, and the electrons. The heavier nuclei use the Particle Data Group
(2022) abundances at 10.6 GeV per nucleon, relative to H at the same energy per nucleon, in eleven charge groups
(He to Fe-Ni), with the proton's shape per nucleon. They are scaled to add 0.51 of the protons' ionisation of H₂
(Padovani et al. 2009). A particle of charge $z$ loses $(z^*)^2$ times a proton's energy at a given speed.

**Attenuation.** Through a column $N$ of H₂ the spectra are attenuated in the continuous-slowing-down
approximation (Padovani et al. 2009), with the loss function of NIST's PSTAR, ASTAR and ESTAR for H₂ gas.
Pion production and secondary positrons are left out, which matters above $10^{24}$ cm$^{-2}$.

**The standard spectrum.** A cell is given $\zeta_{\rm CR}$, the primary ionisation rate per H, in RAMSES-RTZ's
convention $\zeta({\rm H_2}) = 2\zeta_{\rm H}$ (Glassgold & Langer 1974 find 2.3). The spectrum is the L spectrum plus
as much of the H excess as gives that rate, through a column of $10^{21}$ cm$^{-2}$, with the end member scaled
outside the two models' own rates. At that column L gives $\zeta({\rm H_2}) = 2.77\times10^{-17}$ s$^{-1}$ and H
$5.84\times10^{-16}$ s$^{-1}$, against $2.75\times10^{-17}$ and $5.84\times10^{-16}$ from the public CRISpy code.

The cosmic rays are on by default and act only in cells with $\zeta_{\rm CR} > 0$. A run at $\zeta_{\rm CR} = 0$ is
unchanged by the switch. When on, every charge state is live in those cells, since a passage can reach any of them.

## The cosmic-ray-induced UV field

The cosmic rays and their secondary electrons excite H₂, whose Lyman-Werner bands and H's Lyman $\alpha$ then
emit UV photons. Following Heays et al. (2017), the photon rate per H nucleus is
$R(\lambda) = \zeta({\rm H_2})\,x({\rm H_2})\,P(\lambda)$, with $x({\rm H_2}) = n({\rm H_2})/n_{\rm H}$ (0.5 by
default) and $P(\lambda)$ the photons per ionisation, 0.36 in all, digitised from their Fig. 32 (Gredel et al.
1989's spectrum). $P(\lambda)$ is per *total* ionisation, primaries and their secondaries: Gredel et al. (1989, p. 290,
eqs. 4-5) divide the excitations by 1.55 ionisations, the primary and 0.55 secondary ones (Padovani et al. 2024,
Appendix A, agree). pahchem's $\zeta({\rm H_2}) = 2\zeta_{\rm H}$ is the primary rate, so the source is multiplied
by $\zeta_{\rm tot}/\zeta_{\rm prim} = 1.75$, CRISpy's value at $10^{21}$ cm$^{-2}$: 0.63 photons per primary
ionisation, 1.75 times the field before this correction. RAMSES-RTZ's scaling by $2\zeta_{\rm H}(1+\phi_s)$ is the
same convention. The photons are absorbed close to where they are made, mostly by dust: a molecule sees the $4\pi$
flux $R/\sigma_{\rm abs}$, with $\sigma_{\rm abs}$ the absorption cross section per H of Draine's (2003) Milky Way
dust ($R_V$ = 3.1, absorption $C_{\rm ext}(1-{\rm albedo})$).

The field is added automatically to the star field of every cell with cosmic rays, or stands alone at $G_0 = 0$. It
does not carry the photons above 13.6 eV, H₂'s absorption of its own lines, or a dust-to-gas ratio other than the
one in the dust table.

Two sources are available, by name: `"heays17"` (the default) and `"crispy"`, CRISpy's escaping Lyman-Werner
lines (opt-in, already per primary ionisation), which gives 1.6 times the photons.

```{figure} ../../_static/pah_photophysics/07-energetic-particles/cr_uv.png
:width: 100%
:alt: Left, the CR-induced UV spectrum for two sources; middle, photoionisation rate of C24H12 and C54H18 against the cosmic-ray ionisation rate; right, the integrated photon flux of the two sources and of three published models.

The CR-induced UV field per $\zeta({\rm H_2}) = 10^{-17}$ s$^{-1}$ (left); the photoionisation rate of C$_{24}$H$_{12}$
and C$_{54}$H$_{18}$ in it against $\zeta_{\rm H}$ (middle); and the photon flux $\Phi$ of each source against Prasad &
Tarafdar (1983), Cecchi-Pestellini & Aiello (1992) and Padovani et al. (2024, per total ionisation), all at
$\zeta({\rm H_2}) = 10^{-17}$ s$^{-1}$ (right).
```

The flux $\Phi$ is about 8.5 times the value from Padovani et al.'s eq. 26 (3893 against 457 photons
cm$^{-2}$ s$^{-1}$), and the two may define the flux differently. $\zeta_{\rm tot}/\zeta_{\rm prim}$ itself is
1.75 to 1.94 in CRISpy at $10^{20}$ to $10^{22}$ cm$^{-2}$ (1.55 in Gredel et al.'s pure H₂).

**Compared with the direct passages.** At $\zeta_{\rm H}$ = $10^{-17}$ to $10^{-15}$ s$^{-1}$ the CR-UV field ionises
a neutral C$_{24}$H$_{12}$ or C$_{54}$H$_{18}$ about 120 to 260 times faster than the direct passages, and above
$\zeta_{\rm H} \approx 1.5\times10^{-16}$ s$^{-1}$ faster than the starlight of a dark cell ($G_0 = 10^{-3}$). The
direct passages matter for the charge steps beyond +1 and for the large $E^*$ that destroy the molecule.

```{figure} ../../_static/pah_photophysics/07-energetic-particles/cr_vs_zeta.png
:width: 100%
:alt: Ionisation rate, deposited energy and destruction events of C24H12 and C54H18 against the cosmic-ray ionisation rate, for direct passages, CR-UV and starlight.

Per neutral molecule against $\zeta_{\rm H}$: the ionisation rate (left) and the energy deposited (middle) by the
direct passages and by the CR-UV field, with the starlight of a dark ($G_0 = 10^{-3}$) and a diffuse ($G_0 = 1.7$)
cell. The energy of the photons is the absorbed power, which includes what the photoelectrons carry away, so it is an
upper bound on the internal energy and not like for like with the passages' $E^*$. Right: destruction events in the
dark cell, with and without the CR-UV field and at $\zeta = 0$.
```

## Hot gas (opt-in)

With `hot_gas = True` the thermal electrons and ions of the gas at $T$ pass through the PAH like cosmic rays do
(Maxwellian fluxes, the same collision theory). It is off by default.

- **Focusing.** The charge of the PAH focuses or repels the particle. The model uses Draine & Sutin's (1987)
  energy-resolved cross section, Coulomb plus image potential, for electrons and ions
  (`ds87_cross_section`). The electrons that stick are weighted by the probability that they stop in the molecule,
  which for charges $z \ge 2$ peaks at the impact energy of a neutral target plus the Coulomb energy $U$ (a modelling
  rule: no measurement of the stopping of a PAH exists).
- **Ions.** An ion crossing the disc gives energy to the valence electrons by friction, with Gerrits et al.'s (2020)
  tabulated friction (Z = 1 to 30; after Puska & Nieminen 1983, linear in the speed below about 1 a.u.), and
  to the atoms by elastic collisions. The ions' effect on the charge is the charge transfer to cations,
  `chemistry.ion_cation_transfer`.
- **Knock-out.** A C or H atom is knocked out when an elastic collision gives it more than $T_0$ (Ziegler,
  Biersack & Littmark exponents; Micelotta et al. 2010a). The default $T_0$ = 23.3 eV is Stockett et al.'s (2015)
  semi-empirical displacement energy: the energy their molecular dynamics transfer to the PAH cation at the measured
  knock-out threshold of He + PAH$^+$ collisions (the dynamics alone give 27.0 eV). Micelotta et al. (2010a) use 7.5 eV (4.5 to 15 eV) for carbon, selected by `knockout_t0 =
  "micelotta10"`, which gives about $10^3$ times more knock-outs at $3\times10^4$ K and 21 times at $10^5$ K. The
  value for H (9 eV, after Chen et al. 2014 and Postma et al. 2014) is not checked here.

```{figure} ../../_static/pah_photophysics/07-energetic-particles/hot_gas.png
:width: 100%
:alt: Mean charge, carbon-loss lifetime and the ratio to Micelotta et al. 2010b of PAHs of about 50 and 100 carbon atoms in hot gas against temperature.

PAHs of about 50 and 100 carbon atoms (C$_{54}$H$_{18}$ and C$_{96}$H$_{24}$) in hot gas ($n_{\rm H} = n_e = 1$ cm$^{-3}$, H$^+$, He$^+$ and C$^+$ ions, $G_0 = 1$)
against $T$: the mean charge (left), the lifetime $N_{\rm C}$/carbon and 1/events against Micelotta et al.'s
(2010b) fits of electrons plus ions (middle, dotted), and the carbon loss relative to theirs (right). The default
routing is used.
```

**A known property.** In ionised gas at $3\times10^4$ to $10^5$ K the population strips PAHs of their hydrogen. The bare
skeleton then decays by C$_3$ loss for $N_{\rm C} < 66$ and by folding above. This gives C$_{54}$H$_{18}$ about 600
times Micelotta et al.'s (2010b) carbon loss at $3\times10^4$ K, and 4 times at $10^5$ K. The excess is
collisional, not photonic: it stays at 589 times with no radiation field. At $3\times10^4$ K Micelotta et al.'s
threshold-based rate is cut off, while the population's low-energy collisions are not. Which collision channel
dominates has not been broken down. Larger PAHs go the other way with the default routing: for C$_{96}$H$_{24}$
the carbon loss is 0.005 to 0.1 of theirs at $3\times10^4$ to $10^6$ K, and for C$_{216}$H$_{36}$ 0.001 to 0.05, an
underestimate for the reasons in the next section. From about $10^6$ K both lie above theirs again: C$_{54}$H$_{18}$
3 to 19 times, and C$_{96}$H$_{24}$ 12 to 80 times from $3\times10^6$ K. Their mean charges are then at the top
(about 10 and 19), so the excess is probably Coulomb explosions, which Micelotta et al. do not count; this has not
been broken down. Micelotta et al.'s Table 3 lifetimes for C$_{216}$H$_{36}$ in M82,
M17, N132D and the Orion shocked gas (162, 8.2, 0.3 and $1.3\times10^{7}$ yr) are reproduced to 0.7 to 1.4 times
(184, 7.5, 0.22 and $1.9\times10^7$ yr).

For this reason hot gas stays opt-in for this topic.

## Destruction by passages

**One definition.** A molecule is destroyed when it leaves the library: it loses carbon, folds, or explodes. The
passages follow the definition of {doc}`destruction`, with carbon atoms lost per second as the book. Micelotta et al.'s
destruction criteria (a third of the carbon in the cosmic-ray paper, two thirds in the hot-gas paper) are different
definitions: they are only converted for comparison (a factor $N_{\rm C}/3$ and $2/3$).

**Routing.** Everything a passage leaves beyond the 320 eV grid or 15 charges is destroyed, with $N_{\rm C}$ carbon
atoms. What happens to the large deposits *inside* the grid, from about 30 eV to 320 eV, is a choice:
`Params.passage_multifragmentation`.

| Routing | What it does | Status |
|---|---|---|
| `"grid_top"` (default) | nothing inside the grid is destroyed: the deposit goes to the cascade, which loses one H, one H₂ or, in a cation, one C₂H₂ | underestimates destruction above about 50 eV |
| `"fragmentation_chain"` | a product above 30 eV is destroyed with the probability and carbon of a loss chain (Micelotta et al.'s H, H₂ and C₂ at 4.6 eV) | a comparison path |
| `"chabot20"` | every product above Chabot et al.'s (2020) multifragmentation line, C$_{60}$'s scaled by $N_{\rm C}$ and charge (none below $q/N_{\rm C} = 3/60$), is destroyed, with $N_{\rm C}$ carbon | a comparison path |
| `"hybrid"` | the molecule's own chain, then multifragmentation | under study |

**The default is under study**, and so is the routing. The default undercounts: a 300 eV coronene loses one H₂, not
the dozens of atoms that C$_{60}$ and PAH collision experiments suggest above about 50 eV. But neither alternative
is validated. No setting of the C₂H₂ barrier of the hybrid reproduces Huo et al.'s (2022) coronene$^{2+}$ band at both
20 and 40 eV, and a DFT study of the C₂H₂ route of the coronene cations is running. The routing default is meant to
follow it.

**The hybrid.** For a product of charge $q$, the chain is the molecule's own: H and H₂ loss, C₂H₂ loss by structure
and charge, proton emission, and for the bare skeleton Léger et al.'s (1989) C, C₂ and C₃ loss and the fold
({doc}`hydrogenation`, {doc}`destruction`). A fold counts as destruction with no carbon lost. Multifragmentation
follows: large PAHs lose their hydrogen first (Zhen et al. 2014), and the bare skeleton then breaks at 1.3 eV per
carbon atom (Chabot et al. 2020, Fig. 7), the onset of C$_{60}^+$ (80 eV; Campbell et al. 1996). The onset falls with
charge, which the switch does not follow: for C$_{60}^{4+}$ and C$_{60}^{5+}$ Martin et al. (2008) measure 40 eV,
0.67 eV per atom. Below the switch, at 40 eV, Simon et al.'s (2017) DFTB dynamics have coronene$^+$ lose C$_2$H$_2$
mostly from the intact parent, not after its hydrogen. With $E' = E^*$ less the energy of the chain's H shell
(4.41 eV and 1 eV of kinetic energy per H), a weight

$$
w = \mathrm{clip}\!\left[\frac{\ln\big(E'/1.3N_{\rm C}\big)}{\ln 3},\,0,\,1\right]
$$

goes from 0 at $E' = 1.3N_{\rm C}$ eV to 1 at three times that (C$_{60}$'s transition is spread over a factor 3, 80 to
240 eV). The probability of destruction and the carbon lost are then

$$
P = P_{\rm chain} + w(1 - P_{\rm chain}),\qquad C = C_{\rm chain} + w\max(0,\ C_{12} - C_{\rm chain}),
$$

with $C_{12}$ from Chabot et al.'s (2020) eqs. 12 to 15: $N_f = (E'/E_{\rm bond})\tfrac56(1 - q/N_{\rm C})$
fragments, $E_{\rm bond}$ = 7.4 eV (Chabot et al.'s C$_{60}$ value; in their fits 10 eV suits C$_{60}$ at 250 eV, and 5 to
6 eV coronene), half of them C₂
and half sharing the rest, and the carbon lost the carbon outside the largest fragment. The first event the
population books itself on a product it keeps is subtracted, so that nothing is counted twice, and products past the
top charge are left to the explosion and emission routing of {doc}`destruction`. The ramp opens near
$1.3N_{\rm C} + 5.4N_{\rm H}$ eV: 96 eV for C$_{24}$H$_{12}$, 168 eV for C$_{54}$H$_{18}$ and 255 eV for
C$_{96}$H$_{24}$. This is an extrapolation: no PAH of 40 or more carbon atoms has data above about 40 eV.

The hybrid has an optional C₂H₂$^+$ **charge-separation** channel (`passage_charge_separation`, off by default) for
products at $q \ge 2$. Its barrier is the larger of Huo et al.'s (2022) coronene dissociation-energy law,
$13.4 - 3.2q\sqrt{24/N_{\rm C}}$ eV (7.0 and 3.8 eV at $q$ = 2 and 3), and the barrier law of proton emission,
$6.30 - 2.88\,q/\sqrt{N_{\rm C}}$ eV (our fit to Holm et al.'s (2011) B3LYP barriers for five PAHs at $q$ = 3 to 10),
which vanishes near $q = 2.2\sqrt{N_{\rm C}}$, just above the top charge. Coronene then has 7.0, 4.5 and 4.0 eV at $q$ = 2, 3 and 4. Huo et al.'s law alone is a lower bound on a
barrier (dissociation energy of the products minus the parent), and it reached zero far below the top charge for
large PAHs. The form is of low confidence, and beyond 24 carbon atoms and $q > 5$ it is a guess: Holm et al.'s one computed
C$_2$H$_2^+$ barrier, for naphthalene, lies below the proton law from $q$ = 4 (by 2.4 eV at $q$ = 5). With the channel on,
the hot-gas carbon loss of $N_{\rm C} \ge 100$ is 4 to 11 times Micelotta et al.'s at $10^6$ K.

```{figure} ../../_static/pah_photophysics/07-energetic-particles/routing.png
:width: 100%
:alt: Probability of destruction and carbon atoms lost against the internal energy for C24H12 and C96H24 dications, for five routings.

The probability that a product of charge $+2$ is destroyed (top) and the carbon atoms it loses (bottom), against
$E^*$, for C$_{24}$H$_{12}$ (left) and C$_{96}$H$_{24}$ (right), under each routing. For `grid_top` the line is what
the population books itself, the first event of the product (C₂H₂ loss, 2 C), since it routes nothing inside the grid. The
shaded band is where the hybrid's multifragmentation opens, and the vertical line is the 320 eV grid top. For these
dications the charge-separation channel does not change the hybrid, and Chabot et al.'s line does not reach
$q = 2$ on C$_{96}$H$_{24}$ (it is infinite below $q/N_{\rm C} = 3/60$). C$_{96}$H$_{24}$ is destroyed from about
110 eV by folding with no carbon lost, and loses carbon only above about 170 eV.
```

**Effect on the rates.** In a dark cell at $\zeta_{\rm H} = 10^{-16}$ s$^{-1}$ the hybrid's cosmic-ray destruction events
are 1.5 times (C$_{24}$H$_{12}$) and 3.3 times (C$_{54}$H$_{18}$) the default's, and the carbon lost 1.3 and 2.1 times.
With charge separation on, events are 2.8 and 7.2 times and carbon 1.5 and 2.8 times. These ranges show how much the
routing matters. They are not validated numbers.

**The carbon book.** Each routed product loses the carbon of its routing. A passage beyond the grid loses
$N_{\rm C}$, an upper bound: a loss chain run on the beyond passages loses on average more than $N_{\rm C}/2$
(106 to 138 carbon atoms for $N_{\rm C}$ = 24 to 96). For molecules whose charge is limited by emission, the
passages that take a product past the top follow the C$^+$-emission book of {doc}`destruction`.

## Parameters

Labels: **measured**, **DFT** (a calculation), **model** (a published model), **assumption**, **ad hoc**.

| Parameter | Default | Label and remarks |
|---|---|---|
| `Params.cosmic_rays` | `True` | acts only where $\zeta_{\rm CR} > 0$; the CR-UV field is added with it |
| spectra | Padovani et al. (2018) L and H blend, PDG (2022) nuclei, primary electrons | **model** (sourced inputs); $\zeta({\rm H_2}) = 2\zeta_{\rm H}$ is RTZ's convention |
| nuclei | add 0.51 of the protons' ionisation | **model** (Padovani et al. 2009). The PDG abundances at one energy per nucleon carried to every energy: **assumption** |
| secondary electrons | not included | omits a factor 2 of the ionisation and heat |
| $df/dW$ | Octopus library to 130 eV, Henke et al. (1993) above | **DFT** and **measured** (photoabsorption) |
| close-collision hole | the photon's $W$ for valence, $W - {\rm IP}$ for inner shells | **assumption** (a binary-encounter split is not implemented) |
| `photoelectron_partition` | 0.46 (collisions and photons alike) | **measured** on coronene |
| `Params.electron_ionisation` | `"model"` (dipole); `"beb_hf"` opt-in | 1.16 to 1.54 times BEB(HF); no laboratory PAH data |
| K-shell collisions | dz = +1 below $E_{\rm K}(z)$, +2 above; 17.3 eV Auger excitation | **measured** (Huo et al. 2022) and **DFT** (benzene) |
| `field_cr_uv` source | `"heays17"`; `"crispy"` opt-in | **model**; per total ionisation (Gredel et al. 1989), times $\zeta_{\rm tot}/\zeta_{\rm prim} = 1.75$ (CRISpy) |
| `cr_uv_x_h2` | 0.5 | the maximum of $n({\rm H_2})/n_{\rm H}$ |
| `Params.hot_gas` | `False` | opt-in |
| focusing | Draine & Sutin (1987) | **model** |
| `Params.knockout_t0` | `"stockett15"` (C 23.3 eV) | semi-empirical displacement (**measured** threshold, **model** energy transfer); `"micelotta10"` 7.5 eV opt-in; H 9 eV not checked |
| `Params.passage_multifragmentation` | `"grid_top"` | the routing is under study; opt-ins `"fragmentation_chain"`, `"chabot20"`, `"hybrid"` |
| hybrid switch | 1.3 eV per C of $E'$, window 3, $E_{\rm bond}$ = 7.4 eV | **model** (C$_{60}$) extrapolated: **assumption** |
| `Params.passage_charge_separation` | `False` | opt-in; barrier max(Huo et al., Holm et al.): **DFT**, **assumption** beyond coronene |

The open items of this page are on {doc}`open-questions`.

## Validation

| Test | Result |
|---|---|
| Stopping against NIST (G1) | protons, alphas and electrons within 7 % of polystyrene from $3\times10^5$ eV/u; about 4 % high at 1 MeV/u (a consequence of $I$ = 61 to 63 eV) |
| Sum rule | 0 to 3 % of $6N_{\rm C}+N_{\rm H}$ for $N_{\rm C}$ = 24 to 216 |
| Padovani et al. (2018) spectra | Table 1 and PDG Table 30.1 reproduced; $\zeta({\rm H_2})$ at $10^{21}$ cm$^{-2}$ within 1 % of CRISpy |
| Electron-impact ionisation | against BEB(HF): 1 to 2 % on the published peaks for BEB itself; the dipole model 1.16 to 1.54 times high |
| Heays et al. (2017) | 0.36 photons per ionisation and the 15 % in Lyman $\alpha$ reproduced (13.5 % digitised); the table of the dust's absorption agrees to $10^{-4}$ |
| Micelotta et al. (2010b), Table 3 for C$_{216}$H$_{36}$ | 0.7 to 1.4 times, at the default routing and the hybrid without charge separation |
| Micelotta et al. (2011), Chabot et al. (2020) | cosmic-ray lifetimes are not reproduced in a comparable definition: the criteria differ (a third of the carbon, charge, events), and the routing is under study |
| Hot-gas carbon loss, $N_{\rm C} \ge 50$ | not reproduced: C$_{54}$H$_{18}$ about 600 times Micelotta et al. (2010b) at $3\times10^4$ K |

The tests of the code check that passages are conserved ($10^{-16}$), that the cached tables depend on every
constant they read, that the destruction keys are the set the grain solver reads, that the cosmic rays at
$\zeta_{\rm CR} = 0$ change nothing, and that the books of heat and electrons do not depend on the routing.

The open items are on {doc}`open-questions`.
