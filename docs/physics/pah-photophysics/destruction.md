(pah-photophysics-destruction)=
# Carbon-skeleton loss and destruction

C₂H₂ loss, the bare carbon skeletons, the top charge a molecule can hold, Coulomb fission and proton emission, and the destruction rates.

## What destroys a PAH, and where

A PAH that has lost hydrogen is still the same carbon skeleton. It leaves the library only when the skeleton changes: it
loses carbon, folds into a cage, or breaks apart under its own charge. pahchem counts one **event** each time that
happens (the molecule is then another species, or none). The lifetime is 1/(events per second).

The channels, and what each one needs:

| Channel | Who | What it takes |
|---|---|---|
| C₂H₂ loss | cations and higher charges, $N_{\rm H} \ge 2$ | a hot molecule: it competes with H loss and IR emission ({doc}`hydrogenation`) |
| C, C₂, C₃ loss | the bare skeleton ($N_{\rm H} = 0$) | a hot bare skeleton; for $N_{\rm C} \ge 66$ it competes with folding |
| Folding into a cage | the bare skeleton, $N_{\rm C} \ge 66$ | the same |
| Proton emission | cations and higher charges holding H | the Coulomb push of the charge; the molecule stays in the library, one H lighter |
| Coulomb explosion, C⁺ emission | a molecule taken past its top charge | EUV, X-rays or hot gas ({doc}`photoionisation`) |
| Cosmic-ray and hot-gas passages | any | {doc}`energetic-particles` |

Photons of 13.6 eV or less do not take a molecule past its top charge, so in neutral gas only the first four rows act.
A photon heats the molecule, which loses H first (the cheapest channel), and carbon only once it is bare or, as a cation,
through C₂H₂. In EUV, X-ray or hot-gas environments the last two rows add to these.

```{figure} ../../_static/pah_photophysics/06-destruction/k_of_E.png
:width: 100%
:alt: Rates of every loss channel against internal energy for three cations (top) and three bare skeletons (bottom), with the rate of IR photon emission.

The rate $k(E)$ of every channel against the molecule's internal energy, with the rate of IR photon emission (black).
Top: the cations of C$_{22}$H$_{14}$ (an end ring), C$_{24}$H$_{12}$ and C$_{54}$H$_{18}$ (pericondensed): H, H$_2$,
C$_2$H$_2$ and H$^+$. Bottom: the bare skeletons of C$_{24}$, C$_{66}$ and C$_{96}$ (PAHdb's modes): C, C$_2$, C$_3$ and
the fold. The dotted grey line is the energy at which Montillaud et al. (2013) find carbon loss equal to IR cooling (15, 37
and 54 eV); the dashed red line is the same crossing here (15.4, 36.8 and 52.7 eV).
```

Every rate on this page is a microcanonical rate $k(E)$ at internal energy $E$. A channel $c$ wins with the probability
that $k_c$ beats the other channels and IR cooling during the cascade. The rates in the tables are the averages over the
energy distribution under the field, as for H loss ({doc}`hydrogenation`, {doc}`molecules-cascade`).

## C₂H₂ loss

### The rate

C₂H₂ loss uses the RRKM form of H loss,

$$
k_{\rm C_2H_2}(E) = \sigma\,\frac{N^\ddagger(E - E_0)}{h\,\rho(E)},
$$

with the C–C stretch near 1600 cm$^{-1}$ as the reaction coordinate: the transition state has the molecule's modes without
that stretch, and its five lowest modes are scaled to a given activation entropy $\Delta S$.

It acts on **cations and higher charges only**, and from $N_{\rm H} = 2$ upward ($N_{\rm H} = 1$ has none). No barrier is
measured or computed for a neutral or an anion; their hot relatives (benzene, naphthol, azulene) lose H instead.

### End rings

A PAH whose edge has a quartet of adjacent C–H (a catacondensed end ring) loses its first carbon as C₂H₂ from that ring.
The parameters are Ling & Lifshitz's (1998) anthracene cation, $E_0 = 4.50$ eV and $\Delta S = +12.8$ eu
(53.6 J K$^{-1}$ mol$^{-1}$), with a path degeneracy of $\tfrac12$ per end ring (they fit 1 for anthracene's two). Their
phenanthrene cation has 3.99 eV, which is 19 to 52 times faster at a fixed $E$ (2000 to 1500 K), and West et al. (2018)
fit 2.6 to 5.2 eV for four cations of 12 to 16 carbon atoms. The end-ring barrier is therefore known to a band of 4.0 to
4.5 eV, and only for cations of up to 16 carbon atoms. The model carries anthracene's barrier to every end ring, of any
size, and to dications: an **assumption**.

### The deep states

A molecule that has lost many H keeps its end ring, so its C₂H₂ loss belongs to the ring and not to the number of H. The
states $N_{\rm H} = 2 \ldots N_{\rm H,0}-4$ lie deeper than the ladder that the hydrogenation chain follows with its own
modes ({doc}`hydrogenation`). They lose C₂H₂ with the same $E_0$ on their own stripped modes, in tables of their own
(about a minute of computation per state, stored on disk). Explicit tables differ from the rate of the nearest
computed state by up to a factor 15, so the model uses them. The deposits these tables do not hold (the energy that an
electron capture leaves, for example) take the response of the same-parity $N_{\rm H,0}-2$ or $N_{\rm H,0}-3$ state, an
**assumption**.

### Pericondensed cations

A cation with no end ring (coronene and the larger compact PAHs) loses C₂H₂ only at high energy, and not before H. With
a barrier 2 to 3 eV above the H loss its rate is $10^{-8}$ to $10^{-4}$ of the H loss at 1500 to 3000 K. The evidence for
it is partial. Pyrene$^+$ loses C₂H₂ in collision-induced dissociation (West et al. 2018) and as a main backbone channel
in a storage ring (Wolf et al. 2016, $D = 6.3$ eV). Ekern et al. (1998) see H loss only from pyrene$^+$ to coronene$^+$,
Panchagnula et al. (2024) find that compact cations must dehydrogenate before they lose C₂ or C₂H₂ (dicoronylene goes to
the bare C₄₈$^+$ first, Hrodmarsson et al. 2023), and Omont & Bettinger (2025) report no direct C₂H₂ loss above about 50
carbon atoms. The model takes the computed barrier of the direct route, a transition state with a four-membered ring,
zero-point corrected (DFT, Trinquier et al. 2017b, Table 9):

| Charge | $E_0$ (eV) | Brackets |
|---|---|---|
| $+1$ | 7.86 (coronene$^+$) | 7.35 (pyrene$^+$); 6.3 (Wolf et al. 2016) |
| $\ge +2$ | 7.05 (coronene$^{2+}$) | 6.93 (pyrene$^{2+}$) |

with $\Delta S = 53.6$ J K$^{-1}$ mol$^{-1}$ (anthracene$^+$'s, a probable upper bound because the transition state is
tighter), a path degeneracy of 1, no dependence on size (two sizes are computed) and the same $E_0$ at every
$N_{\rm H} \ge 2$ (all assumptions). The channel (dashed in the first figure) crosses the IR rate at about 22 eV for
C₂₄H₁₂$^+$, against 11.6 eV for H loss. It matters for a molecule that has already lost its hydrogen, and for the large
compact molecules, whose lifetime it sets: C₉₆H₂₄ lives $4\times10^{14}$ yr at $G_0 = 10^4$.

A C₂H₂ loss removes 2 carbon atoms and counts as an event: C$_{N-2}$H$_{N_{\rm H}-2}$ is another molecule.

## Proton emission

A highly charged ion holding hydrogen can emit a proton. The molecule goes from charge $z$ to $z-1$ and loses one H: it
stays in the library, so it is not an event, and it is counted in the output "Hp". The barrier is the larger of two
terms:

$$
E_0^{\rm H^+} = \max(D, B),\qquad D = E_0^{\rm H} + {\rm IE(H)} - {\rm IP}(z-1\to z),\qquad
B = 6.30 - 2.88\,\frac{q}{\sqrt{N_{\rm C}}}\ {\rm eV}.
$$

$D$ is the dissociation energy into H$^+$ and the lighter ion: the H-loss barrier of the state, plus the ionisation
energy of H, less the ion's own ionisation potential. For coronene it is 11.0 and 7.7 eV at $q = 1$ and 2, against
11.4 and 8.0 eV in Holm et al.'s (2011) Table V. $B$ is the Coulomb barrier fitted to Holm et al.'s DFT. A barrier at or
below zero leaves the barrierless rate. The transition state is the H-loss one, an **assumption**: Holm et al. computed
barrier heights, not frequencies. Their C₂H₂$^+$ emission barrier (naphthalene only) is lower than the proton's, so
C₂H₂$^+$ emission may set the real limit.

```{figure} ../../_static/pah_photophysics/06-destruction/top_charge.png
:width: 100%
:alt: Left, the top charge against N_C with the thermodynamic limit, the proton-emission rule and the data; right, the proton-emission barrier against q over the square root of N_C with Holm et al.'s 23 points.

(a) The top charge of the model (blue dots: a step past it explodes the molecule; red: it emits an ion), the thermodynamic
limit $\lfloor 0.2\,N_{\rm C} \rfloor$, the proton-emission rule $2.19\sqrt{N_{\rm C}}$ (the upper end of the law's range),
Chabot et al.'s (2020) $4/60$ (a hot-ion boundary), Holm et al.'s (2011) stable ions, and C$_{60}$. (b) The barrier $B$
against $q/\sqrt{N_{\rm C}}$ with the 23 points read from Holm et al.'s Fig. 7 (rms 0.28 eV about the fit; residuals in
the inset), and the charge one above the top of C$_{24}$, C$_{54}$ and C$_{96}$.
```

The fit covers $N_{\rm C} \le 24$ and $q = 3$ to 10 only. Coronene sits 0.14 to 0.43 eV above it, and the fit reaches
$B = 0$ at $q = 10.7$ for coronene, where Holm et al. still compute 0.85 eV at $q = 10$. The model uses it up to
$N_{\rm C} = 400$ and $q = 40$. "Hp" is the proton flux of the whole chain: the tables' and the deposits' of every H-bearing
state (the deep states included) and those past an emission-limited top.

## The bare skeleton

A molecule that has lost all its H ($N_{\rm H} = 0$) has no cheap channel left. Its fate is set by IR emission, carbon
loss and, for large flakes, folding. The hydrogenation chain ({doc}`hydrogenation`) gives the share of the molecule that
is bare at each charge, $f(N_{\rm H} = 0)$, and a hot deposit can reach the bare skeleton directly.

### Infrared cooling

The bare skeleton's IR comes from **PAHdb's own bare skeleton** at each charge (DFT, B3LYP): 204 neutrals of 14 to 34
carbon atoms, and the skeletons of C₅₄, C₆₆ and C₉₆ (C₉₆ is PAHdb UIDs 708, 709 and 710 for charges 0, +1, +2). A molecule
without one takes its parent's modes with the C–H bands removed and their Einstein $A$ multiplied by a law in $N_{\rm C}$.
The law is the ratio of the thermal IR power at 800 K of PAHdb's bare skeletons to that of their parents stripped of H
(the C–C bands that carry a bare skeleton's emission are absent from the stripped parent). Two laws are fitted to PAHdb:

| Charge | Law | Pairs | rms about the law |
|---|---|---|---|
| $\le 0$ | $R = 64.3\,N_{\rm C}^{-0.571}$ | 175 | $\times 1.95$ |
| $\ge +1$ | $R = 0.0505\,N_{\rm C}^{0.921}$, $N_{\rm C}$ held to 24 to 96 | 18 ($z = +1$) | $\times 1.28$ |

PAHdb's bare cations radiate 2 to 25 times more than its bare neutrals, so the cations need a law of their own (the
neutral law on a cation parent would cool the cations 2 to 10 times too fast). The cation law is a fit to four skeletons
(C₂₄, C₅₄, C₆₆, C₉₆) of Bauschlicher & Ricca (2013), the source of PAHdb's intensities. BP86 gives 1.9 (cation) and 3.6
(dication) times less IR than B3LYP, which is the stated bracket. Leaving one skeleton out of the fit moves the carbon loss by
factors of 0.7 to 2.3. Dications take the cation law (C₉₆$^{2+}$ is within $\times 0.70$ to 1.18 of PAHdb's own).

```{figure} ../../_static/pah_photophysics/06-destruction/bare_ir.png
:width: 100%
:alt: Left, the IR power ratio of bare skeletons to their stripped parents against N_C with the two laws; right, the bare carbon loss of PAHdb's skeletons and of the stand-in against G0.

(a) The IR power at 800 K of PAHdb's bare skeletons relative to their parents stripped of H, for neutrals, cations and
dications, with the two laws. (b) The carbon loss of the bare C$_{24}$, C$_{54}$ and C$_{96}$ against $G_0$ (Kurucz 40 000 K
field cut at 13.6 eV, $n_{\rm H} = 10^4$ cm$^{-3}$): PAHdb's own skeleton (solid: neutral; dashed: cation) and the
stand-in the laws give (dotted).
```

Against PAHdb's own skeleton the stand-in's carbon loss is 1.4 to 2.8 times high for C₂₄ (the neutral law's scatter at
$N_{\rm C} = 24$) and 0.6 to 1.9 for C₅₄ and C₉₆, over $G_0 = 10^2$ to $10^5$.

### Carbon loss

The bare skeleton loses C, C₂ or C₃ with the graphite-sublimation parameters of Léger et al. (1989, their Table 2), in the
inverse-Laplace form that follows from their rate $k(U) = A\,\rho(U - B)/\rho(U)$:

| Channel | $A$ (s$^{-1}$) | $E_0$ (eV) |
|---|---|---|
| C | $6.2\times10^{15}$ | 7.37 |
| C₂ | $3.5\times10^{17}$ | 8.49 |
| C₃ | $1.5\times10^{18}$ | 7.97 |

$A$ is per molecule. With the Table 1 modes and exact state counting, the model reproduces Léger et al.'s Fig. 6: a bare
skeleton of 26 carbon atoms at 10 eV loses carbon at $2\times10^{-10}$ s$^{-1}$ (their $10^{-10}$ s$^{-1}$). Three
alternatives for the C₂ loss are options, not defaults. `c60_berne15` is Berné et al.'s (2015) standard for the C₆₀ cage
($2\times10^{20}$ s$^{-1}$, 11.1 eV). `c60_cage` is Matt et al.'s reanalysis as Berné et al. quote it
($5\times10^{19}$ s$^{-1}$, 10.0 eV), the faster of the two literature sets (148 times at 2000 K, 18 times at 3000 K).
`micelotta10b` is C₂H₂ loss of small cations with $E_0 = 4.6$ eV, raised to a $10^8$ yr lifetime for 50 carbon atoms
(Micelotta et al. 2010b); that energy is calibrated to the lifetime (their fit to appearance energies is 3.65 eV) and is
not a property of the bare skeleton.

### Folding

A bare flake of $N_{\rm C} \ge 66$ can fold into a cage. The rate is Berné et al.'s (2015) step (1), $A = 10^{15}$ s$^{-1}$ and
$E_a = 4.0$ eV in the same inverse-Laplace form, from molecular-dynamics simulations of C₉₆ and C₃₈₄ (Lebedeva et al. 2012).
A fold removes the PAH from the library but no carbon: one event, 0 carbon atoms.

The size limit is a choice. Berné et al. apply the rate to C₆₆ only, and the "between 60 and 66 carbon atoms" of their
abstract describes the precursors, not a folding limit. Zhen et al. (2014) see planar C₆₀H₂₀$^+$ fragment without forming a
cage, while C₆₆ and C₇₈ fold after losing C₂. The model puts the limit at 66. Like Berné et al., it lets the fold compete with
carbon loss from $N_{\rm H} = 0$; Zhen et al.'s order (C₂ loss first) is not followed. The limit decides whether the 213 library
molecules of 60 to 65 carbon atoms have a fold. In the Kurucz field cut at 13.6 eV it changes nothing at $G_0 \le 10^4$ and,
at $G_0 = 10^5$, changes their events by a median factor of 0.005 (and their carbon by a median of 1, up to 202).

### Recurrent fluorescence (opt-in)

An excited bare skeleton may radiate in the visible. `Params.bare_rf = True` adds one effective electronic level to the bare
skeleton ($\Delta E = 2$ eV, $k_F = 10^{7}$ s$^{-1}$) in Léger et al.'s (1988) form
$k_{\rm RF}(E) = k_F\,\rho(E - \Delta E)/\rho(E)$, which agrees with Berné et al.'s (2015) expression within about 10 % at
the crossing. It is an **ad hoc** stand-in: no bare flake's electronic levels are known, and the measured RF of C$_N^+$
(Iida et al. 2022, rates of $10^4$ s$^{-1}$) is for rings and chains, not flakes. With it, a bare C₂₄ loses 40 times less
carbon per 13.6 eV deposit, and the smallest bare skeleton to survive moves from 26 to 22 carbon atoms (Le Page et al.
2003: 18 to 20). It is off by default.

## The top charge and beyond

A PAH of $N_{\rm C}$ carbon atoms can hold a limited charge. The model uses the law that the grain bins share
(`pycalima.models.dust_charge.disruption`), so that the top has no jump at the molecule-grain seam:

$$
Z_{\rm top} = \min\!\big(\lfloor q_{\rm th} N_{\rm C} \rfloor,\ \lceil \min(x_{\rm f}, x_{\rm em}) \rceil - 1\big),\qquad
x_{\rm em}^2 = \Big(\frac{E_\infty a_{\rm em}^2}{e}\Big)^2 + c_{\rm em}^2 N_{\rm C}.
$$

The first term is the **thermodynamic** limit, $q_{\rm th} = 0.2$: Holm et al. (2011) find stable ions of $q = 2, 2, 2, 3, 4$
for $N_{\rm C} = 10, 12, 14, 16, 24$, which pins $q_{\rm th}$ to 0.200 to 0.208 (DFT). It binds up to $N_{\rm C} = 99$. The
second is **emission** of an ion: $c_{\rm em} = 1.81$ is fitted to C₆₀'s computed limit of 14 (Díaz-Tendero et al. 2005),
and the field term, $E_\infty = 3\times10^8$ V cm$^{-1}$, takes over for large grains. Emission binds for $N_{\rm C} \ge 100$:
C₁₁₀ 20, C₁₅₀ 24, C₂₁₆ 29, C₄₀₀ 40. The law gives C₆₀ a top of 12, the thermodynamic floor, against 14 computed and
C₆₀$^{12+}$ seen intact.

What a step past the top does depends on which limit binds.

- Past a thermodynamic (or fracture) top, the next ionisation is a **Coulomb explosion**: the molecule is destroyed, with
  all its $N_{\rm C}$ carbon atoms ("explosions").
- Past an emission-limited top the molecule emits one ion and returns to the top: a proton while it holds H, a C$^+$ once
  it is bare. The C$^+$ emission is "Cp". The molecule leaves the library one carbon smaller, so it is an event, and the
  ions are counted in "Cp_atoms" (one per charge carried past the top).

The top and the proton barrier have different anchors. One charge above its top the barrier $B$ is 3.4, 2.0 and 0.4 eV for
C₂₄, C₅₄ and C₉₆ (the dotted lines of the right panel above), so the law explodes states whose proton barrier is not yet
zero. Chabot et al.'s (2020) $4/60$ is a different criterion. They scale to every size the internal energy at which fission
and multifragmentation are equally likely (C₆₀, Fig. 7), and along their cosmic-ray internal energy (about 20 eV per
charge) it crosses at $Q/N_{\rm C} \approx 4/60$. It is a boundary for **hot** ions and not a limit for a cold molecule: it
gives C₂₄ a charge of 1.6, below Holm et al.'s $q = 4$.

The neutral-gas photon fields stop at 13.6 eV and do not reach the top. "explosions" and "Cp" appear in EUV, X-ray and
hot-gas environments.

## The outputs

`Population.destruction_rates(env)` returns, per molecule, the rates at which it leaves the library and their books. The
chain is quasi-static: these are slow leaks from its steady state.

| Key | What | Carbon atoms per event |
|---|---|---|
| "C", "C2", "C3" | the bare skeleton's carbon loss | 1, 2, 3 |
| "fold" | the bare skeleton folds into a cage | 0 |
| "C2H2" | C₂H₂ loss (end rings, deep states, pericondensed cations) | 2 |
| "explosions" | an ionisation past a thermodynamic or fracture top | $N_{\rm C}$ |
| "Cp" | a bare skeleton's C$^+$ emission past an emission-limited top | 1 per ion, in "Cp_atoms" |
| "knockout" | a carbon knocked out by a hot ion | 1 |
| "cr_beyond", "hot_beyond" | cosmic-ray and hot-gas passages that destroy the molecule | $N_{\rm C}$ |
| "Cp_atoms" | the C$^+$ ions "Cp" emits, one per charge past the top | not an event |
| **"events"** | the sum of the event keys above ("Cp_atoms" excluded): the rate of leaving the library | |
| **"carbon"** | the carbon atoms lost per second: each event times its carbon atoms | |

"Hp" (the proton emissions) comes from `loss_rates`, with "C2H2", and is not an event. "cr_beyond", "hot_beyond" and
"knockout" are described in {doc}`energetic-particles`.

The photon-driven part comes from tables of each channel's rate against $G_0$ on the molecule's own modes, interpolated in
$\ln G_0$ ({doc}`hydrogenation`). The deposits that the tables do not hold (electron captures, charge transfers) are
added with the bare skeleton's single-event yields. The tests check that "events" is the sum of its parts, that "carbon" is
the sum of each event times its carbon atoms, and that the keys are the set the grain solver reads. The opt-in
`hydrogen_chain = "joint"` returns the same keys over its $(Z, N_{\rm H})$ states.

**Where the numbers go.**

- *The solver and RAMSES.* `export_pah_tables` writes the carbon-loss rate of each parent (C₂₄H₁₂, C₅₄H₁₈, C₉₆H₂₄) on the
  $(G_0, n_{\rm H}, T, x_e)$ grid, $k = \sum_Z f(Z, N_{\rm H}=0)\,r_C(Z)/2$ in C₂ units. It uses PAHdb's bare skeleton of each
  charge and the fold from $N_{\rm C} = 66$, and the table header records the PAHdb UIDs.
- *`BaselineModel`*, the comparison model, gives the same carbon loss per charge (`carbon_loss_rates`). It matches the
  Population within 2 % when given the Population's ionisation potentials. With its own, the neutral runs 1.21 (C₂₄), 1.34
  (C₅₄) and 1.47 (C₉₆) times high.
- *`FragmentationChain`* (`impact.py`) is a separate path, kept for comparison. It counts a molecule destroyed when it has
  lost a third of its carbon (Micelotta et al. 2011) or multifragments, with a kinetic energy release of $kT$ per loss
  (Klots' evaporative ensemble gives about twice that, a 3 % effect on the carbon). Its "destruction" is a different
  definition from the events above, and the two should not be compared without it.

## Parameters

Labels: **measured**, **DFT** (a calculation), **model** (a published model), **assumption**, **ad hoc**.

| Parameter | Default | Label and remarks |
|---|---|---|
| `Params.c2h2_loss` | (4.50 eV, 53.6 J K$^{-1}$ mol$^{-1}$) | **measured** on cations of up to 16 carbon atoms (Ling & Lifshitz 1998; a band of 4.0 to 4.5 eV); carried to any end ring and to dications: **assumption**. Degeneracy $\tfrac12$ per end ring (fitted). `None`: no end-ring C₂H₂ |
| `Params.c2h2_peri` | (7.86, 7.05 eV, 53.6) | $E_0$ by charge: **DFT** (Trinquier et al. 2017b, coronene$^+$ and $^{2+}$); $\Delta S$ (anthracene$^+$'s, an upper bound), degeneracy 1, no size dependence and the same $E_0$ at every $N_{\rm H} \ge 2$: **assumptions**. `None`: off |
| deep-state C₂H₂ | own tables, $N_{\rm H} = 2 \ldots N_{\rm H,0}-4$ | the end-ring or pericondensed barrier kept at every $N_{\rm H}$: **assumption**; deposits outside the tables take the same-parity state's response |
| `Params.fission` | `True` | proton emission over $\max(D, B)$. $D$: a **model** (0.4 eV from Holm et al.). $B$: a fit to **DFT** (Holm et al. 2011; $N_{\rm C} \le 24$, $q \le 10$). Transition state of the H loss: **assumption** |
| `Params.disruption` | `disruption.PAH` | $q_{\rm th} = 0.2$ (**DFT**, Holm et al.); $c_{\rm em} = 1.81$ (a **DFT** limit of C₆₀, Díaz-Tendero et al. 2005); the field and fracture terms are the grain law's (a **model**) |
| `Params.carbon_loss` | `"leger89"` | C, C₂, C₃ from graphite sublimation (**model**, Léger et al. 1989 Table 2). Options `"c60_berne15"`, `"c60_cage"`, `"micelotta10b"` |
| fold | $10^{15}$ s$^{-1}$, 4.0 eV | **model** (Berné et al. 2015, from the molecular dynamics of Lebedeva et al. 2012, applied to C₆₆ only) |
| fold limit `BARE_FOLD_MIN_NC` | 66 | **assumption** (the literature has 60 to 66) |
| bare IR, $z \le 0$ | PAHdb's skeleton, else $64.3\,N_{\rm C}^{-0.571}$ | a fit to **DFT** (PAHdb v4.00, 175 pairs, rms $\times1.95$) |
| bare IR, $z \ge 1$ | PAHdb's skeleton, else $0.0505\,N_{\rm C}^{0.921}$ ($N_{\rm C}$ 24 to 96) | a fit to **DFT** (B3LYP, 18 pairs, rms $\times1.28$); BP86 gives 1.9 to 3.6 times less IR |
| `Params.bare_rf` | `False` | one level, $\Delta E = 2$ eV, $k_F = 10^{7}$ s$^{-1}$: **ad hoc** when on |

The open items of this page are on {doc}`open-questions`.

## Validation

The checks are tests of the code (tabulated rates reproduced, energy and carbon bookkeeping, sums of the outputs) and
comparisons with published sizes and lifetimes. The size benchmarks differ in their definitions (a bare skeleton or a
hydrogenated one, a lifetime or an insertion rate), so those comparisons are of order only.

```{figure} ../../_static/pah_photophysics/06-destruction/survival_size.png
:width: 80%
:alt: The survival size against G0 for lifetimes of 1e5 to 1e8 years, with the literature estimates marked.

The survival size against $G_0$: the smallest of the sampled pericondensed PAHs (C$_{24}$, C$_{32}$, C$_{40}$, C$_{48}$,
C$_{54}$, C$_{66}$, C$_{80}$) that lives longer than $10^7$ yr, with every larger one (the band is $10^5$ to $10^8$ yr),
in a Kurucz 40 000 K field cut at 13.6 eV, $n_{\rm H} = 10^4$ cm$^{-3}$, $n_e = 1$ cm$^{-3}$, $T = 500$ K. A step is bounded
by the sample's spacing, and 24 is the smallest molecule computed. The literature is marked and described in the text.
```

| Test | Result |
|---|---|
| Léger et al. (1989), Table 2 and Fig. 6 | reproduced: 26 carbon atoms at 10 eV, $2\times10^{-10}$ s$^{-1}$ against $10^{-10}$ |
| Montillaud et al. (2013), bare C₂₄, C₆₆, C₉₆ in NGC 7023 | carbon loss equals IR cooling at 15.4, 36.8 and 52.7 eV, against 15, 37 and 54 eV |
| Allain et al. (1996): PAHs of more than about 50 carbon atoms survive | survival size 32, 40, 48 and 66 at $G_0 = 10^2$, $10^3$, $10^4$ and $10^5$ (lifetime $10^7$ yr) |
| Le Page et al. (2003): the smallest stable bare skeleton has 18 to 20 carbon atoms; hydrogenated, 30 to 40 | the smallest bare skeleton below $3.5\times10^{-12}$ C s$^{-1}$ at $G_0 = 1$ is C₂₆ (C₂₂ with `bare_rf`). Every hydrogenated molecule of the sample survives at $G_0 \le 30$, so the survival size is at most 24 there (the two criteria differ) |
| Berné et al. (2015): C₆₆H₂₀ is stripped in days at $G_0 \approx 2\times10^5$ | **not reproduced**: C₆₆H₂₀ keeps 85 % of its hydrogen there, and a bare C₆₆ folds at $1.1\times10^{-5}$ s$^{-1}$. This follows the offset of the H-loss chain from Montillaud et al. (2013) and Andrews et al. (2016) ({doc}`hydrogenation`) |
| Rate against $G_0$ is monotonic | pericondensed molecules: yes. The end-ring molecules: not at high $G_0$. C₃₂H₁₈'s event rate falls by a factor 13 from $G_0 = 3\times10^3$ to $10^5$, because the molecule strips to a bare skeleton that is slower than the cation's C₂H₂ loss |

The critical sizes in the literature are spread: 40 to 60 carbon atoms (Allain et al. 1996; Montillaud et al. 2013; Murga et
al. 2022), 18 to 20 for the bare skeleton and 30 to 40 for the hydrogenated one (Le Page et al. 2003), and an abundant
20 to 50 (Andrews et al. 2015, which is not a size criterion). The model's survival size is 40 to 48 at $G_0 = 10^3$ to
$10^4$, within Allain et al.'s range, and smaller than 40 below $G_0 = 10^3$.

```{figure} ../../_static/pah_photophysics/06-destruction/lifetime.png
:width: 80%
:alt: Lifetime against G0 for two molecules with end rings and four pericondensed molecules.

The lifetime, 1/(events per second), against $G_0$ (same field) for C$_{22}$H$_{14}$ and C$_{32}$H$_{18}$ (end rings,
dashed) and C$_{24}$H$_{12}$, C$_{48}$H$_{18}$, C$_{54}$H$_{18}$ and C$_{66}$H$_{20}$ (pericondensed). Compact molecules of
48 or more carbon atoms live more than $10^{11}$ yr at $G_0 \le 10^3$; the end-ring molecules live days at $G_0 \ge 10^3$.
```

In short, the model reproduces the bare-skeleton thresholds of Léger et al. and Montillaud et al. and the size scale of
Allain et al., and gives a bare survival limit above Le Page et al.'s. It does not reproduce Berné et al.'s stripping of
C₆₆H₂₀ within days, which would need H loss at lower $G_0$ than the hydrogenation chain gives.

The open items are on {doc}`open-questions`.
