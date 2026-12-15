(pah-photophysics-hydrogenation)=
# Hydrogenation and H/H₂ loss

The unimolecular loss of H and H₂, the addition of H from the gas, and the hydrogenation distribution of each molecule.

## What sets a PAH's hydrogenation

A PAH that absorbs a UV photon keeps the energy as vibrations. Before it cools by IR emission it can lose an H atom
or an H₂ molecule, and H atoms from the gas can add back. The balance of the two gives, for each molecule, a
distribution $f(N_{\rm H})$ over its number of hydrogen atoms. That distribution decides which IR bands the molecule
emits (a molecule that has lost H has fewer C-H bands), how much H₂ it releases, and how much atomic H it takes from the
gas.

The default model follows one chain per molecule, $N_{\rm H} = 0 \ldots N_{\rm H,0}$, where $N_{\rm H,0}$ is the intact
molecule's count. It has no super-hydrogenated states (see the end of this page). Charge and hydrogenation are treated as
independent: every rate of the chain is averaged over the charge distribution ({doc}`charge-balance`). The conditions
($G_0$, $n({\rm H})$, $T$, $n_e$) are inputs.

## Unimolecular H and H₂ loss

This section gives the rate at which a hot molecule loses H or H₂, the parameters, and how the loss competes with IR
cooling.

### The rate

pahchem uses RRKM theory. A molecule with vibrational energy $E$ loses an H atom (or an H₂ molecule) at the rate

$$
k(E) = \sigma\,\frac{N^\ddagger(E - E_0)}{h\,\rho(E)},
$$

where $\rho(E)$ is the molecule's density of states and $N^\ddagger$ the number of states of the transition state above
the barrier $E_0$ ({doc}`molecules-cascade`). The transition state is the molecule's own modes with the C-H stretch
removed and the five lowest remaining modes scaled by one factor, chosen so that the activation entropy
$\Delta S = S^\ddagger - S$ at 1000 K has a given value. This is the convention of the iPEPICO fits of
West et al. (2018), whose pairs $(E_0, \Delta S)$ are used. The degeneracy $\sigma$ counts the equivalent paths.

Which H is lost depends on how many have gone already. The first H comes off an aromatic C-H bond of a closed-shell
molecule. The second leaves a radical, whose $\pi$ system is open, and costs about 1.3 eV less. The model therefore has
two H-loss channels, chosen by the parity of the number of H lost, and one H₂ channel:

| Channel | Used for | $E_0$ (eV) | $\Delta S$ (J K$^{-1}$ mol$^{-1}$) | $\sigma$ | Source |
|---|---|---|---|---|---|
| `h_even` | first H (an even number lost so far) | 4.41 | 12 | $N_{\rm H}$ | West et al. (2018), coronene$^+$: $\pm$ 0.83 eV, $\pm$ 44 |
| `h_odd` | the radical's H (an odd number lost) | 3.16 | 10 | 1 | $E_0$: West et al.'s average of the second-H losses of sp$^2$ PAHs, with earlier data; $\Delta S$ chosen as the mean of the eight second-H fits of their Table 1 (10.6, scatter 28) |
| `h2` | direct H₂ loss, even number lost, more than the solo H | 4.58 | 40 | 2 | West et al. (2018), perylene$^+$: $\pm$ 1.3 eV, $\pm$ 69 |

A parent with an odd $N_{\rm H,0}$ is a $\pi$ radical already, so its first loss takes the first-H channel and the parity is
counted from the parent. A "solo" H is a C-H bond with no neighbouring H on its ring; two solo H cannot form H₂.

Four limits of these parameters are worth knowing.

- They are measured on **cations** of up to 24 carbon atoms (iPEPICO) and applied to every charge and size. West et al.
  find the first-H energy independent of size from naphthalene to coronene. For neutrals and dications only DFT exists:
  the cation's first H costs 4.86 to 5.2 eV in DFT (Holm et al. 2011; Paris et al. 2014; Castellanos et al. 2018a), above the
  measured 4.41 eV, the neutral 0.1 to 0.5 eV less than the cation, and the dication's sign is disputed. Nothing exists for
  anions. This is an assumption.
- The individual fits scatter a lot ($E_0$ and $\Delta S$ are strongly correlated; the second-H fits of the eight
  reactions span a factor of about $10^6$ in rate at 1000 K). How much this matters is in the section on uncertainty below.
- The direct H₂ channel is a lower limit. Castellanos et al. (2018a) find that for 32 or more carbon atoms H₂ is lost
  mostly through aliphatic isomers, which the model does not follow.
- The degeneracy $\sigma = N_{\rm H}$ for the first H and 1 for the radical holds where all H are equivalent. West et
  al.'s supporting data assign $\sigma$ site by site; for coronene$^+$ their curve is reproduced with $\sigma = 12 = N_{\rm H}$
  exactly, from vibrational states alone. Separately, the pahchem rate of coronene$^+$, built on the PAHdb modes, needs
  0.38 eV more energy than West et al.'s curve to reach $10^{4}$ s$^{-1}$: 0.28 eV because their published $E_0$ lies above
  the 4.34 eV that reproduces their own curve, and 0.10 eV from the modes ({doc}`open-questions`).

### The competition with IR cooling

A loss only happens if it beats the IR emission, which removes 0.1 to 0.4 eV per photon. For the cation of C$_{24}$H$_{12}$
the first H is lost faster than the IR photons are emitted above 11.6 eV, and the radical's H above 8 eV (panel a of the
figure). The probability $Y_c(E)$ that a molecule raised to $E$ ends by losing H or H₂ before it has cooled follows from
the rates of the channels $c$ and of the IR modes $s$,

$$
Y_c(E) = \frac{k_c(E) + \sum_s k_s(E)\,Y_c(E - \epsilon_s)}{\sum_{c'} k_{c'}(E) + \sum_s k_s(E)},
$$

with each IR photon taking $\epsilon_s = h\nu_s$ ({doc}`molecules-cascade`). It rises from zero to one over a few eV,
at an energy that grows quickly with size: half of the C$_{24}$H$_{12}^+$ ions lose H or H₂ after absorbing 10.8 eV, half of
C$_{54}$H$_{18}^+$ after 20.3 eV, and half of C$_{96}$H$_{24}^+$ after 33 eV (panel b). At 13.6 eV, the top of the fields used
here, the probabilities are 1, $4\times10^{-6}$ and $10^{-13}$. The larger molecules therefore lose H only after several
photons within one cooling time, or after an electron capture has deposited its energy in the molecule.

```{figure} ../../_static/pah_photophysics/05a-hydrogenation/loss_rates.png
:width: 100%
:alt: Left, the rates of H loss, radical H loss, H2 loss and IR emission of the coronene cation against internal energy; right, the probability that a cation of three sizes ends by losing H or H2, against the energy absorbed.

(a) The rates of the first H loss, the radical's H loss, H$_2$ loss and IR emission of C$_{24}$H$_{12}^+$ (the radical's is
C$_{24}$H$_{11}^+$ on its own modes). (b) The probability that the cation of C$_{24}$H$_{12}$, C$_{54}$H$_{18}$ or
C$_{96}$H$_{24}$ (an intact molecule, a single absorption) ends by losing H or H$_2$ (dotted: the H$_2$ part).
```

**The continuous field.** Under a real field a molecule absorbs photons often enough to climb to higher energies
before it cools. pahchem therefore uses the steady state of the cascade under continuous irradiation, with multiphoton
heating ({doc}`molecules-cascade`), and takes the loss rate of channel $c$ at a given $G_0$ as the average over the
molecule's energy distribution $P(E; G_0)$, $k_c(G_0) = \sum_E P(E; G_0)\,k_c(E)$.
The tables of these rates are computed at 13 values of $G_0$ from 1 to $10^6$, interpolated in $\ln G_0$ and extrapolated
below 1. The energy
that an electron capture leaves in a molecule (its ionisation threshold plus the electron's kinetic energy,
{doc}`charge-balance`) is a second heating term, and it also drives losses.

### Which states have their own rates

The loss rates are computed for the intact molecule and the three below it, $N_{\rm H,0} \ldots N_{\rm H,0}-3$, each on its
own modes (the parent's modes without the C-H modes of the missing H, {doc}`molecules-cascade`). A state with fewer H
takes its rates from these:

| State | Rates |
|---|---|
| $N_{\rm H,0} - k$, $k = 0 \ldots 3$ | its own: single-photon and multiphoton tables, deposits |
| deeper, an even number of H lost | those of $N_{\rm H,0}-2$, the H loss scaled by $N_{\rm H} / (N_{\rm H,0}-2)$ for the degeneracy, H₂ loss while $N_{\rm H}$ exceeds the number of solo H |
| deeper, an odd number lost | those of $N_{\rm H,0}-3$ |
| bare skeleton, $N_{\rm H} = 0$ | no H loss (its carbon loss is on {doc}`destruction`) |

The mapping of the deeper states is **ad hoc**: stripped modes of states with many H lost are themselves poor
({doc}`molecules-cascade`), so the rates of the deeper states cannot be computed any better. Giving every state its own stripped modes instead multiplies
the transition $G_0$ by 0.91 (C$_{24}$H$_{12}$), 0.54 (C$_{54}$H$_{18}$) and 0.65 (C$_{96}$H$_{24}$), which brackets the
effect of the mapping.

## H addition

H atoms from the gas add to a molecule that has lost H. The rate depends on the charge, and for two of the three charges
it rests on little data:

| Charge | Rate | Source | Status |
|---|---|---|---|
| cation | $1.4\times10^{-10}\,n({\rm H})$ cm$^3$ s$^{-1}$, flat in $T$, size and $N_{\rm H}$ | Betts et al. (2006), coronene$^+$ at 298 K, $\pm$ 50 %; 1.4 to 1.9$\times10^{-10}$ for the normal cations of 10 to 24 carbon atoms (Betts et al. 2006; Le Page et al. 1997, 1999) | measured at 298 K; the flat extension is an assumption |
| neutral | $0.07\,\sigma_{\rm geo}\bar v\,n({\rm H})$ | Andrews et al. (2016) | **assumption**: no gas-phase measurement |
| anion | associative detachment only: PAH$^-$ + H $\to$ PAH-H + e$^-$, $7.8\times10^{-10}\,n({\rm H})$ | Demarais et al. (2012), measured on dehydrogenated anions, $\pm$ 50 % | measured |

**Cations.** The measured rate does not depend on the size of the cation, but it does depend on its spin. The
closed-shell C$_{10}$H$_7^+$ reacts with H slower than $5\times10^{-11}$, and the triplet C$_{16}$H$_9^+$ at
$1.6\times10^{-10}$ (Le Page et al. 1999), so the rate follows the spin state and not the parity of $N_{\rm H}$. The model
takes the flat value for every state and every temperature, which are extrapolations.

**Neutrals.** No gas-phase rate of H + a neutral PAH has been measured. Rauls & Hornekær (2008) calculate barriers on
intact coronene (60 meV for the first H, none for the second, 30 meV for the third), and films give cross sections of
0.7 to 13 Å$^2$ per molecule (Thrower et al. 2012; Mennella et al. 2012). The rate used is the geometric one, with
Andrews et al.'s efficiency of 7 %, which Demarais et al. found for cations against the Langevin rate,

$$
k_{\rm add}(Z=0) = 0.07\;\sigma_{\rm geo}\,\bar v(T)\,n({\rm H}),
\qquad \sigma_{\rm geo} = 35.7\ {\rm \AA}^2\,\frac{N_{\rm C}}{24},
$$

with $\bar v$ the mean speed of H. For C$_{24}$H$_{12}$ it is $3.6\times10^{-11}\,n({\rm H})$ cm$^3$ s$^{-1}$ at 100 K, an
effective cross section of 2.5 Å$^2$, inside the films' range. Intact molecules take no H in this chain.

**Anions.** Nothing is measured for H on an intact anion. The chain adds H only below $N_{\rm H,0}$, where the anions take
the associative detachment alone: the molecule gains an H and loses its charge, and the electron it frees is counted in
the gas budget ({doc}`charge-balance`). The rate $k_{\rm add}$ of a state below $N_{\rm H,0}$ is the sum of these over its charge
distribution (next section). It is the same for every such state.

## The hydrogenation distribution

Each molecule's chain has one step up (addition of an H) and two steps down (loss of H and of H₂). This section solves
it and describes the result.

### The solution

In steady state no net flux crosses the cut between $N_{\rm H} = m$ and $m+1$. The flux up is the addition from $m$; the
flux down is the H and H₂ loss from $m+1$ and the H₂ loss from $m+2$, which also crosses the cut:

$$
f(m)\,k_{\rm add} = f(m+1)\,\bigl[k_{\rm H}(m+1) + k_{\rm H_2}(m+1)\bigr] + f(m+2)\,k_{\rm H_2}(m+2).
$$

Starting from the intact state, this gives every $f(m)$ in turn downwards, exactly (in logarithms, so that
the ratios of $10^{-100}$ do not overflow), and the result is normalised. It agrees with a dense solve of the whole
chain to $10^{-10}$ in $\ln f$.

The rates in this equation are averaged over the charge. The intact molecule is solved with the charge distribution $f_Z$
of {doc}`charge-balance`, which has no associative detachment by default. The dehydrogenated molecules, $N_{\rm H} <
N_{\rm H,0}$, are solved with a second charge distribution $f_Z^{\rm deh}$, which has the same photo and ion steps and
captures and adds the associative detachment of their anions. Their losses, addition and per-state deposits use it, and
the intact molecule's loss uses the first.

```{figure} ../../_static/pah_photophysics/05a-hydrogenation/distribution_c24.png
:width: 70%
:alt: Hydrogenation distribution of C24H12 at four values of G0, on a logarithmic axis, with the odd-even alternation.

The hydrogenation distribution $f(N_{\rm H})$ of C$_{24}$H$_{12}$ at four values of $G_0$ (Draine field without old stars,
$n_{\rm H} = 100$ cm$^{-3}$, $T = 100$ K, $n_e = 0.1\sqrt{G_0}$ cm$^{-3}$).
```

### The result

The distribution alternates. A molecule with an odd number of H is a radical, and loses its next H 1.3 eV more easily, so
an odd state is emptied faster than it is filled and the even states dominate: at $G_0 = 0.3$, 83 % of
C$_{24}$H$_{12}$ is in an even state, and $f(11) = 0.12$ lies below $f(10) = 0.15$. As $G_0$ grows the distribution moves
from the intact molecule to the bare skeleton (at $G_0 = 1$, 41 % of C$_{24}$H$_{12}$ is bare).

The transition from intact to dehydrogenated happens at a $G_0$ that depends strongly on size, and its width narrows:

| Molecule | $G_0$ at $f(N_{\rm H,0}) = 1/2$ | $G_0$ from $f = 0.9$ to $0.1$ | Emitting share at $f(N_{\rm H,0}) = 1/2$ |
|---|---|---|---|
| C$_{24}$H$_{12}$ | 0.36 | factor 6.8 | 0.84 |
| C$_{54}$H$_{18}$ | $2.0\times10^{3}$ | factor 1.9 | 0.68 |
| C$_{96}$H$_{24}$ | $1.4\times10^{5}$ | factor 1.6 | 0.71 |

($n_{\rm H} = 100$ cm$^{-3}$, $T = 100$ K, $n_e = 0.1\sqrt{G_0}$ cm$^{-3}$, Draine field without old stars.) The emitting
share is the sum of $f(N_{\rm H,0} \ldots N_{\rm H,0}-3)$, the states whose IR emission is modelled.

```{figure} ../../_static/pah_photophysics/05a-hydrogenation/intact_share.png
:width: 100%
:alt: Left, the intact share and the emitting share against G0 over the transition G0 for three sizes; right, the anion fraction of the intact and the dehydrogenated molecules.

(a) The intact share $f(N_{\rm H,0})$ (solid) and the emitting share (dashed) against $G_0$ in units of each molecule's
$G_{0,1/2}$, where $f(N_{\rm H,0}) = 1/2$. (b) The anion fraction of the intact molecules' charge distribution and of the
dehydrogenated molecules' (dashed; C$_{54}$H$_{18}$ and C$_{96}$H$_{24}$ lie on top of the solid lines).
```

The associative detachment matters for the small molecules. In C$_{24}$H$_{12}$ the anion share of the dehydrogenated
molecules is 10 times below that of the intact molecule at the transition and 100 times below at a tenth of that
$G_0$, because associative detachment empties the anion. For C$_{54}$H$_{18}$ and larger the two distributions agree to
within 1 %, because at their much higher $G_0$ photodetachment outruns the associative detachment.

## What the distribution feeds

The distribution gives the IR emission of each molecule, the H₂ it releases, and the hydrogen it exchanges with the gas.

**IR emission.** A molecule's emission is the sum over its charge and hydrogenation states, each weighted by its share. The
weight of the state with charge $Z$ and $k$ H lost, $k = 0 \ldots 3$, is

$$
W(Z, k) = \begin{cases}
f_Z\;p(N_{\rm H,0}) & k = 0,\\
f_Z^{\rm deh}\;p(N_{\rm H,0} - k) & k \ge 1,
\end{cases}
$$

with $p$ the chain's distribution (this is the default, `Population(dehydrogenated_emission=True)`; without it every molecule
emits as the intact one). The states below $N_{\rm H,0} - 3$ have no modes and emit nothing in the model; their
share, $1 - \sum_k p(N_{\rm H,0} - k)$, is reported as "deeper".

**H₂ and the budget of H.** Each cell's chain also gives three rates per molecule: the H₂ released,
$h_2 = \sum_m f(m)\,k_{\rm H_2}(m)$; the H atoms taken up, $k_{\rm add}\sum_{m < N_{\rm H,0}} f(m)$; and those released as atoms
and as protons (the protons that hot ions emit, in hot gas). In steady state

$$
\text{uptake} = \text{atoms released} + \text{protons} + 2\,h_2 .
$$

`hydrogenation_summary` returns `"h2"` and `"h_uptake"`, and `gas_rates` returns `h2_source`, the H₂ released summed over the
molecules, and `h_sink`, the H the molecules take from the gas less the atoms they release, in the form $2\,h_2 +
{\rm protons}$. Two warnings hold. The H₂ is the photolytic part only, so it is a lower limit: there are no super-hydrogenated
states to abstract from, and the H₂ made through isomers is not followed. And the rate must not be added to a model of H₂
formation on dust that already includes the PAHs, as a grain-surface rate integrated over PAH sizes or an empirical total
$R({\rm H_2})$ does.

```{figure} ../../_static/pah_photophysics/05a-hydrogenation/h2_release.png
:width: 100%
:alt: Left, the H2 released per molecule against G0 over n(H) for three sizes at two densities; right, the share of the H atoms taken up that leaves as H2.

(a) The H$_2$ released per molecule and (b) the share of the H atoms taken up that leaves as H$_2$, $2h_2/{\rm uptake}$,
against $G_0/n_{\rm H}$ for $n_{\rm H} = 10^2$ (solid) and $10^4$ cm$^{-3}$ (dashed). Same conditions as the other figures.
```

C$_{24}$H$_{12}$ releases at most $6\times10^{-10}$ s$^{-1}$ at $n_{\rm H} = 10^2$ cm$^{-3}$ (at $G_0/n_{\rm H} \approx 0.006$) and
$6\times10^{-8}$ s$^{-1}$ at $10^4$ cm$^{-3}$; C$_{54}$H$_{18}$ reaches $9\times10^{-11}$ s$^{-1}$ at $n_{\rm H} = 10^2$ cm$^{-3}$ and
$2\times10^{-8}$ s$^{-1}$ at $10^4$ cm$^{-3}$, at $G_0/n_{\rm H} \approx 25$ and 4. Of the H atoms taken up, 40 to 70 % leave as H₂ at low
$G_0$, and the share drops steeply beyond each molecule's transition, where most of the H comes back as atoms.

**Mixed charge fractions in the gas rates.** The gas heating, recombination cooling and electron budget of `gas_rates`
take the mixture of the two charge distributions, weighted by the intact share,

$$
f_{\rm mix} = p(N_{\rm H,0})\,f_Z + \bigl[1 - p(N_{\rm H,0})\bigr]\,f_Z^{\rm deh},
$$

and the electron budget closes on it to round-off ({doc}`charge-balance`).

## How uncertain it is

The critical $G_0$ of the transition is set by the loss parameters and the addition rates, and both are poorly known. This
section moves them within the published range and compares the result with two published models.

### The parameters

Each row replaces one parameter by the other published values, one at a time, and reports the factor on the
transition $G_{0,1/2}$ ($f(N_{\rm H,0}) = 1/2$; $n_{\rm H} = 100$ cm$^{-3}$; default values 0.36, $2.0\times10^3$, $1.4\times10^5$):

| Change | C$_{24}$H$_{12}$ | C$_{54}$H$_{18}$ | C$_{96}$H$_{24}$ |
|---|---|---|---|
| second H: each of West et al.'s eight second-H pairs | 0.76 to 1.4 | 0.35 to 5.5 | 0.34 to 2.9 |
| first H: each of their six first-H pairs | 0.99 to 1.0 | 0.79 to 1.0 | 0.75 to 1.0 |
| H₂: the other pair (perylene$^+$ replaced by DB[a,e]P) | 0.68 to 1.0 | 0.69 to 1.0 | 0.71 to 1.0 |
| neutral addition $\times$ 0.1 to 5 | 0.11 to 4.9 | 0.66 to 2.2 | 0.83 to 1.4 |
| cation addition $\times$ 0.5, and $\times$ 0.36 on the radicals | 1.0 | 0.97 to 0.98 | 0.88 to 0.92 |

```{figure} ../../_static/pah_photophysics/05a-hydrogenation/tornado.png
:width: 85%
:alt: Horizontal bars of the logarithm of the factor on the transition G0 for each parameter change and three sizes.

The factor on the transition $G_{0,1/2}$ (logarithm) for each change of the table, three sizes.
```

The radical's second-H pair dominates the larger molecules, and the neutral addition dominates C$_{24}$H$_{12}$. The full
spread of a factor of 16 for C$_{54}$H$_{18}$ comes from taking West et al.'s own fits with their large error bars. The
six first-H pairs lie within 4.16 to 4.86 eV, and move the transition by at most 25 %. Nothing is tuned to these.

### Two published models

Two published models of the same chain disagree by about two orders of magnitude on when C$_{54}$H$_{18}$ dehydrogenates,
and this model lies at one end. These are model-to-model comparisons: no laboratory or observational anchor for the
hydrogenation of interstellar PAHs exists, and nothing here is tuned to either model.

- **Montillaud et al. (2013, Fig. 10).** For C$_{54}$H$_{18}$ their contours of 10, 50 and 90 % bare lie at a
  $G_0/n({\rm H})$ 3.4, 3.1 and 2.9 orders of magnitude below this model's, in their conditions. Their radical's H loss is
  about $2\times10^{3}$ times faster than here at 1000 K (without $\sigma$), and their neutral addition is zero, or
  $3\times10^{-13}$ (even states) and $3\times10^{-11}$ cm$^3$ s$^{-1}$ (odd) in their bracket, against $8\times10^{-11}$ here. They
  find C$_{24}$H$_{12}$ 99.5 % bare over their whole range.
- **Andrews et al. (2016).** Their coronene is fully dehydrogenated above $G_0 \gtrsim 0.01\,n({\rm H})$, which this model
  reproduces: in Montillaud et al.'s conditions C$_{24}$H$_{12}$ is half bare at $G_0/n({\rm H}) = 0.011$ at every $n({\rm H})$. For C$_{54}$H$_{18}$ in NGC 7023 they find
  a partly dehydrogenated molecule, where this model keeps it intact (99.99 % of the molecules; 99.6 % in the Orion Bar).
  Their radical's H loss is about 200 times slower than here at 1000 K, and the first H 6 times faster.

The laboratory results do not settle it. Ekern et al. (1997, 1998) dehydrogenated cations of up to 24 carbon atoms under a lamp
(coronene completely, while a few small ones were photostable), in multiphoton, collisionless conditions that match no
interstellar environment, and measured no critical size. Zhen et al. (2014) saw C$_{60}$H$_{22}^+$ and C$_{66}$H$_{26}^+$ lose
all their H before they lose carbon.

## Sequential losses (opt-in)

By default a molecule that has lost H restarts cold: the energy it keeps ($E - E_0$ minus the kinetic energy of the atom)
is discarded, and every loss event removes one H or one H₂. Setting `loss_products = "sequential"` lets the product keep
that energy and lose again within the same event. After a loss from energy $E$ the product starts from

$$
E' = \max\bigl(E - E_0 - {\rm KER},\ 0\bigr),
$$

and follows its own cascade, so one event removes up to four H (an event with more is counted as four H atoms and reported;
it is below $1.3\times10^{-5}$ of the events at $G_0 \le 10^4$). The chain then takes steps of $-n$ H.

The kinetic energy release (KER) is statistical by default (`loss_ker = "klots"`): the thermal energy
$k_{\rm B}T$ of the product at $E - E_0$. `loss_ker = "zero"` gives the upper bound for further losses, and a number
sets it in eV. The only measurements are Ling et al.'s (1995) for the pyrene cation: 0.35 eV for H loss, 0.24 eV for the
consecutive H and 0.61 eV for H₂, for metastable ions (microseconds, high excess energy). Nothing is known for H loss near
threshold.

The effect is small. A hot C$_{24}$H$_{12}^+$ above 13.6 eV loses a second H in the same event almost every time (panel a
of the figure), yet at $G_0 = 0.3$ the intact share of C$_{24}$H$_{12}$ is 0.604 with the default and 0.573 with the option
(0.569 with zero KER), and $\langle N_{\rm H}\rangle$ goes from 11.01 to 10.85. C$_{96}$H$_{24}$ moves by at most
$4\times10^{-3}$ (0.9091 to 0.9048 at $G_0 = 10^{5}$).

```{figure} ../../_static/pah_photophysics/05a-hydrogenation/sequential.png
:width: 100%
:alt: Left, the probability of a loss event removing one to four H against the energy absorbed by the coronene cation; right, the hydrogenation distribution of C24H12 at G0 0.3 with the default and the sequential option.

(a) The probability that an absorption in C$_{24}$H$_{12}^+$ ends in an event that removes $n$ H (sequential, Klots KER;
dashed: more than four, counted as four), against the cold single event (black). (b) $f(N_{\rm H})$ of C$_{24}$H$_{12}$ at $G_0 = 0.3$, default and sequential
(Klots and zero KER).
```

It stays off by default because the IR emission has not been matched to it. The emission of a state comes from a cascade
without loss channels, so it radiates the energy that a loss event removes as if it were not lost: for C$_{24}$H$_{12}^+$
the losses carry 29 % of the absorbed power, which the emission over-counts. Changing where the product's energy goes
without changing the emission would make the two inconsistent.

## Beyond the default chain

Two options go beyond this page's chain: the super-hydrogenated states, with their own addition barriers and loss
chemistry (`superh_chemistry`), and the joint $(Z, N_{\rm H})$ chain (`hydrogen_chain = "joint"`), which solves charge and
hydrogenation together. They are described, with how RAMSES tabulates them, in {doc}`../pah-hydrogen`. The joint chain has no
`gas_rates`.

## Parameters

| Parameter | Default | Options | Source and remarks |
|---|---|---|---|
| `Params.rate_form` | `"rrkm"` | `"arrhenius_te"` | `BaselineModel` only (the population raises on any other value). `"arrhenius_te"` is the Arrhenius form of Andrews et al. (2016), who print no formula for its effective temperature; the code takes Tielens (2005, eqs. 6.73 to 6.80), with the canonical temperature in place of the microcanonical one (the rate is 0.5 to 0.8 of the book's for coronene; the book warns of an order-of-magnitude error at low energy): a **comparison** |
| `Params.h_even` | (4.41, 12.0) | any (E0 [eV], dS [J K$^{-1}$ mol$^{-1}$] at 1000 K) | first H, West et al. (2018) coronene$^+$ |
| `Params.h_odd` | (3.16, 10.0) | same | the radical's H: West et al.'s $E_0$, $\Delta S$ chosen |
| `Params.h2` | (4.58, 40.0) | same | direct H₂ loss, West et al. perylene$^+$ |
| `Params.modes` | `"parent"` | `"stripped"` | `BaselineModel` only: the population always uses the stripped modes of $N_{\rm H,0} \ldots N_{\rm H,0}-3$ |
| `Params.addition_cation` | $1.4\times10^{-10}$ cm$^3$ s$^{-1}$ | any | Betts et al. (2006) |
| `Params.addition_neutral_scale` | 1.0 | any | **ad hoc** factor on the neutral addition's $0.07\,\sigma_{\rm geo}\bar v$ (Andrews et al. 2016); a sensitivity knob |
| `Params.associative_detachment` | `"dehydrogenated"` | `"all"` | which molecules' anions have PAH$^-$ + H (Demarais et al. 2012): the dehydrogenated molecules' charge distribution has it in both settings, the intact molecule's only with `"all"` ({doc}`charge-balance`) |
| `Params.loss_products` | `"cold"` | `"sequential"` | the product restarts cold, or keeps $E - E_0 -$ KER and may lose again (opt-in) |
| `Params.loss_ker` | `"klots"` | `"zero"`, a number [eV] | only with `"sequential"`: statistical, the upper bound for further losses, or a fixed value (Ling et al. 1995) |
| `Params.hydrogen_chain` | `"charge_averaged"` | `"joint"` | the chain of this page; `"joint"` adds super-hydrogenated states and solves $(Z, N_{\rm H})$ together |
| `Params.superh_chemistry` | `"andrews16"` | `"deep"` | acts on the joint chain only ({doc}`../pah-hydrogen`) |
| `Params.recombination_dissociation` | `True` | `False` | whether the energy an electron capture leaves in the molecule also drives H and H₂ loss ({doc}`charge-balance`) |

The open items of this page (the loss parameters beyond cations, the neutral addition, the deeper states, the KER and the
absence of an interstellar anchor) are on {doc}`open-questions`.
