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
molecule's count. It has no super-hydrogenated states (the opt-in joint chain, further down, adds them). Charge and hydrogenation are treated as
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
states to abstract from (the joint chain adds their Eley-Rideal H₂), and the H₂ made through isomers is not followed. And the rate must not be added to a model of H₂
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

## Sequential losses (the default)

With `loss_products = "cold"` a molecule that has lost H restarts cold: the energy it keeps ($E - E_0$ minus the kinetic
energy of the atom) is discarded, and every loss event removes one H or one H₂. The default, `loss_products =
"sequential"` (since clean-up topic 8), lets the product keep that energy and lose again within the same event, on both
chains: the joint chain takes the same events, charge by charge. After a loss from energy $E$ the product starts from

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

## The joint charge-hydrogenation chain (opt-in)

`Params.hydrogen_chain = "joint"` replaces the two independent chains of the default by one network per molecule over the
states $(Z, N_{\rm H})$, with $N_{\rm H} = 0 \ldots N_{\rm H,0} + K$ (`superh_levels` $= K = 4$ by default). Every
process moves the molecule in charge, in hydrogen count, or both: photoionisation, electron capture and ion collisions
($\Delta Z$), H, H₂ and proton loss and H addition ($\Delta N_{\rm H}$), associative detachment and the deposits of each
event's energy (both). The steady state is solved by banded Grassmann-Taksar-Heyman elimination, which agrees with a
multiprecision solve to $10^{-14}$. Montillaud et al. (2013), Boschman et al. (2015) and Andrews et al. (2016) also
solve the joint network; none averages over the charge.

**When it equals the default.** With no super-hydrogenated states ($K = 0$), the intact molecule's thresholds at every
$N_{\rm H}$ (`threshold_shifts = "none"`) and the anion rule of the default chain (associative detachment only,
{doc}`charge-balance`), the joint chain gives the default's $f(N_{\rm H,0})$ to $2\times10^{-4}$ for the three
molecules of this page. The three differences are:

- **the thresholds depend on $N_{\rm H}$** (next subsection): in C$_{54}$H$_{18}$ at $G_0 = 2\times10^3$ they move
  $f(N_{\rm H,0})$ from 0.51 to 0.63, and up to 0.16 over the cases tested;
- **the anion rule above $N_{\rm H,0}$**, which the default chain does not have;
- **the super-hydrogenated states** (the next section).

The joint chain has no `gas_rates`: its photo rates and captures are those of the intact molecule, not of each state.
`hydrogenation_summary` returns the same quantities as for the default chain, plus `"superh"` (the share above
$N_{\rm H,0}$), `"at_cap"` (the share at $N_{\rm H,0}+K$, see below) and `"er"`, the Eley-Rideal H₂.

### Thresholds by $N_{\rm H}$

A molecule that has lost or gained H has other ionisation potentials (IP) and another electron affinity (EA). The default
chain ignores it. The joint chain shifts every threshold of each $N_{\rm H}$ (`threshold_shifts = "dft_ladder"`) by the shifts
of B3LYP $\Delta$SCF calculations of C$_{24}$H$_{12}$, C$_{54}$H$_{18}$ and C$_{96}$H$_{24}$ from $N_{\rm H,0}-4$ to
$N_{\rm H,0}+4$ (adiabatic, each charge at its own geometry), carried to any molecule by laws in $1/\sqrt{N_{\rm C}}$. Their
pattern is that of the electron count:

| State | IP$_0$ (C$_{24}$ / C$_{54}$ / C$_{96}$) | EA |
|---|---|---|
| one H lost | up 0.03 to 0.08 eV per missing H | jumps to the $\sigma$-anion's, +1.2 / +0.5 / +0.06 eV |
| one extra H (a CH₂ group, a $\pi$ radical) | down 1.29 / 0.68 / 0.27 eV | up 0.95 / 0.48 / 0.13 eV |
| two extra H (closed shell) | close to the parent | close to the parent |
| four extra H | a further 0.38 / 0.15 / 0.07 eV down from two | within 0.1 eV of two |

The alternative, `threshold_shifts = "andrews16"`, raises the IPs by 0.1 eV per missing H, Malloci et al.'s (2008) value for
the even states of coronene; it is wrong for the EA and for the super-hydrogenated states. The one measurement of such a
state, the ionisation potential of the 1-hydronaphthyl radical (Sebree et al. 2010), lies about 1.5 eV below naphthalene's;
the ladder gives 1.29 eV for C$_{24}$H$_{13}$ (the code holds C$_{24}$'s shifts below 24 carbon atoms), where a rule of
$-0.1$ eV per extra H would give 0.1 eV. The site-to-site scatter of one molecule is about 0.2 eV, and the laws reproduce the shifts of four other PAHs to 0.15 eV rms.

**Three and four extra H.** The calculations at +3 and +4 H (one isomer per count, the extra H on the pair of edge carbons
farthest from the first) keep the parity: +3 is again a $\pi$ radical and +4 a closed shell. The EA stays within 0.12 eV of the
values at +1 and +2. The IPs fall further with each CH₂ pair, by an amount that shrinks with size, and the laws carry this as a drift
fitted to the three sizes (residuals $\le 0.04$ eV). Past +4 the states take the +3 or +4 shifts by parity, which probably understates
the fall; nothing is computed there. The correction matters only for C$_{24}$H$_{12}$ in shielded gas, where the cap binds
(a change of 0.02 in the super-hydrogenated share).

```{figure} ../../_static/pah_photophysics/05b-joint-superh/charge_given_nh.png
:width: 100%
:alt: The anion and cation shares at each hydrogen count for C24H12 at G0 0.3 and C54H18 at G0 2000, with the shifted thresholds and with the intact molecule's thresholds.

The anion share (red) and the cation-or-higher share (blue) at fixed $N_{\rm H}$, in (a) C$_{24}$H$_{12}$ at $G_0 = 0.3$ and (b)
C$_{54}$H$_{18}$ at $G_0 = 2\times10^{3}$ ($n_{\rm H} = 100$ cm$^{-3}$, $T = 100$ K, $n_e = 0.1\sqrt{G_0}$ cm$^{-3}$, Draine field without
old stars; the dotted line is $N_{\rm H,0}$). Solid: thresholds shifted with $N_{\rm H}$; dashed: the intact molecule's. The first
extra H turns the molecule into a radical with a low IP, a cation share of 0.85 in (b).
```

The shifts raise the anion share of the dehydrogenated states of C$_{54}$H$_{18}$ from 0.05 to between 0.06 and 0.08 and make the radical at
$N_{\rm H,0}+1$ a cation 85 % of the time; both change the losses and the additions of the states around the intact molecule.

## Super-hydrogenated states

An extra H atom bonds to an edge carbon, which becomes an aliphatic CH₂ group; the molecule holds
$N_{\rm H} = N_{\rm H,0} + j$ H with $j$ extra. An odd $j$ is a $\pi$ radical. The chain adds H to the intact molecule and
removes it again by photons, by Eley-Rideal (ER) abstraction and, for the cation, by collisions. This section gives the
choices and what they bring about; `superh_chemistry` selects one of two:

- `"andrews16"` (default): the chemistry of Andrews et al. (2016), to $N_{\rm H,0}+K$ with $K = 4$, one extra H lost per
  photon, ER once per molecule;
- `"deep"` (opt-in): the same four first steps, then Boschman et al.'s (2015) alternating barriers to $+24$, ER per extra H, and
  every photon removes as many extra H as its energy allows.

### Addition

The rate of a step is the rate of its charge, the cation's $1.4\times10^{-10}\,n({\rm H})$ cm$^3$ s$^{-1}$ or the neutral's
$0.07\,\sigma_{\rm geo}\bar v\,n({\rm H})$ (as above), times $\exp(-E_b / k_{\rm B}T)$ with $E_b$ the barrier of the step:

| Step | Barrier (meV) | Source | Status |
|---|---|---|---|
| neutral, 1st and 3rd extra H | 60, 35 | Rauls & Hornekær (2008) (60, 0, 30) as used by Andrews et al. | DFT on coronene; the 35 is Andrews et al.'s mean of "0.03 or 0.04" |
| cation, 2nd and 4th extra H | 72, 43 (`superh_cation_kept = "boschman12"`) | Boschman et al. (2012), coronene$^+$ in an ion trap, $\pm$ 6 and $\pm$ 8 | **measured**, one molecule |
| the same, brackets | 28, 46 (`"boschman15"`); none (`"andrews16"`) | Boschman et al. (2015) Table A.1, shifted; Andrews et al. (2016) | bracket |
| all other steps up to +4 | none | Rauls & Hornekær; Betts et al. (2006) | barrierless |
| `"deep"`, beyond +4 | 28 to 64, alternating, neutral on even steps and cation on odd | Boschman et al. (2015) Table A.1 (coronene) | DFT; for every molecule |
| `"deep"`, cation +5 $\to$ +6, +11 $\to$ +12, +17 $\to$ +18 | 110, 170, 320 (`superh_magic_barriers = "cazaux16"`); 64, 52, 39 (`"boschman15"`) | Cazaux et al. (2016); Boschman et al. (2015) | DFT; the two disagree by 2 to 8 |

The barriers follow the electron count, so a parent with an odd $N_{\rm H,0}$ is one step along the pattern. The cross sections
behind the rates are a spread: Mennella et al. (2012) find 1.1 Å$^2$ per aliphatic site on films, Thrower et al. (2012) 0.7 Å$^2$
per molecule, and Foley et al. (2018) a gas-phase 0.9 Å$^2$ for coronene$^+$ (the absolute scale is uncertain). The default rates give an effective cross section of
2.5 Å$^2$ for C$_{24}$H$_{12}$.

**Anions.** Nothing is measured for H on an intact or super-hydrogenated anion. Demarais et al. (2012) saw only associative
detachment on dehydrogenated anions and no association product, and Andrews et al. (2016) use associative detachment for
every anion. The joint chain follows them: **anions take up no H** (`anion_h_addition = "none"`), below $N_{\rm H,0}$ they take
associative detachment alone as in the default chain, and above it nothing. Two brackets, both with no measurement behind
them, give the neutral's rate over its barrier (`"as_neutral"`) or 0.07 of it (`"scaled"`, the rule of the dehydrogenated
neutrals). The choice decides the super-hydrogenated share of the larger molecules wherever the anion is common, in shielded and
dense gas: in the shielded gas of the Orion Bar C$_{54}$H$_{18}$ has a super-hydrogenated share of 0.85 with `"as_neutral"` and
0.03 with `"none"` (C$_{96}$H$_{24}$: 0.99 and 0.02). With `associative_detachment = "all"` the intact and
super-hydrogenated anions also get associative detachment, weighted by $\exp[-\max(EA - D, 0)/k_{\rm B}T]$ with $D = 1.40$
eV the binding of the extra H; this is a lower bound that over-suppresses the closed-shell steps, where the extra H binds
by about 3 eV.

### Loss

An extra H is lost by RRKM from the molecule's own modes, like the first H ({doc}`molecules-cascade`), with $E_0$ and
$\Delta S$ of its own:

| | Value | Source | Status |
|---|---|---|---|
| $E_0$, anion and neutral / cation | 1.40 / 1.55 eV (`h_superh_e0`), flat in the step | Andrews et al. (2016) Table 2, from a calculation on C$_{96}$H$_{25}$ (Bauschlicher & Ricca 2014), duo position | the lowest published value; **assumption** that it holds at every step |
| $\Delta S$ at 1000 K | 55.6 J K$^{-1}$ mol$^{-1}$ (`h_superh_ds`) | Andrews et al. (2016) Table 2 and Murga et al. (2022) Table 3, from Ling et al. (1995)'s odd-H value | measured on pyrene$^+$, applied to every size and charge; Boschman et al. (2015) give 20.9 (bracket) |

Both models, `BaselineModel` and the population, use these. The loss rate scales as $\exp(\Delta S/R)$, so 20.9 against 55.6
lowers it by 65. The binding energies of the calculations alternate with the step and lie above the code's flat values
(panel b of the figure): the cation's first seven extra H bind with 1.5 to 2.7 eV (Reitsma et al. 2014), and the neutral's
first H binds with 1.45 eV and the second, which closes the shell, with about 3.25 eV (Rauls & Hornekær 2008). The flat value
is right for the radical-forming steps and too low for the others, so the loss of the closed-shell steps is overestimated.
The loss of C$_2$H$_2$ from a super-hydrogenated state is off by default (`superh_carbon_loss = "none"`). The bracket
`"murga22"` takes Murga et al.'s (2022) fitted $E_0(N_{\rm H}/N_{\rm H,0})$, which they describe as a parameter for the yield of
destruction and not an activation energy.

```{figure} ../../_static/pah_photophysics/05b-joint-superh/energetics.png
:width: 100%
:alt: Left, the addition barriers of the extra H in the code against DFT and measured values; right, the binding energy of the extra H, the code's flat values against DFT.

(a) The barrier of the step to the $n$-th extra H in the code (filled: default chain, open squares: `"deep"`; blue: neutral, red:
cation) against the measured values of coronene$^+$ (Boschman et al. 2012) and the DFT of coronene (Rauls & Hornekær 2008) and
coronene$^+$ (Cazaux et al. 2016). Steps without a marker are barrierless. (b) The binding energy of the $n$-th extra H: the
flat values of the code (lines) against DFT (points; the band is the range of Cazaux et al. 2016).
```

### Eley-Rideal abstraction and the H₂ budget

An H atom from the gas abstracts an extra H and forms H₂. The cross section is Mennella et al.'s (2012) 0.06 Å$^2$ per
aliphatic site on films, `eley_rideal_a2`; Foley et al. (2018) find at least 0.45 Å$^2$ in the gas phase, with the ratio of
abstraction to addition, 1 to 2, the robust part. The default applies it **once per molecule**, as Andrews et al. (2016,
their eq. 9) do, giving $8.7\times10^{-13}\sqrt{T/100\,{\rm K}}\,n({\rm H})$ cm$^3$ s$^{-1}$; `eley_rideal_norm =
"aliphatic_site"` applies it per aliphatic H ($2j$ at $N_{\rm H,0}+j$), the definition of the cross section, and `"deep"` per
extra H, Boschman et al.'s (2015) per reactive carbon approximated by $j$. The papers disagree on what this means:
Andrews et al. find ER too inefficient to matter against H₂ formation on grains (below 1 %), and Boschman et al. find coronene forms H₂
very efficiently above 200 K.

An ER H₂ takes one H from the molecule and one from the gas, so the H budget of the molecule in steady state is

$$
\text{uptake} = \text{atoms released} + \text{protons} + 2\,h_2^{\rm photolytic} + h_2^{\rm ER},
$$

and `hydrogenation_summary` returns the uptake `"h_uptake"`, the ER H₂ `"er"` and the gas's H sink `"h_sink"` = uptake + ER $-$
atoms released. The H₂ of the photolytic channel and of the ER channel come from different gas: ER in shielded gas, where the
super-hydrogenated states fill, and H₂ loss where the molecule dehydrogenates.

```{figure} ../../_static/pah_photophysics/05b-joint-superh/er_h2.png
:width: 100%
:alt: Left, the Eley-Rideal H2 released per molecule against G0 over n(H); right, the photolytic H2 for three sizes at two densities.

(a) The Eley-Rideal H$_2$ and (b) the photolytic H$_2$ released per molecule against $G_0/n_{\rm H}$, for $n_{\rm H} = 10^2$ (solid) and
$10^4$ cm$^{-3}$ (dashed); `"andrews16"`, $T = 100$ K, $n_e = 10^{-4}\,n_{\rm H}$, with old-star light.
```

C$_{24}$H$_{12}$ releases $9\times10^{-9}$ s$^{-1}$ by ER at $10^4$ cm$^{-3}$ in shielded gas and at most $6\times10^{-8}$ s$^{-1}$
photolytically, at $G_0/n_{\rm H} \approx 0.01$. For C$_{54}$H$_{18}$ the ER maximum is $3\times10^{-10}$ s$^{-1}$ and the
photolytic one $4\times10^{-9}$ s$^{-1}$, but only at $G_0/n_{\rm H} \approx 3$.

### How far the chain goes: the cap

Both chains stop at $N_{\rm H,0}+K$ (a molecule at the top of the ladder cannot add more). The cap is physical in PDRs and
diffuse gas, where the extra H are lost by photons faster than they are added; in shielded or dense gas the chain can run up to
the cap, and then the cap and not the chemistry sets the super-hydrogenated share. `hydrogenation_summary["at_cap"]` is the
share at the cap: where it exceeds a few per cent the super-hydrogenated quantities are bounded by the cap, and should be
reported with it. With the anion rule and the entropy above, C$_{54}$H$_{18}$ and C$_{96}$H$_{24}$ stay below the cap in every
chain tested (`"andrews16"` at $K = 4$: at most $9\times10^{-3}$; `"deep"` at $K = 8$ to 24: below $10^{-6}$), and
C$_{24}$H$_{12}$ is the molecule that binds, in dense gas with old-star light (0.98 at $K = 4$, 0.44 for `"deep"` at $K = 8$).

```{figure} ../../_static/pah_photophysics/05b-joint-superh/superh_share.png
:width: 100%
:alt: The super-hydrogenated share of three sizes against G0 in four panels, two chemistries and two densities, with and without old-star light.

The super-hydrogenated share of C$_{24}$H$_{12}$, C$_{54}$H$_{18}$ and C$_{96}$H$_{24}$ against $G_0$ for the two chemistries (rows) and
$n_{\rm H} = 10^2$ and $10^4$ cm$^{-3}$ (columns), $T = 100$ K, $n_e = 10^{-4}\,n_{\rm H}$. Solid: with the old-star light of the
solar circle ({doc}`absorption`); dotted: the Draine field alone. C$_{54}$H$_{18}$ and C$_{96}$H$_{24}$ stay below 0.1 everywhere.
```

**Old-star light.** Where the UV is weak, the light below 5 eV sets the super-hydrogenated share: its photons exceed the extra
H's 1.40 eV binding and drive their loss. At $n_{\rm H} = 10^2$ cm$^{-3}$ C$_{24}$H$_{12}$ is 0.85 super-hydrogenated at
$G_0 = 0.03$ with the Draine field alone and 0.03 with the old-star light; C$_{54}$H$_{18}$ 0.09 and 0.002. The
conditions are inputs: the radiation field of a shielded cell, with its attenuated old-star light, is the user's to give
(`Environment.optical_isrf`), and tables of the hydrogenation state must record which they assumed.

**Observational bound.** Yang et al. (2020) bound the super-hydrogenated carbon atoms of PAHs to $\lesssim$ 2 % of the
aromatic ones from the observed 3.4/3.3 µm ratio (median 0.12), which is $\langle N_{\rm H}\rangle/N_{\rm H,0} - 1 \lesssim
0.04$ for coronene-like $N_{\rm C}/N_{\rm H,0} = 2$ and 0.09 for C$_{96}$H$_{24}$. PDRs4All gives 3.4/3.3 = 0.04 to 0.18 across the Orion Bar
(Peeters et al. 2024; Schroetter et al. 2024), and the band can come from methyl groups as well, so the bound is an upper limit.
In the emitting gas of NGC 7023 and the Orion Bar the model gives $+0.009$ and $+0.006$ for C$_{54}$H$_{18}$ and
C$_{96}$H$_{24}$ in NGC 7023 and $4\times10^{-4}$ in the Orion Bar, below the bound; C$_{24}$H$_{12}$ is dehydrogenated there ($-0.23$).

**Emission and observables.** The emission of a super-hydrogenated state is its parent's: this is right for the total IR power, which
the absorbed power fixes, and wrong for the 3.3 µm band, whose aromatic C-H count falls as $(N_{\rm H,0}-j)/N_{\rm H,0}$ (a third for
coronene at +4, 17 % for C$_{48}$H$_{24}$, 11 % for C$_{96}$H$_{24}$). `pahchem.hydrogen_observables` counts the aromatic and
aliphatic C-H of each state (two aliphatic per extra H, until no aromatic C-H is left), the first moments the 3.3 and 3.4 µm
bands follow (Murga et al. 2022, appendix A). `BaselineModel`'s `FamilyEmission` can take the modes of real hydrogenated isomers where
they are given, with their CH₂ bands.

**PAHdb records of super-hydrogenated molecules.** A record of the library that has aliphatic H takes the aromatic loss
energies (4.41 and 3.16 eV) for them, not the extra H's 1.40 eV, and the joint chain stacks its extra H on top of the
record's. `Population` warns once when its library holds one.

## Not tracked: the hydrogen state in RAMSES and GSD

The molecular bins of the carbon grain-size distribution (GSD) carry no hydrogen mass. Their hydrogenation is taken in equilibrium
in each cell: RAMSES solves the charge-averaged chain of this page, and the GSD kernels read the joint chain's networks
(`Population.joint_networks`). The choice follows from tests of tabulating against tracking the hydrogen
of the PAHs of three parents (C$_{24}$H$_{12}$, C$_{54}$H$_{18}$, C$_{96}$H$_{24}$, the bins of 20 to 189 carbon atoms) through
moving gas, against the full network, which settled it where it holds:

| Where | Equilibrium | One tracked scalar $\langle N_{\rm H}\rangle$ |
|---|---|---|
| C$_{54}$H$_{18}$, C$_{96}$H$_{24}$ in PDR fronts and shielded layers (NGC 7023, the Orion Bar, the Horsehead), diffuse phases | error $\le 0.002$ | the same |
| C$_{24}$H$_{12}$ in lit PDR layers, the Horsehead, the cold to warm neutral medium | $\le 0.02$ | $\le 0.005$ |
| within a factor 10 of a molecule's own transition, when the conditions change in $\lesssim 10^5$ yr | 0.2 to 0.9 | no better |
| C$_{24}$H$_{12}$ in dense transition layers (the deep Orion Bar) | 0.2 to 0.5 (super-H share) | 0.2 to 0.3 |

The hydrogenation of a molecule is all or nothing: it stays intact (or stripped) and changes at the rate of its first
multiphoton step, $10^3$ to $10^5$ yr near a transition, so a closure that rebuilds intermediate distributions from one scalar
relaxes orders of magnitude faster than the truth and does no better than the equilibrium. Far from its transition a molecule
settles within about 10 yr of a tenfold step in $G_0$; at the transition the time grows as $1/n({\rm H})$ ($10^4$ yr at
$n_{\rm H} = 10$ cm$^{-3}$, $10^2$ yr at $10^3$, 1 yr at $10^5$); the super-hydrogenated states of shielded gas take $10^4$ to
$3\times10^4$ yr; charge settles in hours in PDRs. The caveats:

- **The physics is the default chain's.** Its multiphoton H loss needs about ten times more UV than Montillaud et al.'s
  (2013), so the transitions of C$_{54}$H$_{18}$ and C$_{96}$H$_{24}$ lie at higher $G_0/n_{\rm H}$ than in their models, and where they lie
  decides where tracking would matter.
- **Charge cannot always be eliminated.** In a band $G_0/n_{\rm H} \approx 10^{-5}$ to $10^{-3}$ the H addition to neutrals and ER abstraction
  run faster than charge exchange, the charge and hydrogenation are correlated, and the charge-averaged steady state misses the
  joint chain's by up to 0.86 (C$_{24}$H$_{12}$), 0.34 and 0.46, mostly in the super-hydrogenated share. A table of the full network must be
  made offline.
- **The super-hydrogenated ladder is capped** (above), and the largest bin of 189 to 400 carbon atoms has no parent of its own.

Three modules of `pycalima.pahchem` serve this, without a reader in RAMSES:

- `hydrogen_observables`: for each molecule, a weight $W[Z, N_{\rm H}]$ per quantity on the joint chain's network, so that any
  observable is $O = \sum W F$ for a steady state or an evolved one: the carbon lost, the photoelectric heating and recombination
  cooling, the H₂ released, the H taken up (the H budget above), the absorbed UV power times the aromatic and aliphatic C-H, and the
  shares (bare, dehydrogenated, intact, super-hydrogenated, at the cap, cation, anion);
- `hydrogen_tables`: equilibrium tables per bin on the pahchem-nd grid ($\log G_0$, $\log n({\rm H})$, $\log T$, $\log x_e$) from these
  weights, number-weighted over the bin's PAHdb molecules, with the carbon-loss rate in the format of `export_pah_tables`. Each
  table carries a stamp: the version, the code version and a hash of every `Params` field, the threshold laws, the calibration and the
  old-star light of the build (`optical_isrf`), which `read_bin` checks against the caller's and raises on;
- `hydrogen_tracking`: diagnostics (relaxation rates, settling times, charge elimination, the one-scalar closure) on any
  $(Z, N_{\rm H})$ network.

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
| `Params.associative_detachment` | `"dehydrogenated"` | `"all"` | which molecules' anions have PAH$^-$ + H (Demarais et al. 2012): the dehydrogenated molecules' charge distribution has it in both settings, the intact molecule's only with `"all"` ({doc}`charge-balance`); in the joint chain `"all"` also gives the intact and super-hydrogenated anions detachment, weighted by $\exp[-\max(EA - D, 0)/k_{\rm B}T]$ with $D$ = 1.40 eV, a lower bound on $D$ (a **bracket**) |
| `Params.loss_products` | `"sequential"` | `"cold"` | the product keeps $E - E_0 -$ KER and may lose again, or restarts cold |
| `Params.loss_ker` | `"klots"` | `"zero"`, a number [eV] | only with `"sequential"`: statistical, the upper bound for further losses, or a fixed value (Ling et al. 1995) |
| `Params.hydrogen_chain` | `"charge_averaged"` | `"joint"` | the chain of this page; `"joint"` adds super-hydrogenated states and solves $(Z, N_{\rm H})$ together (opt-in) |
| `Params.superh_levels` | 4 | 0 to 24 (`"deep"`: at most 24) | joint only: the top of the ladder, $N_{\rm H,0} + K$. Andrews et al. (2016)'s cap, **assumption**; deeper states are in the chain's `"at_cap"` share |
| `Params.superh_chemistry` | `"andrews16"` | `"deep"` | joint only: Andrews et al. (2016) to $+K$, or the first four steps and then Boschman et al. (2015)'s barriers, ER per extra H and multi-H photo-loss |
| `Params.threshold_shifts` | `"dft_ladder"` | `"andrews16"`, `"none"` | joint only: the $\Delta$SCF shifts of the thresholds by $N_{\rm H}$ (**our calculation**, three sizes), 0.1 eV per missing H on the IPs (Malloci et al. 2008, coronene only; a bracket), or the intact thresholds |
| `Params.ip_shift_per_h` | 0.1 eV | any | with `threshold_shifts = "andrews16"` only |
| `Params.anion_h_addition` | `"none"` | `"as_neutral"`, `"scaled"` | joint only, $N_{\rm H} \ge N_{\rm H,0}$: no H uptake by anions (Demarais et al. 2012: **measured** on dehydrogenated anions only); the neutral's rate over its barrier, or 0.07 of it, are **brackets**, no measurement |
| `Params.addition_cation_superh` | `None` (= `addition_cation`) | a rate [cm$^3$ s$^{-1}$] | joint only: the rate of H on a super-hydrogenated cation; Montillaud et al. (2013) and Murga et al. (2020) take $10^{-12}$ (**bracket**) |
| `Params.superh_cation_kept` | `"boschman12"` | `"boschman15"`, `"andrews16"` | joint only: the cation's barriers on the first four extra H: 72 and 43 meV (**measured**, coronene$^+$), 28 and 46 meV (Boschman et al. 2015, DFT), or none (Andrews et al. 2016) |
| `Params.superh_magic_barriers` | `"cazaux16"` | `"boschman15"` | `"deep"` only: the cation's closed-shell steps, 110, 170, 320 meV (DFT) or 64, 52, 39 meV (DFT, a bracket) |
| `Params.superh_anion_barriers` | `"neutral"` | `"cation"` | with an anion H rule other than `"none"`: the barriers of the anions' steps; the cation's pattern is a **bracket**, with no source |
| `Params.superh_carbon_loss` | `"none"` | `"murga22"` | joint only: C$_2$H$_2$ loss of the super-hydrogenated states, off; Murga et al. (2022)'s fitted $E_0$ is a **bracket** (a yield, not an activation energy) |
| `Params.h_superh_e0` | (1.40, 1.55) eV | any pair ($Z \le 0$, $Z > 0$) | extra H's binding, Andrews et al. (2016) Table 2 (a calculation on C$_{96}$H$_{25}$): the lowest published value, **assumption** flat in the step; both models |
| `Params.h_superh_ds` | 55.6 J K$^{-1}$ mol$^{-1}$ | any | the extra H's loss entropy at 1000 K, Ling et al. (1995) via Andrews et al. and Murga et al.; 20.9 (Boschman et al. 2015) and 12 (West et al.'s first-H value) are **brackets**; both models |
| `Params.eley_rideal_a2` | 0.06 Å$^2$ | any | the abstraction cross section, Mennella et al. (2012) on films (**measured** per aliphatic site); the gas phase gives at least 0.45 (Foley et al. 2018) |
| `Params.eley_rideal_norm` | `"molecule"` | `"aliphatic_site"` | `"andrews16"` only: ER once per molecule (Andrews et al. 2016) or per aliphatic H, $2j$ (the cross section's definition); a **bracket** |
| `Params.recombination_dissociation` | `True` | `False` | whether the energy an electron capture leaves in the molecule also drives H and H₂ loss ({doc}`charge-balance`) |

The open items of this page (the loss parameters beyond cations, the neutral addition, the deeper states, the KER and the
absence of an interstellar anchor) are on {doc}`open-questions`.
