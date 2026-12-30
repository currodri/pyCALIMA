(physics-charging-heating)=
# Grain charging and gas heating

Equilibrium grain charge distributions, electron and ion collisional capture,
smooth energy-dependent electron sticking, dust photoelectric heating,
recombination cooling, grain-assisted ion recombination, and gas–grain
collisional cooling in `pycalima.models`.

Grain charge controls three lookup-table families exported offline by CALIMA:
photoelectric heating of the gas, cooling by electron recombination, and the
rate at which grains neutralise gas-phase ions, alongside the charge moments
themselves. Gas–grain collisional cooling depends on grain charge only through
a Coulomb energy shift and is tabulated separately. All calculations on this
page run offline in `models/`; for the two-moment GSD runtime charging,
electrostatic disruption, and hybrid Coulomb focusing closures, see
{doc}`/physics/gsd/charging-and-disruption`, and for molecule-resolved PAH
photoionisation and charge balance, see
{doc}`/physics/pah-photophysics/photoionisation` and
{doc}`/physics/pah-photophysics/charge-balance`. Units are cgs, energies are in
$\mathrm{eV}$ where noted, and $a$ is the grain radius in $\mathrm{cm}$.

## Charge distribution of a dust grain

`compute_equilibrium_charge_distribution_vectorized`
(`models/dust_charge/dust_charging.py:847`) solves for the steady-state
probability distribution $P(Z)$ over integer grain charges $Z$, following
{cite:t}`mpchg-WeingartnerDraine2001` (WD01). The shared microphysical kernels
live in `models/dust_charge/shared_physics.py`.

### Charging currents

**Photoemission.** For each charge state $Z$, the total photoemission rate
[$\mathrm{s^{-1}}$] is (`dust_charging.py:318-321`, `341`):

$$
R_{\rm pe}(Z) = \int C_{\rm abs}(\nu)\,J_\nu\,Y(\nu,Z)\,\mathrm{d}\nu
 \;+\; [Z < 0]\int \sigma_{\rm pd}(\nu,Z)\,J_\nu\,\mathrm{d}\nu,
$$ (eq-mpchg-rpe)

where $C_{\rm abs}(\nu)$ [$\mathrm{cm^2}$] is the grain absorption cross
section, $[Z < 0]$ is the Iverson indicator equal to $1$ for negatively charged
grains and $0$ otherwise, and $J_\nu$
[$\mathrm{photons\,cm^{-2}\,s^{-1}\,Hz^{-1}}$] is the incident photon flux
obtained from the field's energy-space intensity $I_E$
[$\mathrm{erg\,s^{-1}\,cm^{-2}\,eV^{-1}}$] ({doc}`radiation`) via
$J_\nu = I_E / (\nu\,\mathrm{eV})$ (`dust_charging.py:1638`). The photoelectric
yield is $Y = y_2\min(y_0 y_1, 1)$ (`dust_charging.py:173`), composed of:

- **Bulk yield $y_0(\Theta/W)$:** Writing $x = \Theta / W$,
  $y_0 = 9\times 10^{-3} x^5 / (1 + 3.7\times 10^{-2} x^5)$ for graphite and
  $y_0 = 0.5 x / (1 + 5 x)$ for silicate (`shared_physics.py:226`, `231`);
- **Small-particle enhancement $y_1(a/l_a, a/l_e)$:** Computed from the ratio
  of grain radius $a$ to the photon attenuation length $l_a$ and electron
  escape length $l_e = 10^{-7}\,\mathrm{cm}$ (`shared_physics.py:18`,
  `216-221`), with
  $l_a^{-1} = (4\pi/\lambda)(\tfrac{2}{3}\mathrm{Im}\,m_\perp + \tfrac{1}{3}\mathrm{Im}\,m_\parallel)$
  for graphite and $l_a = \lambda / (4\pi\,\mathrm{Im}\,m)$ for silicate
  (`shared_physics.py:208`, `213`);
- **Escape fraction $y_2$:** For $Z \ge 0$,
  $y_2 = E_{\rm high}^2(E_{\rm high} - 3 E_{\rm low}) / (E_{\rm high} - E_{\rm low})^3$
  with $E_{\rm low} = -(Z+1)e^2/a$ and $E_{\rm high} = h\nu - h\nu_{\rm pet}$;
  for $Z < 0$, $y_2 = 1$ (`shared_physics.py:195-204`).

The valence-band ionisation potential ${\rm IP_V}$ and Coulomb barrier minimum
$E_{\rm min}$ follow {eq}`eq-mpchg-ipv` (`shared_physics.py:121`, `133-134`):

$$
{\rm IP_V} = W + \frac{e^2}{a}\left[\left(Z + \frac{1}{2}\right) + (Z+2)\frac{0.3\,\text{Å}}{a}\right], \qquad
E_{\rm min} = -\frac{(Z+1)e^2/a}{1 + (27\,\text{Å}/a)^{0.75}} \quad (Z < 0),
$$ (eq-mpchg-ipv)

where $W$ is the bulk work function ($W = 4.4\,\mathrm{eV}$ for graphite,
$8.0\,\mathrm{eV}$ for silicate; silicate band gap $E_{\rm bg} = 5.0\,\mathrm{eV}$,
`shared_physics.py:15-17`). The photoelectric threshold is
$h\nu_{\rm pet} = {\rm IP_V}$ for $Z \ge -1$ and ${\rm IP_V} + E_{\rm min}$
otherwise, and $\Theta = h\nu - h\nu_{\rm pet}$ receives an extra
$(Z+1)e^2/a$ term when $Z \ge 0$ (`shared_physics.py:169`, `174`).

Photodetachment of excess electrons from anions ($Z < 0$) in {eq}`eq-mpchg-rpe`
uses the cross section {eq}`eq-mpchg-spd` (`shared_physics.py:162-163`):

$$
\sigma_{\rm pd} = 1.2\times 10^{-17}\,|Z|\,\frac{x}{(1 + x^2/3)^2}\ \mathrm{cm^2},
\qquad x = \frac{h\nu - E_{\rm pd}}{3\,\mathrm{eV}},
$$ (eq-mpchg-spd)

with photodetachment threshold $E_{\rm pd} = {\rm EA}(Z+1) + E_{\rm min}(Z)$ and
electron affinity
${\rm EA}(Z) = W + (e^2/a)[(Z - \tfrac{1}{2}) - 4\,\text{Å}/(a + 7\,\text{Å})]$
for graphite and ${\rm EA}(Z) = W - E_{\rm bg} + (e^2/a)(Z - \tfrac{1}{2})$ for
silicate (`shared_physics.py:125`, `129`, `146`).

**Collisional capture.** Gas-phase electrons or ions of charge $q$, number
density $n_q$, mass $m_q$, and temperature $T_q$ are captured at the rate
{eq}`eq-mpchg-jcoll` (`shared_physics.py:375-379`, `420-422`):

$$
J_q(Z) = s_q\,\pi a^2\,n_q\left(\frac{8 k_{\rm B} T_q}{\pi m_q}\right)^{1/2}\tilde{J}\!\left(\nu = \frac{Z}{q},\ \tau = \frac{a k_{\rm B} T_q}{q^2 e^2}\right),
$$ (eq-mpchg-jcoll)

where $k_{\rm B}$ is Boltzmann's constant, $s_q$ is the sticking coefficient,
and $\tilde{J}(\nu, \tau)$ is the {cite:t}`mpchg-DraineSutin1987` (DS87)
Coulomb-plus-image-potential focusing factor:
$1 + (\pi/2\tau)^{1/2}$ for $\nu = 0$,
$(1 - \nu/\tau)[1 + (2/(\tau - 2\nu))^{1/2}]$ for $\nu < 0$, and
$[1 + (4\tau + 3\nu)^{-1/2}]^2 e^{-\theta_\nu/\tau}$ with
$\theta_\nu = 1/(1 + \nu^{-1/2})$ for $\nu > 0$ (`shared_physics.py:33-45`).
Ions stick with $s_i = 1$. In the low-energy WD01 prescription, the electron
sticking coefficient is $s_e = \tfrac{1}{2}(1 - e^{-a/l_e})$ for $Z > 0$,
multiplied by $[1 + e^{20 - N_{\rm C}}]^{-1}$ with
$N_{\rm C} = 468\,(a/1\,\mathrm{nm})^3$ for $Z_{\rm min} < Z \le 0$, and set to
zero for $Z \le Z_{\rm min}$ (`shared_physics.py:54-65`).

:::{admonition} Caveat: Repulsive focusing exponent $\theta_\nu/\nu$ in `shared_physics.py`
:class: calima-open

The same $\theta_\nu = 1/(1 + \nu^{-1/2})$ expression appears in both
$\tilde{J}$ (`shared_physics.py:33-45`) and the recombination cooling factor
$\tilde{\lambda}$ (`shared_physics.py:104`). In
`dust_photoelectric_heating.py:95-96`, `DS87_theta_nu` is tabulated against
`DS87_nu` and labelled $\theta_\nu/\nu$ in `plot_DS87_thetanu` (line 1561).
Because $1/(1 + \nu^{-1/2})$ matches $\theta_\nu/\nu$ rather than $\theta_\nu$,
the repulsive ($\nu > 0$) branch in `shared_physics.py` is suppressed less
strongly than an exact $\exp(-\theta_\nu/\tau)$ barrier would produce.
:::

### Energy-dependent smooth electron sticking

The low-energy coefficient $s_e$ above represents a surface elastic reflection
probability $p_{\rm es} \approx \tfrac{1}{2}$ combined with an inelastic
capture probability $1 - e^{-a/l_e}$ within $l_e = 1\,\mathrm{nm}$. In the
{cite:t}`mpchg-WeingartnerDraine2006` (WDB06) charging model and its exported
RT-group tables, CALIMA resolves the electron sticking probability as a smooth
function of impact energy $E$ (`wdb06_yields.electron_sticking`, default
`electron_sticking="smooth"`, `wdb06_yields.smooth_sticking_at`):

$$
s(E) = \left[1 - P(E)\right]\left[1 - p_{\rm el}(E) - p_{\rm in}(E)\,F\right], \qquad
p_{\rm el} = p_{\rm es}\,g, \quad
p_{\rm in} = \eta\,(1 - g), \quad
g = e^{-(E/E_r)^2},
$$ (eq-mpchg-stick-smooth)

where:

- $P(E) = Q(n, x/l_e)$ is the transmission probability through the grain ($Q$
  is the regularised upper incomplete gamma function): the path to slow down to
  the escape energy, $R(E) - R(eU)$ using the
  {cite:t}`mpchg-DraineSalpeter1979` (DS79) electron range $R(E)$ and grain
  potential $U$, is divided into $n = \max[1, (R(E) - R(eU))/l_e]$ exponential
  steps of mean $l_e$ against the mean chord $x = a[1 + (1 - 1/n)/3]$. At
  $n = 1$ this reduces to WD01's $e^{-a/l_e}$; for $n \gg 1$ it recovers DS79's
  transmission onset at $R(E) = \tfrac{4}{3}a + R(eU)$, smoothed over
  $\sim E/\sqrt{n}$.
- $p_{\rm el}(E)$ is elastic reflection ($p_{\rm es} = \tfrac{1}{2}$ at low
  energy) and $p_{\rm in}(E)$ is primary backscattering after energy losses,
  with isotropic high-energy yield $\eta = 0.17$ (graphite, `a-C`) or $0.28$
  (silicate) above $\sim 100\,\mathrm{eV}$. The crossover energy is
  $E_r = 30\,\mathrm{eV}$ (`STICKING_E_R`; literature range $10\text{–}70\,\mathrm{eV}$).
- A backscattered electron escapes only if it loses less than its energy at
  infinity $E - eU$; taking losses uniform on $[0, E]$ gives the escape
  fraction $F = \min[1, (E - eU)/E]$, while the remainder fall back onto the
  grain and are captured.

As $E \to 0$, {eq}`eq-mpchg-stick-smooth` approaches $s_e$; with $\eta = 0$ and
$n \gg 1$ it recovers DS79's sticking ($1 - \text{transmission}$). Because
{eq}`eq-mpchg-stick-smooth` accounts for every electron fate simultaneously,
transmission and the transmitted electron energy deposit $E - E_2$ are counted
once without double-counting. Integrated over thermal impact energies, it yields
two dimensionless multipliers relative to $s_e$: `stick_n` on electron capture
and `stick_e` on recombination cooling (stored in format-5 tables). As shown in
{numref}`fig-mpchg-sticking`:

- **Cold gas:** Both factors remain within $10^{-4}$ of unity at
  $10^3\,\mathrm{K}$ and $5\times 10^{-3}$ at $10^4\,\mathrm{K}$ on neutral
  and negative grains, rising modestly with positive potential ($\sim 1.07$ at
  $+7\,\mathrm{V}$).
- **Hot gas:** Both approach $(1 - \eta)/s_e$, lowering the equilibrium
  potential of a $10\,\mathrm{nm}$ graphite grain at $10^7\,\mathrm{K}$ by
  $\sim 40\%$.
- **Strongly photo-charged grains (AGN-lit gas, $eU \gg E_r$):** Backscattered
  electrons cannot overcome the positive potential, so $s \to 1 - e^{-a/l_e}$
  ($2\times$ WD01) smoothly over tens of volts.

:::{figure} ../../_static/electron_sticking/sticking.png
:name: fig-mpchg-sticking
:width: 100%
:alt: Electron sticking probability against impact energy for 1, 10, and 100 nm graphite and silicate grains under smooth and step models, and the capture factor of a 1.16 nm silicate grain against its potential at 10^4 K.

(a, b) Electron sticking probability $s(E)$ ({eq}`eq-mpchg-stick-smooth`) for a
neutral grain comparing `"smooth"` (solid) and `"step"` (dashed) for $1$, $10$,
and $100\,\mathrm{nm}$ graphite and silicate grains. (c) Thermal capture factor
`stick_n` (relative to WD01's $s_e$) of a $1.16\,\mathrm{nm}$ silicate grain
versus grain potential at $10^4\,\mathrm{K}$; markers show the equilibrium
potential in an AGN-lit cell ($3\,\mathrm{pc}$ from $10^{46}\,\mathrm{erg\,s^{-1}}$),
where `"step"` pins the grain at $E_s$ and narrows $\sigma_Z$ from $8.1$ to
$3.4$ charges, whereas `"smooth"` maintains $\sigma_Z = 7.6$.
:::

:::{admonition} Choice: Smooth electron sticking (`"smooth"`) vs. `"step"` and `"wd01"`
:class: calima-choice

The legacy `"step"` option switches discontinuously from $s_e$ to $1$ (minus
transmission) at the {cite:t}`mpchg-WeingartnerDraine2006` escape-length break
$E_s$ ($164\,\mathrm{eV}$ for graphite, $211\,\mathrm{eV}$ for silicate), which
doubles capture abruptly when $eU$ crosses $E_s$ and artificially pins
photo-charged grains to the break ({numref}`fig-mpchg-sticking`c). CALIMA
therefore adopts `"smooth"` ({eq}`eq-mpchg-stick-smooth`) as the default for
WDB06 tables, while retaining `"step"` and `"wd01"` (constant $s_e$ at all
energies) for sensitivity comparisons.
:::

### Charge balance

Allowed integer charges span from the autoionisation floor
$Z_{\rm min} = \lfloor -U_{\rm ait}\,(a/\text{Å})/14.4 \rfloor$ up to the
photoionisation ceiling {eq}`eq-mpchg-zmax` (`shared_physics.py:284-306`,
`dust_charging.py:604`):

$$
Z_{\rm max} = \left\lfloor \frac{(h\nu_{\rm max} - W)(a/\text{Å})/14.4 + 0.5 - 0.3\,\text{Å}/a}{1 + 0.3\,\text{Å}/a} \right\rfloor,
$$ (eq-mpchg-zmax)

where $U_{\rm ait} = 3.9 + 0.12\,(a/\text{Å}) + 2/(a/\text{Å})\,\mathrm{eV}$
for graphite and $2.5 + 0.07\,(a/\text{Å}) + 8/(a/\text{Å})\,\mathrm{eV}$ for
silicate, and $h\nu_{\rm max}$ is the highest photon energy in the radiation
field. A bisection locates a reference charge $Z_{\rm ref}$
(`dust_charging.py:656-666`), after which the active window doubles in width
until $P < 10^{-4}$ at both boundaries (`dust_charging.py:786`). Detailed
balance between adjacent charge states is then solved in log space via
{eq}`eq-mpchg-detbal` (`dust_charging.py:1023-1066`):

$$
\frac{P(Z+1)}{P(Z)} = \frac{R_{\rm pe}(Z) + J_{\rm ion}(Z)}{J_e(Z+1)},
$$ (eq-mpchg-detbal)

yielding the mean charge $\langle Z \rangle = \sum_Z Z\,P(Z)$ and charge
dispersion $\sigma_Z = [\sum_Z (Z - \langle Z \rangle)^2 P(Z)]^{1/2}$
(`dust_charging.py:1084-1086`).

The uniform-ISRF charging tables described below instead use the full
{cite:t}`mpchg-WeingartnerDraine2006` charge balance of `rt_group_charging`
with $\mathrm{H^+}$ at $n(\mathrm{H^+}) = n_e$ (`charging_isrf_tables.py:66`).
Those tables also exist for THEMIS amorphous carbon (`cm20`, `ac`, `ach`, and
tracked-hydrogen `acx`); see {doc}`charging-cm20`, which also documents the
gas-electron secondary energy threshold shared across all materials.

## Dust photoelectric heating and recombination cooling

For each charge state $Z$, the photoelectric heating power
[$\mathrm{erg\,s^{-1}}$] deposited into the gas is
(`dust_photoelectric_heating.py:317-319`, `344`):

$$
\Gamma_{\rm pe}(Z) = \int Y\,\frac{I_E}{E}\,C_{\rm abs}\,\frac{\int E'\,f_E(E')\,\mathrm{d}E'}{y_2}\,\mathrm{d}E
 \;+\; [Z < 0]\int \sigma_{\rm pd}\,\frac{I_E}{E}\,(E - E_{\rm pd} + E_{\rm min})\,\mathrm{d}E,
$$ (eq-mpchg-gpe)

where the photoelectron kinetic-energy distribution is parabolic,
$f_E(E') = 6(E' - E_{\rm low})(E_{\rm high} - E') / (E_{\rm high} - E_{\rm low})^3$
(`dust_photoelectric_heating.py:533`), integrated analytically following
{cite:t}`mpchg-WeingartnerDraine2001` (`dust_photoelectric_heating.py:209-226`).
The gas cooling rate per charge state from thermal electron capture is
(`dust_photoelectric_heating.py:1052`):

$$
\Lambda_{\rm rec}(Z) = \pi a^2 n_e s_e \left(\frac{8 k_{\rm B} T}{\pi m_e}\right)^{1/2} \tilde{\lambda}\!\left(\frac{Z}{-1}, \tau\right) k_{\rm B} T,
$$ (eq-mpchg-lrec)

with the DS87 energy-weighted focusing factor $\tilde{\lambda}$ from
`shared_physics.py:96-105`. Grains at $Z_{\rm min}$ additionally cool the gas
via autoionisation at the rate
$\pi a^2 n_e P(Z_{\rm min}) v_e \tilde{J}\,{\rm EA}(Z_{\rm min})$ without $s_e$
(`dust_photoelectric_heating.py:1063-1064`). Total grain-averaged rates are
$\sum_Z P(Z)\,\Gamma_{\rm pe}(Z)$ and $\sum_Z P(Z)\,\Lambda_{\rm rec}(Z)$ from
{eq}`eq-mpchg-gpe`–{eq}`eq-mpchg-lrec` (`dust_charging.py:1145-1146`).

Rather than tabulating from `dust_charging.py`, CALIMA exports uniform-ISRF
charging tables (`dust_charging_isrf_data/dust_charging_isrf_<bin>.dat`) via
`export_dust_charging_isrf` (`models/dust_charge/charging_isrf_tables.py`).
Each table is generated from the bin's RT-group table using the WDB06 charge
balance of `rt_group_charging` under the {cite:t}`mpchg-Mathis1983` ISRF scaled
to $G_0$ Habing in $6\text{–}13.6\,\mathrm{eV}$ (`rt_group_charging.py:221-226`)
with $n(\mathrm{H^+}) = n_e$. Because every rate scales linearly with $G_0$ or
$n_e$, a single table at $G_0 = 1$ serves arbitrary $G_0$ via $x = n_e / G_0$.
On 161 points of $\log_{10} T \in [1, 9]$ and 161 points of
$\log_{10} x \in [-8, 8]$ (`charging_isrf_tables.py:42-43`), each node stores
$\langle Z \rangle$, $\sigma_Z$, $\ln\Gamma_1$ (with $\Gamma = G_0 \Gamma_1$),
$\lambda_1$ (with $\Lambda = n_e \sqrt{T}\,\lambda_1$, net recombination
cooling including autoionisation, which can be negative), $\ln D_j$ for
impactor charges $j \in \{-1, +1, +2, +3\}$ ({eq}`eq-mpchg-coulomb` averaged
over the exact $P(Z)$), and $\ln\alpha_i$ for the ten ions in `RECOMB_IONS`
(`charging_isrf_tables.py:64-77`). `isrf_lookup` interpolates bilinearly in
$(\log_{10} T, \log_{10} x)$ with clamping at the grid edges
(`charging_isrf_tables.py:140-155`). RAMSES reads these tables under
`charging_model='WDB06isrf'` (using the $\ln\alpha_i$ planes only when
`dust_ion_recombination` is enabled).

## Grain-assisted ion recombination

The grain-assisted recombination rate coefficients $\alpha_i$
[$\mathrm{cm^3\,s^{-1}}$ per grain] for singly charged ions in `RECOMB_IONS`
(H, He, C, N, O, Ne, Mg, Si, S, Fe) are evaluated from the WDB06 charge balance
in `rt_group_charging`. `GroupChargingTable._recombination` sums
$P(Z)\,\pi a^2 (8 k_{\rm B} T / \pi m_i)^{1/2} \tilde{J}(Z, \tau)$ over all
charge states at or below the "case A" threshold of
{cite:t}`mpchg-WeingartnerDraine2001`—the largest $Z$ satisfying
${\rm IP}(a, Z) \le {\rm IP}(X)$ (`recombination_thresholds`,
`rt_group_charging.py:256-266`, `538-547`; wide distributions use
`_recombination_fit`). RAMSES computes $\alpha_i$ on the fly under
`charging_model='WDB06rt'` and interpolates it from the uniform-ISRF tables
under `charging_model='WDB06isrf'`.

## Coulomb factor and solver usage

`models/dust_charge/Coulomb_enhancement.py` averages the
{cite:t}`mpchg-WeingartnerDraine1999` point-charge Coulomb factor over a grain
charge distribution (`cmp_D_WD99`, `Coulomb_enhancement.py:29-48`, along with
Gaussian approximations). For a grain of charge $Z$ and an impinging gas ion of
charge $Z_i$, the per-state focusing factor is (`Coulomb_enhancement.py:39-43`):

$$
B(Z, Z_i) = \begin{cases}
e^{-Z Z_i e^2 / (a k_{\rm B} T)}, & Z Z_i > 0, \\
1 - \dfrac{Z Z_i e^2}{a k_{\rm B} T}, & Z Z_i < 0, \\
1 + \left(\dfrac{\pi Z_i^2 e^2}{2 a k_{\rm B} T}\right)^{1/2}, & Z = 0.
\end{cases}
$$ (eq-mpchg-coulomb)

No offline export stage calls `Coulomb_enhancement.py` directly. In the legacy
one-moment Python solver, `solvers/dust_init.py:516-517` loads each bin's
uniform-ISRF table via `solvers/table_io.py`, and `_get_coulomb_D`
(`solvers/dust_rates.py:138-170`) retrieves the exact $P(Z)$-averaged $D_j$
from {eq}`eq-mpchg-coulomb` for $j \in \{-1, +1, +2, +3\}$ (falling back to
$B(\langle Z \rangle, Z_i)$ otherwise). However, nothing in the legacy solver
calls `_get_coulomb_D`: `accretion_rate` instead applies a fixed per-bin
multiplier $E_C$ ({numref}`tbl-mpchg-coulomb-ec`, following
{cite:t}`mpchg-Dubois2024`) whenever $T < 2\times 10^4\,\mathrm{K}$ or
$n_{\rm H} > 10\,\mathrm{cm^{-3}}$ (`solvers/dust_rates.py:268`, `314-326`).
By contrast, the two-moment GSD solver uses full hybrid Coulomb focusing from
the WDB06 charge distribution; see {doc}`/physics/gsd/charging-and-disruption`
and {doc}`/physics/gsd/growth-and-composition`.

:::{table} Fixed per-bin Coulomb enhancement factors $E_C$ used by `accretion_rate` in the legacy one-moment solver ({cite:t}`mpchg-Dubois2024`).
:name: tbl-mpchg-coulomb-ec

| Bin | $E_C$ |
|---|---:|
| Graphite, $a > 0.05\,\mu\mathrm{m}$ | $10^{-5}$ |
| Silicate, $a < 0.05\,\mu\mathrm{m}$ | $10$ |
| All others | $1$ |

:::

## Legacy PAH photoelectric heating

`models/PAH_charge/PAH_photoelectric_heating.py` implements a four-state
($Z \in \{-1, 0, +1, +2\}$) model following {cite:t}`mpchg-Berne2022` for a PAH
with $N_{\rm C}$ carbon atoms and effective spherical radius
$a = (N_{\rm C}/468)^{1/3}\,\mathrm{nm}$ (`PAH_photoelectric_heating.py:894`).
(For CALIMA's modern molecule-resolved PAH photophysics and charge balance, see
{doc}`/physics/pah-photophysics/photoionisation` and
{doc}`/physics/pah-photophysics/charge-balance`.) The ionisation potential is
${\rm IP}(Z) = 3.9\,\mathrm{eV} + [e/(4\pi\varepsilon_0)][(Z + \tfrac{1}{2})/a + (Z+2)(0.03\,\mathrm{nm})/a^2]$
for $Z \neq -1$ and $6.0\,\mathrm{eV}$ for $Z = -1$
(`PAH_photoelectric_heating.py:187-189`)
{cite:p}`mpchg-WeingartnerDraine2001,mpchg-Wenzel2020`, with piecewise-linear
photoionisation yields $Y(E)$ (`221-246`). Photodetachment/photoionisation rates $k$, injected photoelectron power
$P_{\rm inj}$, and absorbed power $P_{\rm abs}$ are evaluated via
{eq}`eq-mpchg-pah-rates` (`548`, `586`, `604`, `899-918`):

$$
k = 2\pi\!\int_{\rm IP}^{13.6\,\mathrm{eV}} Y\sigma\frac{I}{E}\,\mathrm{d}E, \qquad
P_{\rm inj} = 2\pi\!\int_{\rm IP}^{13.6\,\mathrm{eV}} (E - {\rm IP})\,Y\sigma\frac{I}{E}\,\mathrm{d}E, \qquad
P_{\rm abs} = 2\pi\!\int^{13.6\,\mathrm{eV}} \sigma I\,\mathrm{d}E,
$$ (eq-mpchg-pah-rates)

where $I$ is in $\mathrm{W\,m^{-2}\,eV^{-1}}$ and $\sigma$ in $\mathrm{m^2}$;
$k$ is converted to $\mathrm{s^{-1}}$ via $6.2415\times 10^{18}\,\mathrm{eV\,J^{-1}}$
and powers to $\mathrm{erg\,s^{-1}}$ via $10^7$ (`985-992`). Neutral and cation
$P_{\rm inj}$ values are multiplied by a kinetic-energy partition factor of
$0.46$ {cite:p}`mpchg-Brechignac2014` (`81`, `912-913`).

Two electron-capture prescriptions are selectable via `attach_model`
(`PAH_photoelectric_heating.py:293-343`):

- **`Berne`:** Electron attachment follows {cite:t}`mpchg-Carelli2013`,
  $2.74\times 10^{-9}(T/300)^{0.11}e^{1.12/T}\,\mathrm{cm^3\,s^{-1}}$, and
  cation recombination is
  $1.28\times 10^{-10} N_{\rm C}\sqrt{T}\,[1 + \phi(1 + Z)]$ with
  $\phi = 1.85\times 10^5 / (T\sqrt{N_{\rm C}})$.
- **`Tielens`:** Attachment is
  $1.3\times 10^{-7}\sqrt{N_{\rm C}}\,\mathrm{cm^3\,s^{-1}}$
  {cite:p}`mpchg-Tielens2005` and recombination is
  $1.3\times 10^{-6}\sqrt{N_{\rm C}}\sqrt{300/T}\,\mathrm{cm^3\,s^{-1}}$
  {cite:p}`mpchg-Tielens2021`.

`four_state_charge_fractions` solves nearest-neighbour detailed balance
($f_{-1} k_{\rm det} = f_0 k_{\rm att} n_e$,
$f_Z k_{{\rm pe},Z} = f_{Z+1} k_{{\rm rec},Z+1} n_e$) for the charge fractions
$f_Z$, outputting $P_{\rm inj} = \sum_Z f_Z P_{{\rm inj},Z}$,
$P_{\rm abs} = \sum_Z f_Z P_{{\rm abs},Z}$, the photoelectric efficiency
$\epsilon = P_{\rm inj} / P_{\rm abs}$, and recombination cooling assuming
$\tfrac{3}{2} k_{\rm B} T$ per captured electron (`982-997`). The exporter does
not rescale the radiation field: $G_0$ is the unscaled integral
$2\pi\int_{5.17}^{13.6} I\,\mathrm{d}E / (1.68\times 10^{-6})$ (`886`), and the
charging parameter $\gamma = G_0\sqrt{T}/n_e$ is swept by varying $n_e$ at a
single fixed $T$ ($1000\,\mathrm{K}$ in the default configuration, `1632`).

## Gas–grain collisional cooling

`export_collisional_cooling`
(`models/dust_gas_collisions/dust_collisional_cooling.py:1986`) tracks each
impinging gas projectile of energy $E$ through a chord of up to $\tfrac{4}{3}a$
and computes the deposited energy $E_{\rm dep}(E)$ (`505`). Ion stopping
combines screened-Coulomb nuclear stopping {cite:p}`mpchg-Matsunami1980` with
electronic stopping (`510-513`); electron stopping fits tabulated stopping
powers, using {cite:t}`mpchg-Joy1995` for carbonaceous grains (`2116-2137`).
Grain charge enters solely as a potential shift $E \to E + \phi$ (`1071`,
`1229`). The tabulated cooling coefficient is (`1063`, `1087`, `2178`, `2237`):

$$
H(T, \phi) = \left(\frac{32}{\pi m}\right)^{1/2} \pi a^2 (k_{\rm B} T)^{1/2} k_{\rm B} \cdot \frac{1}{2}\int_0^\infty x^2 e^{-x} \frac{E_{\rm dep}(x k_{\rm B} T + \phi)}{x k_{\rm B} T + \phi}\,\mathrm{d}x,
$$ (eq-mpchg-hcoll)

where $m$ is the projectile mass and $x = E / (k_{\rm B} T)$. Because the
reader forms the heating rate per grain as $n\,H(T, \phi)\,(T - T_d)$
(`dust_collisional_cooling.py:2451-2455`), $H$ has physical units of
$\mathrm{erg\,cm^3\,s^{-1}\,K^{-1}}$ (even though the exported file header
states $\mathrm{erg\,cm^3\,s^{-1}}$, line 2187).

## Exported tables

{numref}`tbl-mpchg-exports` summarises all charging, photoelectric-heating, and
collisional-cooling tables produced by the offline exporters.

:::{table} Offline charging, photoelectric-heating, and collisional-cooling tables exported by `pycalima.models`.
:name: tbl-mpchg-exports

| Directory / file | Exporter | Contents | Read by |
|---|---|---|---|
| `dust_charging_isrf_data/dust_charging_isrf_<bin>.dat` | `export_dust_charging_isrf` | 4 `#` lines; `version nT nX nQ a` (version 2; $a$ in $\mathrm{cm}$, checked by RAMSES); $\log_{10} T$; $\log_{10}(n_e/G_0)$; 18 planes of $n_T \times n_X$: $\langle Z \rangle$, $\sigma_Z$, $\ln\Gamma_1$, $\lambda_1$, $\ln D_{-1}$, $\ln D_{+1}$, $\ln D_{+2}$, $\ln D_{+3}$, and $\ln\alpha_i$ [$\mathrm{cm^3\,s^{-1}}$ per grain] for the ten `RECOMB_IONS` (H, He, C, N, O, Ne, Mg, Si, S, Fe) | RAMSES (`charging_model='WDB06isrf'`); `solvers/dust_init.py:516` |
| `PAH_photoelectric_heating_data/peh_ISRF_<rad>_<opt>_<att>_<bin>.dat` | `export_PAH_photoelectric_heating_tables` | $\log\gamma$, $\log\epsilon$, $\log P_{\rm abs}$, $f_{-1}$, $f_0$, $f_1$, $f_2$ | None in the solver |
| `collisional_cooling_data/cooling_<bin>_Z_<Zi>` | `export_collisional_cooling_bins` | `nT nφ`; $\phi$ [$\mathrm{eV}$]; rows of $\log_{10} T$, $\log_{10} H$ ({eq}`eq-mpchg-hcoll`). `Z_0` is electrons; ions are H, He, C, N, O, Ne, Mg, Si, S, Fe | `models/dust_radiation/dust_emission.py:966` |

:::

## Validation

Verification of the charging and heating kernels spans limiting-regime tests,
external-code benchmarks, and coupled GSD checks:

- **Smooth electron sticking limits:** In cold gas, {eq}`eq-mpchg-stick-smooth`
  reproduces WD01's low-energy $s_e$ within $10^{-4}$ at $10^3\,\mathrm{K}$ and
  $5\times 10^{-3}$ at $10^4\,\mathrm{K}$ for neutral and negative grains; in
  strongly photo-charged AGN cells ({numref}`fig-mpchg-sticking`c), it
  eliminates the unphysical charge pinning and variance collapse ($\sigma_Z =
  3.4$ vs. $7.6$) caused by the legacy `"step"` prescription.
- **DustEM benchmark and THEMIS carbon:** End-to-end validation of the WDB06
  RT-group and uniform-ISRF tables against DustEM v4.3 (`ZDIST.RES`), including
  the gas-electron secondary energy threshold fix shared by every material, is
  documented on {doc}`charging-cm20`.
- **Coupled GSD and PAH photophysics:** Verification of the two-moment GSD
  charging tables, electrostatic disruption, and hybrid Coulomb focusing is
  documented on {doc}`/physics/gsd/charging-and-disruption`, while laboratory
  benchmarks for molecule-resolved PAH charging appear on
  {doc}`/physics/pah-photophysics/charge-balance`.

## References

```{bibliography}
:filter: docname in docnames
:keyprefix: mpchg-
:labelprefix: mpchg-
```
