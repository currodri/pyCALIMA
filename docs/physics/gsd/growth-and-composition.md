(gsd-growth-composition)=
# Growth and composition

This page documents CALIMA's multi-chain gas–grain exchange, shared-element competition,
effective carbon sticking and CO shielding, `a-C(:H)` hydrogenation and opt-in aliphatic
photolysis/chemisputtering, charge-balanced GEMS silicates with metallic ${\rm Fe^0}$
inclusions, the ISM iron and oxygen budgets, and composition-resolved stellar dust yields.
For the microphysics of tracked vs. equilibrium grain hydrogenation, see
{doc}`/physics/microphysics/grain-hydrogen` and {doc}`/physics/microphysics/carbon-optics`;
for molecular PAH hydrogenation ladders, see {doc}`/physics/pah-photophysics/hydrogenation`.

(gsd-multichain-accretion)=
## Multi-chain accretion and shared-element competition

In each cell substep, `pycalima.gsd.cell.update` runs gas–grain exchange last (after
collisions, Coulomb explosion, and sputtering/field emission) as the stiffest gas–dust
coupling. The growth law and all runtime knobs live in `exchange.GrowthOptions`
({numref}`tbl-gsdgro-options`), which validates that no option is set away from its
default where the selected law would ignore it (both `'effective'` and `'esmerian26'` are
accepted as default-like values of `sticking` under non-`'reactants'` laws).

:::{table} Runtime options in `pycalima.gsd.exchange.GrowthOptions` governing gas–grain accretion, sticking, ice gating, and CO shielding.
:name: tbl-gsdgro-options

| Option | Default | Allowed values / meaning |
|---|---|---|
| `law` | `'reactants'` | `'reactants'` (multi-element ion-focused), `'lebourlot12'` (RAMSES classic; {cite:t}`gsdgro-LeBourlot2012`), `'gd89'` (legacy parity; {cite:t}`gsdgro-GuhathakurtaDraine1989`) |
| `sticking` | `'effective'` | `'effective'` (calibrated carbon passivation), `'esmerian26'` ({cite:t}`gsdgro-Esmerian2026`), `'unity'`, `'constant'`, `'lebourlot12'` |
| `alpha` | `0.3` | Constant low-$T_d$ sticking in $(0, 1]$ (`sticking = 'constant'` only) |
| `scale` | `()` | Per-material multipliers `((name, f), ...)` on low-$T_d$ sticking (capped at 1; `'reactants'` only) |
| `ice` | `None` | `'bare'` ($s_{\rm ice} = s_{\rm ice,0} + (1 - s_{\rm ice,0}) f_{\rm bare}$), `'lebourlot12'` ($0.1 + 0.9 f_{\rm bare}$), `'none'`; `None` uses `LAW_ICE` |
| `s_ice0` | `0.0` | Relative sticking on ice in $[0, 1]$ (`ice = 'bare'` only; `0` = no growth on ice) |
| `co` | `'auto'` | `'auto'` (`n_CO` if provided, else `'dubois'`), `'cell'`, `'dubois'` (zero C for $n_{\rm H} > \text{co\_density}$; {cite:t}`gsdgro-Dubois2024`), `'none'` |
| `co_density` | `1e3` | Hydrogen density cut $[{\rm cm^{-3}}]$ for `'dubois'` / `'auto'` CO shielding |
| `cap` | `1e-7` | Rate cap $[{\rm s^{-1}}]$ on $(dM/dt)/M$ ($da/dt \le \text{cap}\cdot a/3$, `'lebourlot12'` only; `None` disables) |

:::

### Per-cell growth velocity (`CellLaw`)

For one composition in one cell, `exchange.CellLaw` evaluates the radial velocity
$da/dt(a; n_k) = n_k G_k(a) - E(a)$, where $n_k$ is the gas-phase number density of the
rate-limiting key element $k$. At each bin's area node $a_b^*$, the growth coefficient
for formula element $e$ (stoichiometry $\nu_e$, formula-unit volume $V_F = m_F / \rho$,
mean thermal speed $\bar{v}_e = \sqrt{8 k_{\rm B} T_{\rm gas} / (\pi m_e)}$) is

$$
G_{e,b} = \frac{V_F}{\nu_e}\,\alpha_{e,b}\,s_b\,\frac{\bar{v}_e}{4}\sum_z x_{e,z}\,D_{z,b},
$$ (eq-gsdgro-growth-coeff)

where:

- $\alpha_{e,b} = \alpha_e(T_{\rm gas}, T_{d,b})$ ramps log-linearly in $T_d$ across
  `[T_lo, T_hi]` from the low-$T_d$ sticking to `SublimationModel.condensation_alpha`
  (detailed balance at saturation);
- $s_b$ is the ice factor from `bare_fraction_h09` or `EffectiveIceModel`;
- $x_{e,z}$ are the normalised gas-phase ion-stage fractions (`stage_fractions`);
- $D_{z,b}$ are the Coulomb focusing factors from `precool` ({ref}`gsd-coulomb-focusing`;
  `'lebourlot12'` sets $D_{z,b} = 1$ and
  $\alpha_{e,b} = S_{\rm LB12}(T_{\rm gas}) = (1 + 10^{-4} T_{\rm gas}^{3/2})^{-1}$,
  {cite:t}`gsdgro-LeBourlot2012`).

In a multi-element grain, the scarcest arriving reactant bottlenecks stoichiometric
growth: under `'reactants'`, the rate-limiting key element is
$k = \arg\min_e \left[n_e \sum_b A_b G_{e,b}\right]$, where $A_b = \int_b a^2\,dN$ is the
bin's geometric area moment $[{\rm cm^2\,cm^{-3}}]$. When no area can stick or when there
are no grains, `CellLaw` falls back to RAMSES's `limit_rate` rule
$\arg\min_e [n_e / (\nu_e \sqrt{m_e})]$. Between area nodes, $G_k(a)$ is interpolated
log-log in $a$ and held constant beyond the end nodes.

Sublimation is evaluated per evaporating unit $V_{\rm evap} = V_F / N_{\rm u/F}$ (where
$N_{\rm u/F}$ is `GrowthData.units_per_formula`), with bulk vapour evaporation flux
$J_{\rm bulk}(T_d)$ and Kelvin constant $\theta_{\rm evap} = \theta (V_{\rm evap}/V_u)^{2/3}$
scaled from the vapour dataset's unit volume $V_u$ (`formula_unit_kelvin`, stored as
`CellLaw.theta_F`):

$$
\begin{aligned}
E_{\rm subl}(a) &= V_{\rm evap}\,J_{\rm bulk}(T_d(a))\,\exp\!\left(\min\!\left[\frac{\theta_{\rm evap}\,N_F^{-1/3}}{T_d(a)},\,700\right]\right), \\
N_F &= \max\!\left(\frac{4\pi a^3}{3 V_{\rm evap}},\,1\right),
\end{aligned}
$$ (eq-gsdgro-sublimation)

where $N_F$ is the number of evaporating formula units in a grain of radius $a$.
Sublimation ({eq}`eq-gsdgro-sublimation`) is skipped identically (`gated = True`) when
every bin satisfies $T_{d,b} < T_{\rm gate}$, where `sublimation_gate` solves for the
temperature at which a grain of `GATE_RADIUS = 1e-7` cm sublimates in `GATE_TIME = 10` Gyr.

### Effective carbon sticking and CO shielding

Raw molecular-dynamics chemisorption (`esmerian26_sticking`,
$\alpha_{\rm C} \approx 0.25$ at $T_{\rm gas} \sim 100\ {\rm K}$;
{cite:t}`gsdgro-Esmerian2026`) ignores FUV photolysis of newly formed aliphatic C–H
mantles, causing diffuse and translucent clouds to over-deplete gas-phase carbon well
below the dense-core ${\rm CO/C}$ budget observed by {cite:t}`gsdgro-Lacy2017`
({numref}`fig-gsdgro-carbon-sticking`). CALIMA's default `sticking = 'effective'` folds
that photolytic suppression into `materials.EFFECTIVE_CARBON_STICKING = 0.0022` below
`T_lo` while leaving `esmerian26_sticking` untouched for `Si`, `Mg`, `Fe`, and `O`.

:::{figure} ../../_static/gsd/03-growth/carbon_sticking_d2.png
:name: fig-gsdgro-carbon-sticking
:width: 100%
:alt: Gas-phase carbon and silicon depletion versus gas density after 100 Myr comparing effective carbon sticking with raw Esmerian+26 and unity sticking.

Left: gas-phase carbon depletion $\log_{10}(n_{\rm C}/n_{\rm C,\odot})$ after $100\ {\rm Myr}$
against $n_{\rm H}$ under `sticking = 'effective'` ($\alpha_{\rm C} = 0.0022$, solid blue),
raw {cite:t}`gsdgro-Esmerian2026` ($\alpha_{\rm C} \approx 0.25$, dashed red), and unity
sticking (dotted grey), compared with the {cite:t}`gsdgro-Lacy2017` dense-core ${\rm CO/C}$
band. Right: gas-phase silicon depletion is unchanged because non-carbon elements retain
`esmerian26_sticking`.
:::

To prevent double-subtracting CO across multiple C- and O-bearing chains, `cell.update`
calls `exchange.available_gas(gas, opt.growth, inputs.n_H, inputs.n_CO)` **once** before
Pass 2: in `'cell'` mode (or `'auto'` with `n_CO` present), $n_{\rm CO}$ is subtracted
from both `C` and `O`; in `'dubois'` mode ({cite:t}`gsdgro-Dubois2024`), `C` is zeroed
strictly for $n_{\rm H} > \text{co\_density} = 10^3\ {\rm cm^{-3}}$. After
`multi_chain_exchange`, the locked CO reservoir is restored identically via
`gas[e] = (gas[e] - avail_all[e]) + gas_new[e]`.

### Simultaneous multi-chain exchange and partner release

`exchange.multi_chain_exchange` partitions all exchanging chains into connected components
by shared formula elements (union-find):

- **Single-chain components** call `chain_exchange` directly (zero multi-chain overhead).
  Because backward Euler evaluates grain growth at the end-of-step gas density $n_k$, the
  residual $R(n_k) = n_k + X_{{\rm dust}, k}(n_k) - X_{{\rm tot}, k}$ (where
  $X_{{\rm dust}, k}$ is the key-element atoms locked in dust after the step) is strictly
  monotone in $n_k$ and guarantees $n_k \ge 0$ for any substep $\Delta t$. `_implicit_step`
  solves $R(n_k) = 0$ via `brentq` and, whenever $R(n_k) \notin [-\text{tol}, 0]$
  ($\text{tol} = \text{rtol}\,X_{{\rm tot}, k}$), refines the root by Illinois regula falsi
  on the $R \le 0$ side so gas stays non-negative without clamping. Non-key elements update
  stoichiometrically by $-\Delta M\,\text{per\_gram}_e$, raising `StepRejected` if any
  element falls below $-10^{-13}$ of its total. Ion-stage uptake is apportioned by
  `CellLaw.shares` (area-weighted flux share $x_z F_z / \sum_{z'} x_{z'} F_{z'}$) and
  settled across stages via `_settle`, while released atoms return in the existing stage
  fractions.
- **Multi-chain components** freeze each chain's key element, group active chains by key,
  and solve either one exact `_implicit_step` (when all active chains share a single key)
  or damped Newton (`max_sweeps = 30`, finite-difference $m \times m$ Jacobian with
  backtracking line search clipping $n_k \in [0, X_{{\rm tot}, k}]$) over the $m$ distinct
  key densities ($\le 4$ in practice), raising `StepRejected` if Newton fails to converge.
  Release $R_e$ and uptake $U_e$ across chains are accumulated separately before `_settle`,
  ensuring every stage stays non-negative and per-chain `d_stages` sum exactly to the
  component total. Any `StepRejected` restores every chain's snapshot. Multi-chain gas
  depletions across decoupled and coupled Fe-sharing configurations are compared in
  {numref}`fig-gsdgro-multichain-depletions`.

:::{figure} ../../_static/gsd/03-growth/multichain_depletions.png
:name: fig-gsdgro-multichain-depletions
:width: 100%
:alt: Multi-chain gas depletions of Si, Mg, Fe, and C versus gas density after 100 Myr for legacy coupled, 3-chain decoupled, and simultaneous Fe-sharing configurations.

$100\ {\rm Myr}$ gas-phase depletions $\log_{10}(n_X/n_{X,\odot})$ versus $n_{\rm H}$:
legacy 2-chain `a-C + O4MgSiFe` (left), 3-chain decoupled `a-C + Mg6Si5O16 + Fe` (middle),
and simultaneously coupled `a-C + O4MgSiFe + Fe` sharing Fe across silicate and
metallic-iron chains via `multi_chain_exchange` (right).
:::

Because an ion hitting a grain either sticks or undergoes grain-assisted recombination—never
both—`cell.release_fraction` scales each bin's grain-recombination rate in `precool` by
$1 - f_{{\rm stick}, e, b}$. Let
$F_e = n_e \bar{v}_e \sum_b A_b \alpha_{e,b} s_b \sum_z x_{e,z} D_{z,b}$ be the
cell-total area-weighted arrival flux (`CellLaw.element_fluxes`). For the key element $k$,
$f_{{\rm stick}, k, b} = \alpha_{k,b} s_b$; for every non-key partner $e$, stoichiometric
incorporation scales sticking by

$$
\lambda_e = \min\!\left(1,\,\frac{\nu_e}{\nu_k}\,\frac{F_k}{F_e}\right), \qquad f_{{\rm stick}, e, b} = \operatorname{clip}(\alpha_{e,b} s_b \lambda_e,\,0,\,1),
$$ (eq-gsdgro-partner-sticking)

guaranteeing the exact per-element, per-stage invariant
$\text{sticking} + \text{release} = \text{capture}$. Inside `precool`, a focused `CellLaw`
(`law_pre`) is passed directly so `precool` and `update` share the same key element and
focused fluxes; calling `release_fraction` standalone with `law=None` builds a
neutral-grain (`focus=None`, $D_z = 1$) `CellLaw` and falls back to `growth_stick`
($\lambda_e = 1$) when gas elements or `n_CO` are missing.

(gsd-ac-hydrogenation-processing)=
## `a-C(:H)` hydrogenation, optical band gap, and aliphatic carbon loss

### Hydrogenation balance and band gap (`hydrogen.py`)

Covalent `a-C(:H)` bins track their carbon-weighted hydrogen atom ratio $x = {\rm H/C}$
(distinct from ion-stage fractions $x_{e,z}$ in Eq. {eq}`eq-gsdgro-growth-coeff`). For
bulk material, the hydrogen atomic fraction $X_{\rm H} = x_{\rm bulk}/(1 + x_{\rm bulk})$
maps linearly to the optical band gap $E_g = 4.3\,X_{\rm H}\ {\rm eV}$
(`e_gap_of_bulk_x_h`, {cite:t}`gsdgro-Jones2012`); for a size bin (whose $x$ also includes
surface H), `BinHydrogen` tabulates $x(E_g)$ on `n_e = 49` gap nodes via `bin_h_per_c`
(`BinHydrogen.x_grid`) and inverts it by interpolation (`BinHydrogen.e_gap`). Each bin's
H/C ratio evolves under the laboratory UV-photolysis / H-re-hydrogenation balance:

$$
\frac{dx}{dt} = -k_{\rm UV}(x)\,(x - x_{\min}) + k_{\rm H}\,(x_{\max} - x),
$$ (eq-gsdgro-hc-balance)

where:

- **UV C–H cleavage:** $k_{\rm UV} = Y_{\rm CH}\,\Phi_{\rm abs,C}$ over
  `UV_RANGE_EV = (6.8, 13.6)` eV with `Y_CH = 0.02` bonds broken per absorbed photon
  ({cite:t}`gsdgro-Alata2014`; {cite:t}`gsdgro-Mate2014`; giving
  $\sigma_d = Y_{\rm CH}\sigma_{\rm abs,C} \approx 1.4 \times 10^{-19}\ {\rm cm^2}$),
  evaluated from RT photon groups by `k_uv_groups`;
- **H-atom re-hydrogenation:** $k_{\rm H} = \sigma_f(T_{\rm gas})\,n({\rm H\,I})\,v_{\rm H}/4$
  (`k_h`), with
  $\sigma_f(T_{\rm gas}) = \sigma_{f,300}\exp\!\left[-T_{\rm act}(T_{\rm gas}^{-1} - T_{\rm ref}^{-1})\right]$
  (`SIGMA_F = 1.9e-18` ${\rm cm^2}$, `T_ACT_K = 70.0` K, `T_REF_K = 300.0` K;
  {cite:t}`gsdgro-Mennella2002`, {cite:t}`gsdgro-Mennella2006`);
- **Lab bounds ($x_{\min}$ and $x_{\max}$):** UV processing stops at the bulk
  atomic-fraction floor `X_H_FLOOR = 0.05` ($E_{\rm floor} = 0.215\ {\rm eV}$), while
  H-atom addition saturates at the bulk ratio plateau `H_PER_C_PLATEAU = 0.65`
  ($E_{\rm plateau} = 1.69\ {\rm eV}$); `BinHydrogen` maps both limits onto the bin's
  `x_grid` as `x_min` and `x_max`;
- **Equilibrium lookup:** `equilibrium_gap` brackets the steady root of Eq.
  {eq}`eq-gsdgro-hc-balance` on the 49 gap nodes and refines it with 6 Illinois regula
  falsi steps for RAMSES `precool`.

### Opt-in aliphatic carbon loss (`ac_processing.py`)

When explicit carbon erosion is enabled on a carbon composition
(`Composition.ac_processing = ACProcessingModel(...)`; default `None`, with
`ACProcessingModel.rho` defaulting to $1.6\ {\rm g\,cm^{-3}}$ independently of `grid.rho`),
`ACProcessingModel.erosion_speed` computes a radial erosion speed
$E_{\rm tot} = E_{\rm phot} + E_{\rm chem} \ge 0$. Because incident H atoms penetrate only
an outer aliphatic skin of thickness $d_{\rm skin} = 1.5\ {\rm nm}$
({cite:t}`gsdgro-Mennella2002`, {cite:t}`gsdgro-Mennella2006`),
`hydrogen.skin_fraction(a_cm, d_skin=1.5e-7)` gives the H-active volume fraction:

$$
f_{\rm skin}(a) = 1 - \max\!\left(1 - \frac{d_{\rm skin}}{a},\,0\right)^3,
$$ (eq-gsdgro-fskin)

which equals $1$ for $a \le d_{\rm skin}$ (whole nano-grain active) and approaches
$3 d_{\rm skin}/a$ for $a \gg d_{\rm skin}$ (active carbon column saturates at
$d_{\rm skin}$).

- **UV photolysis ({cite:t}`gsdgro-Alata2014`, {cite:t}`gsdgro-Alata2015`):**
  `fuv_flux_photolysis` integrates the optically thin $6.8\text{–}13.6\ {\rm eV}$ flux
  $F_{\rm UV}$ (RT groups $+$ {cite:t}`gsdgro-Mathis1983` background; zero when
  `dark=True`), giving $k_{\rm UV,skin} = Y_{\rm CH}\,\sigma_{\rm C,UV}\,F_{\rm UV}$
  (`sigma_c_uv = 7.0e-18` ${\rm cm^2/C}$). Local skin equilibrium (`skin_equilibrium_h`,
  between `X_MIN_BULK = 0.05/0.95` and `X_MAX_BULK = 0.65`) yields the H-cleavage
  throughput
  $R_{\rm H,loss} = \frac{k_{\rm UV,skin} k_{\rm H}}{k_{\rm UV,skin} + k_{\rm H}}(x_{\max} - x_{\min})$.
  With ${\rm CH_4/H_2} = 0.03$, each cleaved H atom removes
  $b_{\rm C} = 0.03 / 2.12 \approx 0.0142$ C atoms (lower bound; $0.014\text{–}0.03$
  including ${\rm C_2}$ hydrocarbons), so

  $$
  E_{\rm phot}(a) = \frac{a}{3}\,f_{\rm skin}(a)\,b_{\rm C}\,R_{\rm H,loss}\,f_{\rm bare}(a) \xrightarrow{a \gg d_{\rm skin}} d_{\rm skin}\,b_{\rm C}\,R_{\rm H,loss}\,f_{\rm bare}(a),
  $$ (eq-gsdgro-ephot)

  where $f_{\rm skin}(a)$ is given by Eq. {eq}`eq-gsdgro-fskin` and $f_{\rm bare}(a)$ is
  the ice-free surface fraction.
- **H-atom chemical sputtering (opt-in, default `eta_chem = 0.0`):** when
  $\eta_{\rm chem} > 0$, {cite:t}`gsdgro-Mennella2003` chemical erosion shares the
  $70\ {\rm K}$ activation barrier with `hydrogen.sigma_f`:

  $$
  E_{\rm chem}(a) = \frac{m_{\rm C}}{\rho}\,\eta_{\rm chem}\,\frac{\sigma_f(T_{\rm gas})}{\sigma_{f,300}}\,\frac{n({\rm H\,I})\,v_{\rm H}}{4}\,f_{\rm bare}(a),
  $$ (eq-gsdgro-echem)

  where $m_{\rm C}$ is the carbon atomic mass and $v_{\rm H}$ is the mean thermal speed of
  atomic hydrogen.

`ACProcessingModel.make_callable` passes $E_{\rm tot}(a)$ directly into
`CellLaw(..., E_extra=...)`, where it adds to $E(a)$ inside the single backward-Euler
exchange step (eliminating operator-splitting error when growth and erosion nearly cancel).
{numref}`fig-gsdgro-ac-processing` compares Eq. {eq}`eq-gsdgro-ephot` against raw
{cite:t}`gsdgro-Esmerian2026` carbon accretion across CNM, WNM, and PDR conditions.

:::{admonition} Choice: Effective carbon sticking vs. explicit `ACProcessingModel` guard
:class: calima-choice

For fast galaxy simulations, CALIMA's default `sticking = 'effective'`
(`EFFECTIVE_CARBON_STICKING = 0.0022`) parameterises FUV photolytic passivation of
aliphatic carbon mantles in a single constant ({numref}`fig-gsdgro-carbon-sticking`).
When explicit skin photolysis and chemisputtering ({eq}`eq-gsdgro-ephot`–{eq}`eq-gsdgro-echem`)
are enabled via `ACProcessingModel`, `CellLaw.__init__` raises `ValueError` if `E_extra`
is combined on a carbon-bearing grain with `law='reactants', sticking='effective'` or with
`law='lebourlot12'`, unless `allow_effective_with_extra_loss=True`
(`ACProcessingModel.allow_effective`) is set explicitly—preventing accidental
double-counting of carbon suppression.
:::

:::{figure} ../../_static/gsd/03-growth/ac_processing_rates.png
:name: fig-gsdgro-ac-processing
:width: 100%
:alt: Explicit a-C(:H) UV photolysis erosion speed versus raw Esmerian+26 carbon growth speed and their ratio across CNM, WNM, and PDR conditions.

Left: skin-limited UV photolysis erosion speed $E_{\rm phot}(a)$ (Eq. {eq}`eq-gsdgro-ephot`,
solid, saturating for $a \gg d_{\rm skin} = 1.5\ {\rm nm}$) compared with raw
{cite:t}`gsdgro-Esmerian2026` carbon accretion speed (dashed) across CNM, WNM, and PDR
conditions. Right: ratio $E_{\rm phot}(a)/G_{\rm raw}$ exceeding unity everywhere for
$b_{\rm C} = 0.0142$, demonstrating why UV-irradiated aliphatic mantles cannot grow net
carbon without shielding.
:::

(gsd-gems-and-oxygen)=
## Charge-balanced GEMS silicates, deep Fe depletion, and the ISM oxygen budget

### Charge-balanced GEMS stoichiometry and 3-scalar inventory (`silicate_gems.py`)

`pycalima.gsd.silicate_gems` is a standalone module (not yet wired into `cell.update`)
that models amorphous silicate mantles of formula
$({\rm Mg}_{x_{\rm Mg}}\,{\rm Fe}^{2+}_{y_{\rm Fe,ox}})\,{\rm Si}\,{\rm O}_{2+x_{\rm Mg}+y_{\rm Fe,ox}}$
plus embedded metallic iron nanoinclusions $y_{\rm Fe,met}\,{\rm Fe}^0$ (GEMS;
{cite:t}`gsdgro-Jones2013`; {cite:t}`gsdgro-Westphal2019`; {cite:t}`gsdgro-Rogantini2020`).
Unlike {cite:t}`gsdgro-Jager2026` independent element caps (which allow
${\rm Mg + Fe} > 2\,{\rm Si}$ cation excess and hyper-oxidation) or unconstrained
per-element accretion, `solve_gems_stoichiometry` enforces three exact algebraic
invariants from the arrival fluxes $(J_{\rm Si}, J_{\rm Mg}, J_{\rm Fe}, J_{\rm O})$
across five regimes (`'cation_limited'`, `'olivine_capped'`, `'oxygen_limited'`,
`'si_oxygen_limited'`, and `'no_growth'` when $J_{\rm Si} = 0$ or $J_{\rm O} = 0$):

1. **Cation bound:** $0 \le x_{\rm Mg} + y_{\rm Fe,ox} \le 2$, spanning silica
   ${\rm SiO_2}$ ($0$), pyroxene ($1$), and olivine ($2$). Setting
   $x_0 = J_{\rm Mg}/J_{\rm Si}$ and $y_0 = f_{\rm ox}\,J_{\rm Fe}/J_{\rm Si}$ (default
   $f_{\rm ox} = 0.35$), $x_0 + y_0 \le 2$ gives `'cation_limited'`, while $x_0 + y_0 > 2$
   scales both cations proportionally by $2/(x_0 + y_0)$ (`'olivine_capped'`).
2. **Exact valence charge balance:** $z_{\rm O} \equiv 2 + x_{\rm Mg} + y_{\rm Fe,ox}$
   identically (zero unbonded O). When $J_{\rm O}/J_{\rm Si} < 2 + x_{\rm Mg} + y_{\rm Fe,ox}$,
   cations scale down to $J_{\rm O}/J_{\rm Si} - 2$ (`'oxygen_limited'`); for
   $J_{\rm O}/J_{\rm Si} \le 2$, $x_{\rm Mg} = y_{\rm Fe,ox} = 0$ and O limits
   ${\rm SiO_2}$ formation directly with $J_{\rm Si,eff} = J_{\rm O}/2$
   (`'si_oxygen_limited'`).
3. **GEMS ${\rm Fe^0}$ volume cap:** remaining arriving Fe
   ($J_{\rm Fe} - y_{\rm Fe,ox} J_{\rm Si,eff}$) enters metallic inclusions capped at
   $f_{\rm vol,Fe} \le f_{\rm vol,Fe,max}$ (default $0.15$, matching observed $5\text{–}15\%$
   GEMS FeNi/FeS volume):

   $$
   y_{\rm met,cap} = \frac{f_{\rm vol,Fe,max}}{1 - f_{\rm vol,Fe,max}}\,\frac{V_{\rm sil}\,\rho_{\rm Fe}}{m_{\rm Fe}},
   $$ (eq-gsdgro-ymet-cap)

   where $V_{\rm sil} = m_{\rm sil} / \rho_{\rm host}$ is the silicate host formula-unit
   volume using `silicate_host_density` (`RHO_SIO2 = 2.20`, `RHO_MG_OLIV = 3.27`,
   `RHO_FE_OLIV = 4.39`, and `RHO_FE = 7.87` ${\rm g\,cm^{-3}}$) and $m_{\rm Fe}$ is the
   iron atomic mass.

:::{admonition} Background: Why charge balance prevents hyper-oxidation in $\alpha$-enhanced gas
:class: calima-extra

Independent per-element accretion caps allow ${\rm Mg + Fe}$ to exceed the olivine
stoichiometric limit of $2\,{\rm Si}$ in $\alpha$-enhanced environments (reaching
$3.5\text{–}4$ cations per Si, {numref}`fig-gsdgro-gems-stoichiometry`, right), implying
unphysical unbonded oxygen or excess metal oxide. Enforcing $x_{\rm Mg} + y_{\rm Fe,ox} \le 2$
and $z_{\rm O} \equiv 2 + x_{\rm Mg} + y_{\rm Fe,ox}$ guarantees exact valence neutrality
while routing excess Fe into volume-capped metallic ${\rm Fe^0}$ inclusions via Eq.
{eq}`eq-gsdgro-ymet-cap`.
:::

:::{figure} ../../_static/gsd/03-growth/gems_stoichiometry.png
:name: fig-gsdgro-gems-stoichiometry
:width: 100%
:alt: Charge-balanced GEMS stoichiometry versus O/Si arrival flux ratio and comparison of the cation bound against Jager+26 independent caps in alpha-enhanced gas.

Left: instantaneous mantle atoms per Si ($x_{\rm Mg}$, $y_{\rm Fe,ox}$, $y_{\rm Fe,met}$,
and $z_{\rm O} \equiv 2 + x_{\rm Mg} + y_{\rm Fe,ox}$) versus $J_{\rm O}/J_{\rm Si}$ for
$f_{\rm ox} = 0.35$, $f_{\rm vol,Fe} \le 0.15$ ({eq}`eq-gsdgro-ymet-cap`). Right: oxidised
cations per Si in $\alpha$-enhanced gas ($J_{\rm Mg}/J_{\rm Si}$ up to 5), showing GEMS
saturating strictly at the olivine bound $2$ with proportional Fe scaling while
{cite:t}`gsdgro-Jager2026` independent element caps exceed $2$ (up to $3.5\text{–}4$).
:::

To conserve all four elements (`Si`, `Mg`, `Fe`, `O`) to machine precision across
alternating growth and sputtering/sublimation without adding per-bin hydro tracers,
`GEMSInventory` stores just **3 bulk scalars** per silicate chain per cell—$(x_{\rm Mg}, y_{\rm Fe,ox}, y_{\rm Fe,met})$,
with $z_{\rm O}$ fixed by charge balance. `gems_growth_step` runs a two-pass update:
Pass 1 evaluates reference arrival fluxes $J_e$ and solves `GEMSStoichiometry`; Pass 2
builds a charge-balanced `CellLaw` pinned at `key = 'Si'` (or `'O'` in
`'si_oxygen_limited'`), advances via `chain_exchange`, and mixes the accreted mantle into
`GEMSInventory` via `record_growth` (or returns bulk inventory atoms via `return_to_gas`
if $\Delta M < 0$).

### Deep Fe depletion and the ISM oxygen budget

Because metallic Fe inclusions inside GEMS are volume-capped at $\le 15\%$
({eq}`eq-gsdgro-ymet-cap`) and neutral MRN iron grains ($D_z = 1$) accrete too slowly,
neither alone reproduces the deep ISM iron depletions
($[{\rm Fe/H}]_{\rm gas} \approx -1.0$ to $-2.2\ {\rm dex}$) measured by
{cite:t}`gsdgro-Jenkins2009` over a $50\ {\rm Myr}$ CNM lifetime. As shown in
{numref}`fig-gsdgro-fe-depletion`, a free-flying metallic Fe nanoparticle population
($a \le 10\ {\rm nm}$) enhanced by Coulomb focusing ($D_z \approx 6$) closes the Fe
depletion gap while leaving Mg and Si within their observed bands.

:::{figure} ../../_static/gsd/03-growth/fe_depletion_mechanisms.png
:name: fig-gsdgro-fe-depletion
:width: 100%
:alt: 50 Myr CNM gas depletions of O, Mg, Si, and Fe for neutral MRN Fe, charged nano-Fe, and GEMS silicates compared to Jenkins (2009) bands.

$50\ {\rm Myr}$ CNM depletions of O, Mg, Si, and Fe against {cite:t}`gsdgro-Jenkins2009`
$F_* \in [0.2, 1]$ bands (grey): neutral MRN Fe ($D_z = 1$, blue), charged free-flying
nano-Fe ($a \le 10\ {\rm nm}$, $D_z = 6$, orange), and GEMS silicates with $D_z = 1$
(green) and $D_z = 6$ (red). Only charged nano-Fe drives Fe depletion into the observed
diffuse-ISM range.
:::

In the CALIMA oxygen-budget diagnostic ($490\ {\rm ppm}$ solar O;
{cite:t}`gsdgro-Asplund2009`; {numref}`fig-gsdgro-oxygen-budget`), refractory GEMS
silicates lock only $\sim 21\%$ of cosmic O. Adding oxidised iron (`iron_oxide`, ${\rm FeO}$,
and olivine ${\rm Fe^{2+}}$) raises this to $\sim 28\%$, oxygenated carbonaceous mantles
(`ac_o_mantle`, ${\rm C_4O}$ with ${\rm O/C} = 0.25$) bring the refractory$+$organic total
to $\sim 35\%$ (inside {cite:t}`gsdgro-Jenkins2009`'s $30\text{–}65\%$ diffuse/translucent
band), and dense-phase ${\rm CO}$ plus water ice reach $\sim 68\%$.

:::{figure} ../../_static/gsd/03-growth/oxygen_budget.png
:name: fig-gsdgro-oxygen-budget
:width: 100%
:alt: Cumulative solar oxygen locked across GEMS silicates, FeO/olivine, a-C:H:O mantles, and CO plus water ice, with implied gas-phase oxygen depletion.

Left: cumulative fraction of solar oxygen ($490\ {\rm ppm}$, {cite:t}`gsdgro-Asplund2009`)
locked in GEMS silicates, oxidised ${\rm FeO}$/olivine, `ac_o_mantle` (${\rm C_4O}$), and
${\rm CO}$ $+$ water ice against the {cite:t}`gsdgro-Jenkins2009` diffuse/translucent
missing-O band ($30\text{–}65\%$). Right: corresponding gas-phase oxygen depletion
$[{\rm O/H}]_{\rm gas}$.
:::

(gsd-stellar-yields)=
## Composition-resolved stellar dust yields and nucleation seeding

`pycalima.gsd.stellar_yields` provides zero-external-data parameterisations mapping
single-star ejecta onto CALIMA's three refractory chains (`carbon`, `mg_silicate`, `iron`)
as a frozen `StellarDustYield(m_carbon, m_silicate, m_iron, channel, a_char_cm)` (using
solar reference $Z_\odot = 0.014$):

- **Post-reverse-shock CCSNe (`ccsn_dust_yield(M_star, Z=0.014, f_surv=0.15)`):** active
  for $M_\star \in [8, 40]\ M_\odot$ (parameterised against
  {cite:t}`gsdgro-BianchiSchneider2007`; {cite:t}`gsdgro-Marassi2019`;
  {cite:t}`gsdgro-SchneiderMaiolino2024`). Pre-reverse-shock dust mass ramps linearly as
  $m_{\rm pre} = 0.15 + 0.75\min\!\left((M_\star - 8)/22,\,1\right)\ M_\odot$ with weak
  metallicity modulation ($z_{\rm fac} = \operatorname{clip}(Z / Z_\odot, 0, 1)$):
  $f_{\rm sil} = 0.55 + 0.05 z_{\rm fac}$, $f_{\rm carb} = 0.30 - 0.05 z_{\rm fac}$,
  $f_{\rm Fe} = 0.15$. The scalar survival fraction `f_surv` (clipped to $[0, 1]$; typical
  literature range $0.01\text{–}0.5$, default $0.15$) multiplies all three masses equally,
  while `a_char_cm` stores fixed metadata suggesting characteristic post-RS seeding radii
  ($100\ {\rm nm}$ carbon, $80\ {\rm nm}$ Mg-silicate, $60\ {\rm nm}$ iron).
- **AGB stars (`agb_dust_yield(M_star, Z=0.014)`):** active for $M_\star \in [1, 8]\ M_\odot$
  ({cite:t}`gsdgro-FerrarottiGail2006`; {cite:t}`gsdgro-Zhukovska2008`), split into three
  metallicity-dependent regimes with `a_char_cm` metadata of $100\ {\rm nm}$ (carbon,
  silicate) and $50\ {\rm nm}$ (iron):
  - low-mass O-rich AGB ($1 \le M_\star < M_{c,\rm lo}$): silicate and iron yields scaling
    linearly with uncapped $Z/Z_\odot$ (jumping discontinuously to zero at
    $M_\star = M_{c,\rm lo}$);
  - carbon-star window ($M_{c,\rm lo} \le M_\star \le M_{c,\rm hi}$, where
    $M_{c,\rm lo} = 1.25 + 0.25\min(Z/Z_\odot, 1)$ and
    $M_{c,\rm hi} = 3.5 + 0.5\min(Z/Z_\odot, 1)\ M_\odot$): pure carbon dust scaling as
    $0.4 + 0.6\min(Z/Z_\odot, 1)$ ($2.5\times$ variation with $Z$) and peaking at the
    midpoint $(M_{c,\rm lo} + M_{c,\rm hi})/2$ ($2.375\ M_\odot$ at $Z = 0$, $2.75\ M_\odot$
    at $Z \ge Z_\odot$);
  - hot-bottom-burning O-rich AGB ($M_{c,\rm hi} < M_\star \le 8\ M_\odot$): silicate and
    iron scaling linearly with uncapped $Z/Z_\odot$.
- **IMF integration (`imf_integrated_yields`):** integrates both channels over a
  {cite:t}`gsdgro-Kroupa2001` IMF ($m^{-1.3}$ on $[0.08, 0.5]\ M_\odot$, $m^{-2.3}$ on
  $[0.5, 100]\ M_\odot$) to give dust mass per unit stellar mass formed
  ({numref}`fig-gsdgro-stellar-yields`, left).
- **Arbitrary-grid seeding (`seed_chain_moments(grid, rho_dust, a_0_cm, sigma=0.5, n_sub=32)`):**
  projects a log-normal nucleation or post-reverse-shock size distribution
  $dn/d\ln a \propto \exp[-(\ln(a/a_0))^2 / (2\sigma^2)]$ onto any `MassGrid`
  ({numref}`fig-gsdgro-stellar-yields`, right), renormalising so $\sum_i M_i = \rho_{\rm dust}$
  to machine precision (if the discrete in-grid mass integral underflows to $\le 0$, e.g.
  when the distribution lies entirely outside the grid, mass is deposited into the nearest
  edge bin at geometric mean mass) and clipping $N_i$ to enforce strict bin realizability
  $m_{L,i} \le M_i/N_i \le m_{R,i}$.

:::{figure} ../../_static/gsd/03-growth/stellar_yields.png
:name: fig-gsdgro-stellar-yields
:width: 100%
:alt: Kroupa-IMF-weighted CCSN and AGB dust yields versus metallicity and log-normal post-RS CCSN seeding on 8-bin and 16-bin mass grids.

Left: {cite:t}`gsdgro-Kroupa2001`-IMF-weighted CCSN ($f_{\rm surv} = 0.15$, solid) and AGB
(dashed) dust yields per $M_\odot$ of stars formed versus $Z/Z_\odot$; CCSN yields
dominate at low $Z$ while AGB silicate and carbon yields rival CCSNe near $Z \gtrsim Z_\odot$.
Right: `seed_chain_moments` projection of a post-RS CCSN log-normal ($a_0 = 80\ {\rm nm}$,
$\sigma = 0.5$) onto 8-bin and 16-bin grids, conserving total mass and bin realizability
identically.
:::

(gsd-growth-approximations)=
## Approximations and open questions

:::{admonition} Approximations and open questions in growth and composition
:class: calima-open

- **Frozen key element per substep:** `multi_chain_exchange` holds each chain's
  rate-limiting key element fixed over a substep; if a partner element would be exhausted
  or Newton fails to converge, `StepRejected` forces RTZ to halve the substep.
- **CO shielding and partner release:** without explicit `n_CO`, `co = 'dubois'` applies
  a hard density cut ($n_{\rm H} > 10^3\ {\rm cm^{-3}}$) to gas-phase carbon only;
  standalone `release_fraction(..., law=None)` evaluates partner-release fluxes at
  $D_z = 1$ (unlike `precool`, which passes its focused `CellLaw`).
- **Standalone bulk GEMS inventory:** `silicate_gems.py` is currently standalone (not yet
  wired into `cell.update`), tracks 3 bulk scalars per silicate chain per cell rather than
  per-bin or core–mantle radial stoichiometry, and pins `grid.rho` (reporting
  `area_bias = (rho_grid / rho_eff)^(2/3)` as a diagnostic).
- **Compact stellar yields:** `ccsn_dust_yield` and `agb_dust_yield` provide smooth
  analytical parameterisations (with uniform scalar `f_surv` and a discontinuity at
  $M_{c,\rm lo}$) rather than full stellar-evolution grid tables, intended for fast
  sub-grid seeding onto arbitrary GSD grids.
:::

## Validation

CALIMA's growth, hydrogenation, GEMS, and yield modules are validated against laboratory
measurements, ISM depletion observations, and exact conservation invariants:

1. **Dense-core carbon budget and laboratory `a-C(:H)` rates:** Calibrating
   `EFFECTIVE_CARBON_STICKING = 0.0022` keeps $100\ {\rm Myr}$ gas-phase carbon depletions
   consistent with the {cite:t}`gsdgro-Lacy2017` dense-core ${\rm CO/C}$ band
   ({numref}`fig-gsdgro-carbon-sticking`), while explicit `ACProcessingModel` reproduces
   the laboratory UV-photolysis and H-hydrogenation rates of {cite:t}`gsdgro-Alata2014`,
   {cite:t}`gsdgro-Alata2015`, {cite:t}`gsdgro-Mate2014`, and
   {cite:t}`gsdgro-Mennella2002`–{cite:t}`gsdgro-Mennella2006`
   ({numref}`fig-gsdgro-ac-processing`).
2. **ISM Fe and O depletion bands:** Charged free-flying metallic Fe nanoparticles
   ($D_z \approx 6$) drive $50\ {\rm Myr}$ CNM iron depletion into the observed
   {cite:t}`gsdgro-Jenkins2009` $F_* \in [0.2, 1]$ band while keeping Mg and Si within
   observational bounds ({numref}`fig-gsdgro-fe-depletion`), and combining GEMS silicates,
   ${\rm FeO}$/olivine, and `ac_o_mantle` accounts for $\sim 35\%$ of cosmic O
   ({cite:t}`gsdgro-Asplund2009`) inside {cite:t}`gsdgro-Jenkins2009`'s $30\text{–}65\%$
   diffuse/translucent range ({numref}`fig-gsdgro-oxygen-budget`).
3. **Exact stoichiometric and mass conservation:** `multi_chain_exchange` and
   `GEMSInventory` conserve every shared element (`Si`, `Mg`, `Fe`, `O`, `C`) and ion
   stage to machine precision without clamping ({numref}`fig-gsdgro-multichain-depletions`,
   {numref}`fig-gsdgro-gems-stoichiometry`), `release_fraction` enforces
   $\text{sticking} + \text{release} = \text{capture}$ identically via Eq.
   {eq}`eq-gsdgro-partner-sticking`, and `seed_chain_moments` preserves total seeded dust
   mass and bin realizability $m_{L,i} \le M_i/N_i \le m_{R,i}$ across arbitrary grids
   ({numref}`fig-gsdgro-stellar-yields`).

## Related pages

- {ref}`gsd-physics` — multi-chain operator ordering and bin-convergence benchmarks.
- {ref}`gsd-materials-registry` — `GrowthData` stoichiometry, built-in `MATERIALS`, and `register_material`.
- {ref}`gsd-mie-emt` — Maxwell–Garnett optical properties of GEMS silicate $+$ metallic Fe$^0$ inclusions (`gems_nk`, `gems_per_gram`).
- {ref}`gsd-coulomb-focusing` — hybrid Coulomb focusing $D_z$ driving deep Fe depletion on small grains.
- {ref}`gsd-thermal-sublimation` — `sublimation_gate` and $E_{\rm subl}$ entering `CellLaw`.
- {ref}`gsd-effective-ice` — per-bin bare fraction $f_{\rm bare}$ gating refractory accretion (`ice_factor`) and sharing the gas-phase O budget.
- {doc}`/physics/microphysics/grain-hydrogen`, {doc}`/physics/microphysics/carbon-optics`, and {doc}`/physics/pah-photophysics/hydrogenation` — microphysics of grain and PAH hydrogenation.

## References

```{bibliography}
:filter: docname in docnames
:keyprefix: gsdgro-
:labelprefix: gsdgro-
```
