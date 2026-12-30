(gsd-ice-stochastic)=
# Water-ice mantles and stochastic thermal spikes

In cold, shielded interstellar gas, water-rich ice mantles condense onto grain surfaces, suppressing refractory metal
accretion on the coated surface while raising the surface energy that governs grain–grain coagulation. On
nanometre-scale grains ($a \lesssim 2$–$5\,\mathrm{nm}$, depending on grain material and radiation field), however, a
$1\,\mathrm{nm}$ silicate grain contains only $\sim 360$ atoms, so absorbing a single optical or FUV photon transiently
heats it by hundreds of K above the $\sim 100\,\mathrm{K}$ water-ice sublimation threshold and prevents mantle build-up
even where larger grains at the same equilibrium temperature $T_{\rm d}$ are fully iced.

CALIMA's GSD ice pipeline splits this problem into two RAMSES-ready modules with zero extra hydrodynamical tracers and
zero ad-hoc tuning parameters:

1. **Offline single-photon thermal-spike yields** (`pycalima.gsd.spikes`, `CODE D9`): precomputes a compact
   $28 \times 20$ table $\Delta N(a, E_\gamma)$ of H$_2$O molecules desorbed per absorbed photon by integrating the
   evaporative-cooling ODE in internal-energy space, plus a 1-D {cite:t}`gsdice-Mathis1983` ISRF background rate per
   unit Habing field $G_0$.
2. **Per-cell effective equilibrium ice mantles** (`pycalima.gsd.ice`, `ICE-I0`–`I3`): balances per-bin oxygen
   accretion against FUV/CR-UV photodesorption (`CODE D5`), equilibrium thermal sublimation, and stochastic thermal
   spikes in consistent total-area ($4\pi a^2$) units, closing the gas-plus-ice oxygen budget analytically for one or
   multiple dust chains. The resulting per-bin bare fraction $f_{{\rm bare}, i} \in [0, 1]$ feeds refractory accretion
   (`pycalima.gsd.exchange`) and icy coagulation kernel blending (`blend_icy_kernels`).

## Symbol conventions

- $a$ [cm]: grain radius; $N_a = \frac{4}{3}\pi a^3 n_{\rm atom}$ is the number of constituent atoms in the grain
  (where $n_{\rm atom}$ [cm$^{-3}$] is the atomic number density of the solid).
- $T_{\rm gas}, T_{\rm d}, T_{\rm eff}$ [K]: gas kinetic temperature, equilibrium dust temperature, and Klots
  microcanonical effective temperature during a thermal spike.
- $U$ [erg]: grain vibrational internal energy; $E_\gamma$ [eV] (converted to erg internally): absorbed photon energy;
  $E_{\rm b}$ [erg]: H$_2$O binding energy ($E_{\rm b}/k_{\rm B} = 4800\,\mathrm{K}$, where $k_{\rm B}$ is Boltzmann's
  constant).
- $N_{\rm s} = 10^{15}\,\mathrm{cm}^{-2}$: surface binding-site density; $N_{\rm surf} = 4\pi a^2 N_{\rm s}$: molecules
  in one full monolayer; $n_{\mathrm{H}_2\mathrm{O}, i}$: H$_2$O monolayers in bin $i$.
- $F_{{\rm acc}, i}, F_{{\rm des,th}, i}, F_{{\rm des,spike}, i}$ (per bin) and $F_{\rm des,phot}$ (bin-independent)
  [molecules cm$^{-2}$ s$^{-1}$]: fluxes normalised per **total** grain surface area $4\pi a^2$.
- $A_i = 4\pi a_i^2 N_i$ [cm$^2$ cm$^{-3}$]: total grain surface area per unit volume in bin $i$;
  $n_{\rm O,tot}, n_{\rm O,gas}$ [cm$^{-3}$]: total available (non-CO) and remaining gas-phase oxygen density.
- $f_{{\rm bare}, i} \in [0, 1]$: ice-free surface fraction of bin $i$; $\gamma$ [erg cm$^{-2}$]: surface energy for
  coagulation thresholds.

(gsd-thermal-spikes)=
## Single-photon thermal-spike desorption (`CODE D9`)

Implemented in `pycalima/gsd/spikes.py`, the thermal-spike module replaces a per-cell stochastic $P(T)$ matrix solver
with a precomputed 2-D yield table $\Delta N(a, E_\gamma)$ [molecules per absorbed photon] at full monolayer coverage
($\theta = 1$). All thermal and optical inputs are drawn from published material models.

### Material heat capacities and IR cooling (`ThermalMaterial`)

`get_thermal_material(material, e_gap=0.1, ir_power_per_gram=None)` constructs and caches a `ThermalMaterial` on a
400-point logarithmic temperature grid $T \in [3, 5000]\,\mathrm{K}$ (`_T_GRID`). Per-atom heat capacities
$c_{\rm atom}(T)$ (`per_atom_heat_capacity`) follow three material families (parameters in
{numref}`tbl-gsdice-materials`):

- **Silicate** (`silicate`, `mg_silicate`): {cite:t}`gsdice-DraineLi2001` (Eq. 11) hybrid Debye model,
  $c_{\rm atom}(T)/k_{\rm B} = 2\,D_2(500\,\mathrm{K}/T) + D_3(1500\,\mathrm{K}/T)$ (2-D Debye function $D_2$ at
  $\Theta_1 = 500\,\mathrm{K}$ with weight $2/3$, 3-D Debye function $D_3$ at $\Theta_2 = 1500\,\mathrm{K}$ with weight
  $1/3$, Dulong–Petit limit $3 k_{\rm B}$).
- **Carbonaceous** (`carbon`, `graphite`, `themis_ac`): harmonic a-C(:H) model
  (`carbon_heat_capacity.per_atom(T, e_gap)`, default band gap $E_{\rm g} = 0.1\,\mathrm{eV}$; see
  {doc}`/physics/microphysics/carbon-optics`), with $n_{\rm atom} = \rho / (\bar{m}_{\rm atom}(E_{\rm g})\,m_{\rm u})$,
  where $\rho$ is the bulk solid density, $\bar{m}_{\rm atom}$ is the mean atomic mass in amu, and $m_{\rm u}$ is the
  atomic mass unit.
- **Metallic iron** (`iron`): 3-D Debye model $c_{\rm atom}(T)/k_{\rm B} = 3\,D_3(470\,\mathrm{K}/T)$.

:::{table} Material parameters for `ThermalMaterial` in `pycalima.gsd.spikes` (bulk density $\rho$, atomic number density $n_{\rm atom}$, reference IR opacity $\kappa_{100}$ at $100\,\mu\mathrm{m}$, opacity slope $\beta$, and minimum grid radius $a_{\min}$).
:name: tbl-gsdice-materials

| Material key | $\rho$ [g cm$^{-3}$] | $n_{\rm atom}$ [cm$^{-3}$] | $\kappa_{100}$ [cm$^2$ g$^{-1}$] | $\beta$ | $a_{\min}$ [nm] |
|---|---:|---:|---:|---:|---:|
| `silicate` | 3.50 | $8.58\times 10^{22}$ | 30.0 | 2.0 | 0.35 |
| `mg_silicate` | 3.21 | $8.58\times 10^{22}$ | 30.0 | 2.0 | 0.35 |
| `carbon` / `themis_ac` | 1.60 | from $E_{\rm g}$ | 30.0 | 2.0 | 1.06 |
| `graphite` | 2.24 | from $E_{\rm g}$ | 30.0 | 2.0 | 1.06 |
| `iron` | 7.87 | $8.49\times 10^{22}$ | 20.0 | 2.0 | 0.35 |

:::

A finite grain has $3 N_a - 6 = 3(N_a - 2)$ vibrational modes, so `ThermalMaterial.enthalpy(a, T)` scales the
cumulatively integrated per-atom enthalpy $u_{\rm atom}(T) = \int_0^T c_{\rm atom}(T')\,dT'$ by
$N_{\rm eff} = \max(N_a - 2, 1)$:

$$
U(a, T) = \max(N_a - 2, 1)\,u_{\rm atom}(T),
$$ (eq-gsdice-enthalpy)

and `ThermalMaterial.temperature(a, U)` inverts {eq}`eq-gsdice-enthalpy` by linear interpolation. Radiative cooling in
the Rayleigh limit is integrated once on a 160-point logarithmic grid $\lambda \in [1, 3000]\,\mu\mathrm{m}$
(`_LAM_IR`) with $\kappa(\lambda) = \kappa_{100}(100\,\mu\mathrm{m}/\lambda)^\beta$ (overridable via
`ir_power_per_gram`):

$$
P_{\rm IR}(a, T) = \frac{4}{3}\pi a^3\,p_{\rm IR,vol}(T), \qquad
p_{\rm IR,vol}(T) = 4\pi \rho \int_{1\,\mu\mathrm{m}}^{3000\,\mu\mathrm{m}}
  \kappa(\lambda)\,B_\lambda(T)\,d\lambda,
$$ (eq-gsdice-pir)

where $B_\lambda(T)$ is the Planck function per unit wavelength and $p_{\rm IR,vol}(T)$ is the volumetric IR cooling
power [${\rm erg\,cm^{-3}\,s^{-1}}$].

### Evaporative-cooling ODE and Klots $T_{\rm eff}$ (`desorption_yield_ode`)

After absorbing a photon of energy $E_\gamma$ from equilibrium temperature $T_{\rm eq}$ (default $15\,\mathrm{K}$), the
grain jumps to $U_0 = U(a, T_{\rm eq}) + E_\gamma$ (peak temperature $T_{\rm peak} = T(a, U_0)$, shown in
{numref}`fig-gsdice-spike-peak`) and cools by simultaneous IR emission and H$_2$O evaporation:

$$
\frac{dU}{dt} = -P_{\rm IR}(a, T) - E_{\rm b}\,N_{\rm ice}\,k_{\rm evap}(T_{\rm eff}),
\qquad
\frac{dN_{\rm ice}}{dt} = -N_{\rm ice}\,k_{\rm evap}(T_{\rm eff}),
$$ (eq-gsdice-evap-time)

starting from a full monolayer $N_{\rm ice}(t=0) = N_{\rm surf} = 4\pi a^2 N_{\rm s}$. Desorption uses the
{cite:t}`gsdice-Hollenbach2009` (Table 1) water-ice constants ($E_{\rm b}/k_{\rm B} = 4800\,\mathrm{K}$, attempt
frequency $\nu_0 = 2.6\times 10^{12}\,\mathrm{s}^{-1}$, $N_{\rm s} = 10^{15}\,\mathrm{cm}^{-2}$) evaluated at the
{cite:t}`gsdice-Klots1989` finite-bath temperature—the microcanonical grain temperature partway through losing one
binding energy $E_{\rm b}$:

$$
T_{\rm eff}(U) = T\!\left(a, \max\!\left(U - \frac{E_{\rm b}}{2},\, 0\right)\right),
\qquad
k_{\rm evap}(T_{\rm eff}) = \nu_0 \exp\!\left(-\frac{E_{\rm b}}{k_{\rm B} T_{\rm eff}}\right).
$$ (eq-gsdice-klots)

Changing variables from time $t$ to internal energy $U$ eliminates time-domain stiffness and converts
{eq}`eq-gsdice-evap-time` into a single bounded ODE:

$$
\frac{dN_{\rm ice}}{dU} =
  \frac{k_{\rm evap}(T_{\rm eff})\,N_{\rm ice}}
       {P_{\rm IR}(a, T) + E_{\rm b}\,k_{\rm evap}(T_{\rm eff})\,N_{\rm ice}}
  \in \left[0,\, \frac{1}{E_{\rm b}}\right].
$$ (eq-gsdice-evap-u)

:::{admonition} Why the energy-domain ODE guarantees energy conservation without stiffness
:class: calima-extra

Because $dN_{\rm ice}/dU \in [0, 1/E_{\rm b}]$ everywhere in {eq}`eq-gsdice-evap-u`, integrating from $U_0$ down to
$U_{\rm lo} = U(a, T_{\rm lo})$ with $T_{\rm lo} = \max(T_{\rm eq}, E_{\rm b}/(100 k_{\rm B}))$ analytically guarantees
$0 \le \Delta N \le \min(4\pi a^2 N_{\rm s},\, E_\gamma / E_{\rm b})$—since $E_{\rm b} \approx 0.41\,\mathrm{eV}$, a
$10\,\mathrm{eV}$ photon can remove at most $\sim 24$ molecules. `desorption_yield_ode` integrates
{eq}`eq-gsdice-evap-u` with 128 midpoint-RK2 steps (`n_steps=128`) on a grid uniform in $\ln T$, resolving the Arrhenius
factor equally across all temperatures. It returns $0$ immediately whenever $E_\gamma \le E_{\rm b}/2$,
$E_{\rm b}/(k_{\rm B} T_{\rm eff,max}) > 120$, or $T_{\rm peak} \le T_{\rm lo}$ ($48\,\mathrm{K}$ for default H$_2$O,
safe because $k_{\rm evap} \lesssim 10^{-31}\,\mathrm{s}^{-1}$ below $48\,\mathrm{K}$).
:::

:::{figure} ../../_static/gsd/06-ice-spikes/spike_peak_and_yield.png
:name: fig-gsdice-spike-peak
:width: 100%
:alt: Single-photon peak temperatures from 15 K for silicate, amorphous carbon, and metallic iron across photon energies 2 to 30 eV.

Single-photon peak temperatures $T_{\rm peak}(a, E_\gamma)$ from $T_{\rm eq} = 15\,\mathrm{K}$ ({eq}`eq-gsdice-enthalpy`)
for silicate {cite:p}`gsdice-DraineLi2001`, amorphous carbon ($E_{\rm g} = 0.1\,\mathrm{eV}$), and metallic iron across
photon energies $2$–$30\,\mathrm{eV}$. Depending on material and photon energy, grains below $a \approx 2$–$5\,\mathrm{nm}$
exceed the $T_{\rm ice} \sim 100\,\mathrm{K}$ sublimation threshold on single UV absorptions while larger grains remain
cold.
:::

### Yield table and runtime flux

`SpikeYieldTable.build` tabulates $\Delta N(a, E_\gamma)$ on a default $28 \times 20$ log-spaced grid covering
$a \in [a_{\min}, 30\,\mathrm{nm}]$ and $E_\gamma \in [E_{\min}, 100\,\mathrm{eV}]$ with $E_{\min} = 1\,\mathrm{eV}$—a
compact **4.48 kB** ($4480\,\mathrm{B}$) footprint per material. It records a skip-gate radius `a_cut` (largest grid
radius with $\Delta N > 10^{-12}$ across all $E_\gamma$) so larger grains are skipped in $O(1)$ time, and precomputes
the 1-D {cite:t}`gsdice-Mathis1983` ISRF desorption rate per grain per unit Habing field, $R_{{\rm Mathis}, 1}(a)$
(`rate_per_G0` [molecules s$^{-1}$ grain$^{-1}$ per unit $G_0$], integrated over $1$–$13.6\,\mathrm{eV}$ on 64
log-spaced points and normalised to $u_{\rm Hab} = 5.29\times 10^{-14}\,\mathrm{erg\,cm}^{-3}$ over
$6$–$13.6\,\mathrm{eV}$).

At runtime, `SpikeYieldTable.desorption_flux` sums local RT photon groups of number density $N_g$ [photons cm$^{-3}$]
and mean energy $E_g$ [eV] (travelling at reduced speed of light $c_{\rm red}$ [cm s$^{-1}$]) and any Mathis background
$G_{0,\mathrm{bg}}$ using bilinear interpolation in $(\ln a, \ln E_\gamma)$ (`yield_molecules`):

$$
F_{\rm spike}(a) = \frac{1}{4\pi a^2}\left[
  \sum_{g:\,E_g \ge E_{\min}} \pi a^2 Q_{\rm abs}(a, E_g)\,c_{\rm red} N_g\,\Delta N(a, E_g)
  + G_{0,\mathrm{bg}}\,R_{{\rm Mathis}, 1}(a)
\right],
$$ (eq-gsdice-fspike)

where $Q_{\rm abs}(a, E_g)$ is the grain absorption efficiency. When `dark=True` or $a > a_{\rm cut}$,
`desorption_flux` returns $0$. Inside `equilibrium_ice`, the field driving the Mathis background term depends on the
radiative inputs: when no RT photon groups are passed (`photons=None`), the cell's own `G0` drives
$R_{{\rm Mathis}, 1}(a)$; when RT photon groups are passed, only `G0_bg` drives the background term; when `dark=True`,
spikes are identically zero.

The absorption efficiency $Q_{\rm abs}(a, E_\gamma)$ defaults to the Rayleigh–geometric fallback `_default_qabs`,
$Q_{\rm abs} = \min(1,\, a E_\gamma / \hbar c)$, and can be wired to full Mie / optical-constant tables via
`optics.qabs_callable(material, f_vol_fe=0.0)`. Passing `q_abs_fn` at `SpikeYieldTable.build` time updates both
`rate_per_G0` and the stored callable; passing a per-call `q_abs_fn` to `desorption_flux` overrides only the RT-group
sum (`rate_per_G0` keeps the build-time $Q_{\rm abs}$). The cell path (`EffectiveIceModel` and `equilibrium_ice_multi`)
uses only the build-time callable.

:::{figure} ../../_static/gsd/06-ice-spikes/spike_vs_full_PT.png
:name: fig-gsdice-spike-vs-pt
:width: 100%
:alt: Validation of SpikeYieldTable against a full Guhathakurta and Draine (1989) stochastic P(T) matrix solver.

Validation of the single-photon `SpikeYieldTable` ({eq}`eq-gsdice-fspike`) against a full
{cite:t}`gsdice-GuhathakurtaDraine1989` stochastic $P(T)$ matrix solver. *Left:* H$_2$O desorption rate per surface site
versus ISRF intensity $G_0$ for $a = 1, 2.5, 5\,\mathrm{nm}$; in the single-photon regime ($G_0 \lesssim 10^2$), the
compact table matches full $P(T)$ closely. *Right:* $P(T)$ at $G_0 = 1$ versus $G_0 = 10^4$, showing multi-photon pileup
that lifts $2.5$–$5\,\mathrm{nm}$ grains above the linear single-photon rate in intense PDR fields where FUV
photodesorption already clears the mantle.
:::

(gsd-effective-ice)=
## Effective per-bin water-ice mantles (`ICE-I0`–`I3`)

Implemented in `pycalima/gsd/ice.py` (building on the smooth {cite:t}`gsdice-Hollenbach2009` baseline `ICE-I0` /
`CODE D5` in `pycalima/gsd/exchange.py`), the ice module progresses through three layers:

- **`ICE-I1` (`TrackedIceModel`)**: pyCALIMA-only per-bin ODE reference evolving $n_{\mathrm{H}_2\mathrm{O}, i}(t)$
  with exact oxygen conservation to measure equilibration timescales.
- **`ICE-I2` (`equilibrium_ice`, `EffectiveIceModel`, `equilibrium_ice_multi`)**: zero-extra-tracer steady-state model
  with closed-form single- or multi-chain oxygen budget closure.
- **`ICE-I3` (`ice_pair_gamma`, `blend_icy_kernels`)**: physics-derived icy coagulation surface-energy blend across
  bare–bare, bare–ice, and ice–ice contacts.

### Per-bin steady-state flux balance (`IceParams`, `IceState`, `equilibrium_ice`)

All fluxes in `equilibrium_ice` are expressed per **total** grain surface area $4\pi a^2$ [molecules cm$^{-2}$ s$^{-1}$]
using the constants in `IceParams` and returned in `IceState`:

$$
\begin{aligned}
F_{{\rm acc}, i} &= n_{\rm O,gas}\,k_{{\rm acc}, i},
  & k_{{\rm acc}, i} &= \frac{1}{4}\,s_{\rm O}(T_{\rm gas}, T_{{\rm d}, i})\,v_{\rm O}(T_{\rm gas}), \\
F_{\rm des,phot} &= \frac{1}{4}\,G_{0,\mathrm{eff}}\,F_0\,Y_{\rm pd},
  & F_{{\rm des,th}, i} &= N_{\rm s}\,\nu_0 \exp\!\left(-\frac{E_{\rm b}}{k_{\rm B} T_{{\rm d}, i}}\right),
\end{aligned}
$$ (eq-gsdice-fluxes)

with oxygen thermal speed $v_{\rm O}(T_{\rm gas}) = 3624.65\,\sqrt{T_{\rm gas}}\,\mathrm{cm\,s}^{-1}$ (`H09_V_O`,
computed with $m_p$ rather than $m_{\rm u}$ for RAMSES parity), reference FUV flux
$F_0 = 10^8\,\mathrm{photons\,cm}^{-2}\,\mathrm{s}^{-1}$, photodesorption yield $Y_{\rm pd} = 3\times 10^{-3}$
{cite:p}`gsdice-Oberg2009` ($F_0 Y_{\rm pd} = 3\times 10^5$), and smooth {cite:t}`gsdice-HollenbachMcKee1979` (Eq. 3.7)
O sticking (`hm79_o_sticking`):

$$
s_{\rm O}(T_{\rm gas}, T_{\rm d}) =
  \left[1 + 0.4\sqrt{\frac{T_{\rm gas} + T_{\rm d}}{100\,\mathrm{K}}}
        + 0.2\,\frac{T_{\rm gas}}{100\,\mathrm{K}}
        + 0.08\left(\frac{T_{\rm gas}}{100\,\mathrm{K}}\right)^2\right]^{-1}.
$$ (eq-gsdice-hm79)

The bin-independent photodesorption flux in {eq}`eq-gsdice-fluxes` uses the effective Habing field (`CODE D5`,
{cite:t}`gsdice-PrasadTarafdar1983`; {cite:t}`gsdice-Shen2004`):

- **CR-UV floor:** `G0_cr_base` defaults to $G_{0,\mathrm{CR,ref}} = 10^{-4}$ Habing (or the passed `G0_cr`). When
  cosmic-ray ionisation rate `zeta_cr` ($\zeta_{\rm CR}$) is supplied, it is scaled linearly as
  $G_{0,\mathrm{CR,eff}} = G_{0,\mathrm{CR,base}}(\zeta_{\rm CR}/\zeta_{\rm CR,ref})$ with
  $\zeta_{\rm CR,ref} = 10^{-16}\,\mathrm{s}^{-1}$; otherwise `G0_cr_base` is used directly.
- **Dark versus illuminated cells:** $G_{0,\mathrm{eff}} = G_{0,\mathrm{CR,eff}}$ when `dark=True`, and
  $G_{0,\mathrm{eff}} = G_0 + G_{0,\mathrm{CR,eff}}$ otherwise.

Adding the thermal-spike flux $F_{{\rm des,spike}, i} = F_{\rm spike}(a_i)$ from {eq}`eq-gsdice-fspike` gives the total
desorption flux $F_{{\rm des}, i} = F_{\rm des,phot} + F_{{\rm des,th}, i} + F_{{\rm des,spike}, i}$ and unconstrained
coverage $n_{\mathrm{H}_2\mathrm{O}, i} = F_{{\rm acc}, i} / F_{{\rm des}, i}$. Because each H$_2$O monolayer implies
two total mantle monolayers (`layers_per_h2o` $= \lambda_{\rm ice} = 2.0$, `H09_LAYERS`), the Poisson ice-free surface
fraction is

$$
f_{{\rm bare}, i} = \exp\!\left(-\lambda_{\rm ice}\,n_{\mathrm{H}_2\mathrm{O}, i}\right),
\qquad \lambda_{\rm ice} = 2.0,
$$ (eq-gsdice-fbare)

illustrated across canonical ISM regimes in {numref}`fig-gsdice-ice-onset`.

:::{figure} ../../_static/gsd/06-ice-spikes/ice_onset_size.png
:name: fig-gsdice-ice-onset
:width: 90%
:alt: Per-bin bare surface fraction f_bare(a) across four ISM regimes comparing ICE-I2 with thermal spikes against the legacy Hollenbach et al. (2009) law.

Per-bin bare surface fraction $f_{\rm bare}(a)$ ({eq}`eq-gsdice-fbare`) across four ISM regimes comparing `ICE-I2` with
thermal spikes (solid) against the legacy size-independent {cite:t}`gsdice-Hollenbach2009` law (dashed). In the plotted
translucent-cloud case ($A_V \approx 3, G_0 = 10^{-2}$), thermal spikes keep nano-grains below $a \approx 2\,\mathrm{nm}$
bare while larger grains acquire mantles; the exact onset radius shifts within $a \sim 2$–$5\,\mathrm{nm}$ with grain
material and radiation field.
:::

### Closed-form single-chain and multi-chain O-budget closure

When `close_o_budget=True` and per-bin surface areas $A_i$ are supplied, `equilibrium_ice` enforces
$n_{\rm O,gas} + \sum_i A_i N_{\rm s} n_{\mathrm{H}_2\mathrm{O}, i} = n_{\rm O,tot}$ analytically without iteration.
Physically, once a mantle exceeds one monolayer, desorption becomes thickness-independent, pinning gas-phase O where
total surface accretion balances total $\theta = 1$ desorption. Defining that pinned gas density and the exact linear
sub-monolayer solution,

$$
n_{\rm O,pin} = \frac{\sum_i A_i F_{{\rm des}, i}}{\sum_i A_i k_{{\rm acc}, i}},
\qquad
n_{\rm O,lin} = \frac{n_{\rm O,tot}}{1 + N_{\rm s}\sum_i A_i k_{{\rm acc}, i} / F_{{\rm des}, i}},
$$ (eq-gsdice-opin)

two regimes follow:

1. **Sub-monolayer regime** ($n_{\rm O,lin} \le n_{\rm O,pin}$): $n_{\rm O,gas} = n_{\rm O,lin}$ and
   $n_{\mathrm{H}_2\mathrm{O}, i} = n_{\rm O,gas} k_{{\rm acc}, i} / F_{{\rm des}, i}$.
2. **Thick-ice regime** ($n_{\rm O,lin} > n_{\rm O,pin}$): gas-phase O is pinned at $n_{\rm O,gas} = n_{\rm O,pin}$.
   Thin/spiking bins ($k_{{\rm acc}, i} n_{\rm O,tot} \le F_{{\rm des}, i}$) retain
   $n_{{\rm base}, i} = n_{\rm O,gas} k_{{\rm acc}, i} / F_{{\rm des}, i}$ (total thin-ice oxygen $I_{\rm thin}$); the
   remaining oxygen $O_{\rm thick} = \max(n_{\rm O,tot} - n_{\rm O,gas} - I_{\rm thin}, 0)$ is distributed uniformly per
   unit area across thick-ice bins as $n_{\rm extra} = O_{\rm thick} / (N_{\rm s}\sum_{i \in \mathrm{thick}} A_i)$.

This closure sets `f_bare` only and does **not** mutate RTZ gas-phase oxygen tracers. In `cell.precool`, available
oxygen is $n_{\rm O,tot} = \max(n_{\rm O} - n_{\rm CO}, 0)$, per-bin grain area is $A_i = 4\pi w_i a_{*,i}^2$ with
PAH/molecular bins zeroed, a single icy composition dispatches through `cell.bare_fraction` whereas two or more
compositions with `EffectiveIceModel(close_o_budget=True)` use `equilibrium_ice_multi` (concatenating
$(A_{c,i}, k_{{\rm acc}, c,i}, F_{{\rm des}, c,i}, N_{{\rm s}, c})$ globally so
$n_{\rm O,gas} + \sum_c \sum_i A_{c,i} N_{{\rm s}, c} n_{\mathrm{H}_2\mathrm{O}, c,i} \le n_{\rm O,tot}$);
`Composition.ice_model` requires `inputs.o_sticking=True`, and the resulting `f_bare` enters refractory accretion via
`exchange.ice_factor`.

### Time-dependent reference (`TrackedIceModel`) and icy coagulation (`ICE-I3`)

`TrackedIceModel` (`ICE-I1`) integrates per-bin $n_{\mathrm{H}_2\mathrm{O}, i}(t)$ over $\Delta t$ using
`min(max(n_sub, ceil(lambda_O * dt), 1), 256)` adaptive substeps (default `n_sub=8`, so at least 8 substeps), where
$\lambda_{\rm O} = \sum_i A_i k_{{\rm acc}, i}$ is the gas-phase O depletion rate. Within each substep, gas-phase O is
held at its exponentially averaged value $\bar{n}_{\rm O}$, applying a piecewise exponential update in the first-order
sub-monolayer regime ($n_{\mathrm{H}_2\mathrm{O}} \le 1$) and a linear zeroth-order update in the thick-ice regime
($n_{\mathrm{H}_2\mathrm{O}} > 1$) with exact substep splitting on downward crossings of $n_{\mathrm{H}_2\mathrm{O}} = 1$,
followed by a conservation projection if ice oxygen would exceed $n_{\rm O,tot}$.

For grain–grain coagulation (`ICE-I3`), `ice_pair_gamma(gamma_bare, gamma_ice=370.0)` forms the three contact surface
energies via the geometric-mean rule ({cite:t}`gsdice-DominikTielens1997`; $\gamma_{\rm ice} = 370\,\mathrm{erg\,cm}^{-2}$),
and `blend_icy_kernels` blends the corresponding collision kernels $(K_{\rm bb}, K_{\rm bi}, K_{\rm ii})$ by per-bin
bare fractions $f_i \equiv f_{{\rm bare}, i}$:

$$
(\gamma_{\rm bb},\, \gamma_{\rm bi},\, \gamma_{\rm ii})
  = \left(\gamma_{\rm bare},\, \sqrt{\gamma_{\rm bare}\,\gamma_{\rm ice}},\, \gamma_{\rm ice}\right),
\qquad
K_{ij} = f_i f_j\,K_{\rm bb}
  + \bigl[f_i(1 - f_j) + (1 - f_i)f_j\bigr]\,K_{\rm bi}
  + (1 - f_i)(1 - f_j)\,K_{\rm ii},
$$ (eq-gsdice-icy-coag)

shown alongside the `ICE-I1` vs. `ICE-I2` time-evolution comparison in {numref}`fig-gsdice-tracked-coag`.

:::{figure} ../../_static/gsd/06-ice-spikes/tracked_vs_eq_and_coag.png
:name: fig-gsdice-tracked-coag
:width: 100%
:alt: Time evolution of f_bare(t) in ICE-I1 tracked ODE versus ICE-I2 equilibrium, and equal-size silicate coagulation threshold under ICE-I3.

*Left:* Time evolution of $f_{\rm bare}(t)$ in the `ICE-I1` tracked ODE (solid) versus `ICE-I2` equilibrium (dashed) for
$a = 1, 10, 100\,\mathrm{nm}$: nano-grains stay bare due to spikes, while larger grains equilibrate on
$\sim 10$–$100\,\mathrm{kyr}$ timescales. *Right:* Equal-size silicate coagulation threshold $v_{\rm stick}(a)$ under
`ICE-I3` ({eq}`eq-gsdice-icy-coag`) for bare–bare ($\gamma = 25\,\mathrm{erg\,cm}^{-2}$), bare–ice
($\gamma \approx 96\,\mathrm{erg\,cm}^{-2}$), and ice–ice ($\gamma = 370\,\mathrm{erg\,cm}^{-2}$) contacts.
:::

### Design choices and open caveats

:::{admonition} Choice: Zero-extra-tracer `ICE-I2` closure and compact 4.48 kB spike tables
:class: calima-choice

- **RAMSES-ready zero-tracer closure:** CALIMA solves per-bin water-ice coverage analytically in `cell.precool`
  ({eq}`eq-gsdice-opin`) without advecting extra hydrodynamical ice tracers or mutating RTZ gas-phase oxygen tracers.
- **Precomputed 2-D yield tables:** Replacing a per-cell stochastic $P(T)$ matrix solve with a 4.48 kB
  `SpikeYieldTable` ({eq}`eq-gsdice-fspike`) and $O(1)$ `a_cut` skip-gating captures nano-grain ice suppression at
  negligible runtime and memory cost.
:::

:::{admonition} Open question: Multi-photon pileup, CR-UV spikes, non-equilibrium lags, and volatile layering
:class: calima-open

- **Single-photon limit for spikes:** `SpikeYieldTable` treats photon absorptions as independent from $T_{\rm eq}$
  (default $15\,\mathrm{K}$) and neglects multi-photon pileup at $G_0 \gtrsim 10^3$; in those intense PDR regimes, FUV
  photodesorption and elevated $T_{\rm d}$ already strip the ice mantle.
- **No CR-UV thermal spikes:** The cosmic-ray UV floor (`G0_cr_eff`) desorbs ice via photodesorption but does not drive
  thermal spikes (`dark=True` sets the spike flux identically to zero).
- **Instantaneous ice equilibrium (`ICE-I2`):** `equilibrium_ice` assumes the mantle adjusts faster than the dynamical
  step ($\sim 10$–$100\,\mathrm{kyr}$ in dense translucent gas, as measured by `TrackedIceModel`).
- **Bulk mantle representation and Rayleigh IR cooling:** Ice is treated as H$_2$O-dominated
  ($E_{\rm b}/k_{\rm B} = 4800\,\mathrm{K}$, `layers_per_h2o = 2.0`), neglecting volatile CO/CO$_2$ layering and the
  geometric radius or mass growth of thick mantles; unless `ir_power_per_gram` is supplied, `ThermalMaterial` uses the
  power-law opacity $\kappa(\lambda) = \kappa_{100}(100\,\mu\mathrm{m}/\lambda)^\beta$ over $1$–$3000\,\mu\mathrm{m}$.
:::

## Validation

The thermal-spike yield tables, per-bin equilibrium closure, and icy coagulation blending are verified against
stochastic and time-dependent reference solvers:

- **Full stochastic $P(T)$ benchmark:** {numref}`fig-gsdice-spike-vs-pt` validates `SpikeYieldTable`
  ({eq}`eq-gsdice-fspike`) against a full {cite:t}`gsdice-GuhathakurtaDraine1989` stochastic $P(T)$ matrix solver across
  $G_0 \in [10^{-2}, 10^4]$, confirming close agreement throughout the single-photon regime ($G_0 \lesssim 10^2$) where
  ice mantles survive.
- **Time-dependent `ICE-I1` ODE reference:** {numref}`fig-gsdice-tracked-coag` (left) confirms that `ICE-I2`
  equilibrium reproduces the steady-state asymptotes of `TrackedIceModel` across $a = 1$–$100\,\mathrm{nm}$ and
  quantifies the $\sim 10$–$100\,\mathrm{kyr}$ equilibration timescale.
- **Analytical conservation bounds:** The energy-domain ODE ({eq}`eq-gsdice-evap-u`) enforces
  $0 \le \Delta N \le \min(4\pi a^2 N_{\rm s},\, E_\gamma / E_{\rm b})$ by construction, and {eq}`eq-gsdice-opin`
  satisfies exact single- and multi-chain oxygen budget conservation
  ($n_{\rm O,gas} + \sum_c \sum_i A_{c,i} N_{{\rm s}, c} n_{\mathrm{H}_2\mathrm{O}, c,i} \le n_{\rm O,tot}$).

## Related pages

- {ref}`gsd-physics` — `precool` ice evaluation and multi-chain coupling.
- {ref}`gsd-tdust-extinction` and {doc}`/physics/microphysics/radiation` — equilibrium dust temperatures $T_{\rm d}$ and `optics.qabs_callable` feeding `SpikeYieldTable`.
- {doc}`/physics/microphysics/carbon-optics` — `a-C(:H)` band gap $E_{\rm g}$ and vibrational heat capacity.
- {ref}`gsd-multichain-accretion` — `exchange.ice_factor` gating refractory accretion and gas-phase O sharing with silicate/oxide growth.
- {ref}`gsd-coagulation` — icy surface-energy enhancement ($\gamma_{ij} = \sqrt{\gamma_i \gamma_j}$) in grain coagulation.
- {ref}`gsd-pah-kernels-v3`, {doc}`/physics/pah-photophysics/molecules-cascade`, and {doc}`/physics/pah-photophysics/energetic-particles` — microcanonical PAH vibrational cascades and cosmic-ray handling in dark molecular cores.

## References

```{bibliography}
:filter: docname in docnames
:keyprefix: gsdice-
:labelprefix: gsdice-
```
