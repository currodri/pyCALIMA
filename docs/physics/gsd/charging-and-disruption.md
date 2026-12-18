(gsd-charging-disruption)=
# Grain charging and electrostatic disruption

Dust grains in the interstellar and circumgalactic medium exchange charge continuously with the ambient radiation
field and thermal plasma. Their resulting charge distribution $P(Z)$ governs photoelectric heating, electron
recombination cooling, grain-assisted ion recombination, Coulomb focusing of accreting ions and colliding grains,
and electrostatic disruption when surface stresses or electric fields exceed material limits.

This page documents the physics and implementation across `pycalima.gsd.charging`, `pycalima.gsd.isrf_table`,
`pycalima.gsd.sinks`, `pycalima.gsd.cell`, `pycalima.models.dust_charge.rt_group_charging`, and
`pycalima.models.dust_charge.disruption`:

- **Steady-state charge balance and RT-group tables** ({ref}`gsd-charge-balance`): detailed balance, keV electron
  sticking, table architecture and memory compaction, ion-channel splitting, and live-bin recombination.
- **Hybrid Coulomb focusing and no-photon ISRF lookups** ({ref}`gsd-coulomb-focusing`): exact-to-Gaussian focusing
  factors $D_z$ and compact background-only tables.
- **Electrostatic disruption** ({ref}`gsd-electrostatic-disruption`): the unified multi-material `DisruptionLaw`,
  first-passage rates, charge-cap boundary conditions, ion field emission, and Coulomb-explosion sinks.

(gsd-charge-balance)=
## Steady-state grain charge balance and RT-group tables

### Detailed balance and charge distribution

At fixed grain radius $a$, the charge distribution $P(Z)$ is solved by the RAMSES-CALIMA birth–death solver
(`rt_group_charging.GroupChargingTable.solve`). The upward charging rate ${\rm Up}(Z) = J_{\rm pe}(Z) + J_{\rm ion}(Z) + J_{\rm sec}(Z)$
combines photoemission (band, inner-shell, Auger, photo-excited secondaries, and photodetachment from $Z < 0$ using
Weingartner, Draine & Barr 2006 yields), ion capture (Draine & Sutin 1987 focusing $\tilde{J}$), and hot-gas
secondary electrons (Draine & Salpeter 1979); the downward rate ${\rm Down}(Z) = J_e(Z)$ is gas-electron capture
with sticking and pass-through. Continuous current balance ${\rm Up}(Z^*) = {\rm Down}(Z^*)$ locates the
equilibrium root $Z^*$, while integer detailed balance determines $P(Z)$:

$$
\frac{P(Z + 1)}{P(Z)} = \frac{{\rm Up}(Z)}{{\rm Down}(Z + 1)} \equiv \exp\!\big(g(Z)\big), \qquad
g(Z) = \ln{\rm Up}(Z) - \ln{\rm Down}(Z + 1),
$$

with $g(Z)$ decreasing monotonically in $Z$. Whenever the width satisfies $\sigma_Z < 3.0$ (`SIGMA_DISCRETE = 3.0`),
detailed balance yields the exact discrete distribution $P(Z)$ (up to `MAX_DISCRETE_STATES = 121`, trimmed at
`DISCRETE_TAIL = 1e-5` of the peak); wider distributions use $Z^*$ and PCHIP-modeled moments $\langle Z\rangle$
and $\sigma_Z$.

The default solver in `ChargingModel` and `AreaNodeCharging` is the lattice closure LG5 (`lattice=True`, mirroring
RAMSES `rtg_lattice`), which evaluates rates on 5 integer charges around the mode (7 when $0.6 \le \sigma_Z < 3.0$)
and extends narrow tails geometrically; it is 2–4× faster than the full window solve while staying within
charging-parameter uncertainties (95th percentile $|\Delta\langle Z\rangle| \approx 0.11$ in diffuse gas). For wide
distributions (`r["discrete"] == False`), `AreaNodeCharging` defaults to `wide="gh3"` (`wide_gh3`), averaging
photoelectric heating $\Gamma$ and recombination cooling $\Lambda$ with 3-point Gauss–Hermite weights $(1, 4, 1)/6$:
the central node keeps the closure's value at $\langle Z\rangle$, while the two outer nodes at
$\langle Z\rangle \pm \sqrt{3}\sigma_Z$ are clipped to $[Z_{\min}, Z_{\max}]$ and linearly interpolated between
bracketing integers to avoid non-monotone continuum spikes near $Z = 0$. This corrects the 5–8 % cold-gas
underestimate of mean-charge evaluation on 10–200 nm grains. Autoionisation cooling $\Lambda_{\rm auto}$ at
$Z_{\min}$ is included in `ChargeState.Lambda` for all materials except `cm20`.

### High-energy electron sticking

In hot gas ($T \gtrsim 10^6\ {\rm K}$) or on strongly positive grains ($eU \gtrsim 10\ {\rm eV}$), WD01's low-energy
sticking coefficient $s_e(Z)$ understates capture once incident electrons penetrate past the surface reflection
zone. Table format 5 (`FORMAT_VERSION_KEV = 5`, `wdb06_yields.electron_sticking`, default `"smooth"`) tabulates two
energy-averaged correction factors $f_{{\rm stick},n}(T, U)$ (`stick_n`) and $f_{{\rm stick},e}(T, U)$ (`stick_e`)
over $(T_{\rm hot}, U)$ so that

$$
J_e(Z) = \pi a^2 n_e v_e \tilde{J}(Z, -1)\,s_e(Z)\,\big(1 - P_{\rm tr}(T, U)\big)\,f_{{\rm stick},n}(T, U),
$$

where $v_e = (8 k_{\rm B} T / \pi m_e)^{1/2}$ is the thermal electron speed and $P_{\rm tr}$ is the electron
transmission probability; electron-capture cooling scales by `f_cool * stick_e` (with `"step"` and legacy `"wd01"`
retained for comparison). Tables without these keys (format $\le 4$ or `electron_sticking="wd01"`) default both
factors to 1, i.e. the WD01 limit.

### RT-group table architecture, caching, and memory compaction

At fixed grain radius $a$, photon-dependent rates depend only on grain potential $U = Z e / a$ and photon energy,
so `build_bin_table` precomputes per-group cross-section and heating kernels $K_g(T_s, U)$ and $H_g(T_s, U)$,
Mathis (1983) UV-background kernels $K_{\rm bg}(U)$, $H_{\rm bg}(U)$ normalised to $G_0 = 1$ Habing, and hot-gas
arrays (`delta`, `P_tr`, `f_cool`, `E_bar`, `stick_n`, `stick_e`). `PhotonGroups` maps arbitrary SEDs onto the
RT groups (augmented by `xray_power_law` for AGN coronae).

| Grid | Nodes | Range | Use |
|---|---|---|---|
| `DEFAULT_GROUP_L0`/`L1` | 8 groups | 0.1–500 eV | Standard CALIMA RTZ photon groups |
| `AGN_GROUPS` | 12 groups | 0.1 eV–10 keV | Extended RTZ + soft/hard X-ray groups |
| `TS_GRID` | 31 (log) | $3\times 10^3$–$3\times 10^6\ {\rm K}$ | Blackbody in-group spectral shape $T_s$ |
| `THOT_GRID` | 61 (log) | $10^3$–$10^9\ {\rm K}$ | Hot-gas secondaries, transmission, sticking |
| `U_GRID` | 801 (asinh) | $-1\ {\rm kV}$ to $+30\ {\rm kV}$ | AGN charging potentials (`U_SCALE = 0.5` V) |
| `RAMSES_U_GRID` | 401 (asinh) | $-1\ {\rm kV}$ to $+1\ {\rm kV}$ | RAMSES production tables (`U_SCALE = 0.5` V) |

Material routing through `charging_material(material)` maps `"themis_ac"`/`"ac"` $\to$ `"ac"` (eK16 band yield,
$W = 4.75\ {\rm eV}$), `"cm20"` $\to$ `"cm20"` (DustEM benchmark), other carbonaceous prefixes (`graphite`,
`amorphous_carbon`, `carbon`, `diamond`, `PAH`) $\to$ `"graphite"`, and all remaining materials (including silicates,
metallic `iron`, `iron_oxide`, and `SiC`) $\to$ `"silicate"` (a documented proxy for non-silicate metals). Covalent
`a-C(:H)` `gap_bins` additionally tabulate `acx<E_g>` materials at `ACX_GAP_NODES` = $(0.1, 0.7, 1.3, 1.9, 2.5)$ eV
and interpolate linearly in ${\rm H/C}$ via `interpolate_bin_tables`. Every single-radius table is cached on disk by
`bin_table` under `gsd_charging/`, keyed by material, radius, group edges, potential grid, `FORMAT_VERSION`, and
`physics_hash()` (a 10-hex-digit truncated SHA-1 over all 12 `PHYSICS_MODULES`, `miepython.__version__`, and
`PHYSICS_DATA`).

To reduce per-rank memory and per-cell allocation overhead across multi-bin grids (`AreaNodeCharging`, default
`radii_per_bin = 3`):

- **Deduplicated `float32` radius pool:** shared interior bin edges are loaded once into `shared_pool` (measured by
  `table_bytes()`), and `_compact_table` stores `_FLOAT32_SAFE_KEYS` (`K`, `H`, `K_bg`, `H_bg`, `delta`, `f_cool`,
  `E_bar`, `stick_n`, `stick_e`) in `float32` while keeping `P_tr` in `float64` so $1 - P_{\rm tr}$ stays accurate
  at $T = 10^9\ {\rm K}$ (max `float32` vs. `float64` charge error $\approx 2.1\times 10^{-6}$).
- **Bracketing slice collapse (`OPT L0`):** per cell, `blend_table(t_lo, t_hi, a, egy=egy, T=T)` upcasts to
  `float64` and blends photoemission kernels per unit area ($\propto a^2$, linear in $\ln a$) only across the two
  $T_s$ columns bracketing each `egy[g]`—collapsing directly to 2-D `Kg`, `Hg`—and blends hot-gas arrays only
  across the two `log10_Thot` rows bracketing $\log_{10} T$.
- **Hot-gas collisional heating (`CODE A5`):** blending hot-gas factors linearly in $\ln a$ between bracketing
  radius tables (rather than scaling a fixed reference table by $(a^*/a_{\rm size})^2$) keeps electron pass-through
  and secondary-electron cooling consistent with the bin's live area node $a^*$.

```{figure} ../../_static/gsd/02-charging/memory_and_speed.png
:width: 100%
:alt: Charging table memory compaction with float32 deduplicated pools and OPT L0, and per-cell precool wall-clock timing across ISM phases.

Left: memory footprint for two dust chains on `RAMSES_U_GRID` across 4–32 bins, comparing legacy `float64`
duplicated-edge tables plus 3-D per-cell blends against the deduplicated `float32` pool and `OPT L0` 2-D slice
collapse. Right: per-cell `precool` wall-clock time in CNM ($100\ {\rm K}$), WNM ($8000\ {\rm K}$), hot
($10^6\ {\rm K}$), and AGN/hot ($10^7\ {\rm K}$) gas, illustrating the 1.3× speedup in cold/warm phases and the
added cost of refined disruption sampling in hot gas when the disruption skip-gate opens.
```

### Ion-channel splitting and live-bin recombination

Because singly charged ions share unit sticking and the same DS87 focusing $\tilde{J}(Z, 1, \tau)$,
`effective_ions` collapses all $z = 1$ species into a single effective $\mathrm{H}^+$ channel of density
$n_{\rm eff} = \sum_i n_i (m_{\rm H}/m_i)^{1/2}$ (exact when capture is ungated), while keeping $z \ne 1$ ions
separate. When `recomb_gate=True` (`CODE A3`), `effective_ions_split` sums $z = 1$ ions **per tag**: each distinct
tag (a `RECOMB_IONS` species name or numeric threshold charge $Z_{\rm th}$) becomes its own gated channel, untagged
3-tuples form one ungated channel, and $z \ne 1$ ions are kept individually. Each gated channel is multiplied by
$\operatorname{clip}(Z_{{\rm th},i} + 1 - Z, 0, 1)$ at the Weingartner & Draine (2001b) case-A threshold
`recomb_Zth` ($\operatorname{IP}(a, Z) \le \operatorname{IP}(X)$)—which agrees with $\Theta(Z \le Z_{{\rm th},i})$
on integer $Z$ while remaining continuous at non-integer $Z$—preventing low-IP metals from spuriously discharging
strongly positive grains.

Grain-assisted recombination coefficients
$\alpha_i = \sum_Z P(Z)\,\pi a^2 v_i \tilde{J}(Z, 1)\,\Theta(Z \le Z_{{\rm th},i})$ (with ion thermal speed
$v_i = (8 k_{\rm B} T / \pi m_i)^{1/2}$) for the 10 RTZ `RECOMB_IONS` are computed directly from the live GSD bins
(`AreaNodeCharging.solve(..., recomb="cell")`, `CODE D6`/`B6`). Narrow bins use exact discrete sums with downward
tail continuation (`_recombination_discrete`), while wide bins start from the Gaussian estimate and run segmented
Chebyshev refinement (`_refine_important`) only where a bin carries more than `RECOMB_IMPORTANT = 0.1` of the
cell's total rate for any ion.

In `cell.precool`, `release_fraction` (`CODE A4` / P3) multiplies each grain bin's $\alpha_i$ by
$1 - f_{{\rm stick},e,b}$ (scaled by stoichiometric flux ratio $\lambda_e$ for non-key partner elements), so that
sticking plus release equals capture identically per element and ion stage without double subtraction or the legacy
`rgr` floor clip.

(gsd-coulomb-focusing)=
## Hybrid Coulomb focusing and no-photon ISRF tables

### Hybrid $D_z$ evaluation

Accretion of ionised gas species of charge $z$ scales by the charge-averaged Coulomb focusing factor
$D_z = \langle \tilde{J}(Z, z)\rangle_{P(Z)}$ (`ChargeState.ion_focusing`, called by `cell._coulomb_factors` for
every ion stage $z = 1, \ldots, z_{\max}$ present in the gas). In cold gas where $\tau = a k_{\rm B} T / e^2 \ll 1$,
repulsive focusing is dominated by the low-$Z$ tail of $P(Z)$, which falls off much faster than a Gaussian;
evaluating $D_z$ over the exact (or `model_distribution`) discrete $P(Z)$ therefore avoids orders-of-magnitude
overestimates relative to a Gaussian approximation.

To bound cost on very large or hot grains, `ion_focusing(..., cap=NPZ_CAP)` enforces RAMSES's hybrid cap
`NPZ_CAP = 1024` (matching `GSD_NPZ`, corresponding to $\sigma_Z \gtrsim 69$): distributions spanning more than
`cap` integer charges switch to `coulomb_focusing.coulomb_factors`, which evaluates the Weingartner & Draine (1999)
Gaussian factors using a $C^1$ smoothstep blend between a tapered discrete sum ($\sigma_Z < 3.5$, `SIG_LO`) and
closed-form continuous integrals ($\sigma_Z > 4.5$, `SIG_HI`), floored at `D_FLOOR = 1e-10`. Under the `OPT L11`
fast skip, wide solves whose conservative support bound
$\min(Z_{\max}, Z^* + 5\sigma_Z) - \max(Z_{\min}, Z^* - 5\sigma_Z)$ already exceeds `cap` jump directly to the
WD99 Gaussian path without materialising `exact_distribution`.

### Compact no-photon ISRF tables

In cells with no photo-active local RT photons—only a Mathis (1983) UV background $G_{0,{\rm bg}} > 0$—`AreaNodeISRF`
(`pycalima.gsd.isrf_table`) replaces per-cell solves with a compact, layout-independent table per charging material:

- **Grid:** 13 log-spaced radii `RADII` ($1\ {\rm nm}$–$1\ \mu{\rm m}$, 4 per decade), $81 \times 81$ nodes in
  $\log_{10} T \in [1, 9]$ (`LT`) and $\log_{10} x \in [-8, 8]$ (`LX`, where $x = n_e / G_0$), plus two extra
  ion-ratio slices `Y_NODES` = $(1, 10^{-0.5}, 0.1)$ (where $y = n_{\rm eff} / n_e$) inside the cold/weak-UV
  `BLOCK` ($\log_{10} T \le 4$, $\log_{10} x \ge -2$).
- **Planes:** `N_BASE = 8` base planes ($\langle Z\rangle$, $\sigma_Z$, $\ln\Gamma_1$ with $\Gamma_1 = \Gamma / G_0$,
  $\lambda_1 = \Lambda / (n_e T^{1/2})$, and $\ln D_j$ for $j \in \{-1, +1, +2, +3\}$) plus optional $\ln \alpha_i$
  for all 10 `RECOMB_IONS`, each computed on the exact $P(Z)$ and stored in `float32`. Lookups interpolate linearly
  in $\log_{10} y$ (log-linear for $\lambda_1 > 0$), bilinearly in $(\log_{10} T, \log_{10} x)$, and linearly in
  $\ln a$ in potential form ($\langle Z\rangle/a$, $\sigma_Z/a^{1/2}$, $\lambda_1/a^2$, and the $\ln$ planes).

In `cell.precool`, `_try_isrf_precool` (`CODE B8`) serves the table's own exact-$P(Z)$ Coulomb factors $D_z$
(never substituting the Gaussian approximation) whenever all five eligibility checks pass:

1. $G_{0,{\rm bg}} > 0$ and every photo-active RT group satisfies $N_g \le 10^{-50}$ (`SMALL_NP`) under the F22
   `photo_active` mask ($L_{1,g} > \min(5.6\ {\rm eV}, E_{\rm th})$ where `PD_BAND_LO = 5.6` eV and $E_{\rm th}$ is
   `photo_threshold`, so passive IR dust-emission groups do not block the table);
2. `gap is None` (no tracked-hydrogen `gap_bins`), `recomb_gate=False`, and `tbl.has_alpha` is `True` when
   recombination is requested;
3. $z_{\max} \le 3$, `inputs.ions` contains no $z \ne 1$ ions (single effective $z = 1$ channel), and $n_{\rm eff} > 0$;
4. all bin area nodes $a^*$ lie within `RADII`;
5. every grain bin sits safely below its disruption threshold
   ($\max(\langle Z\rangle, 0) + 15\max(\sigma_Z, 0.5) + 5 < Z_{\rm top}(a_{\rm lo})$).

Otherwise, `precool` falls back transparently to `AreaNodeCharging.solve`.

```{figure} ../../_static/gsd/02-charging/ion_split_a3_b8.png
:width: 100%
:alt: CODE A3 per-species recombination gate in WNM and CODE B8 exact P(Z) versus Gaussian WD99 Coulomb focusing factors in CNM.

Left: mean grain charge $\langle Z\rangle(a)$ in WNM ($T = 3000\ {\rm K}$, $G_0 = 1.7$) comparing ungated ion
capture against `recomb_gate=True` (`CODE A3`) for $\mathrm{Fe}^+$ and $\mathrm{C}^+$. Right: Coulomb focusing
factors $D_z(a)$ ($z = +1, +2$) in CNM ($T = 100\ {\rm K}$, $G_0 = 1.7$), showing how exact-$P(Z)$ / `AreaNodeISRF`
values (`CODE B8`) diverge by orders of magnitude from the Gaussian WD99 approximation on positively charged
grains above $a \approx 10\ {\rm nm}$.
```

(gsd-electrostatic-disruption)=
## Electrostatic disruption

### Unified multi-material `DisruptionLaw` and molecule–grain seam

`pycalima.models.dust_charge.disruption.DisruptionLaw` defines one continuous upper charge boundary from small PAHs
to micron grains, shared by `pahchem.impact.coulomb_limit` and `gsd.charging`. Physically, electrostatic tensile
stress scales as $(Z e / a^2)^2 / 4\pi$, giving a fracture limit $Z_f \propto a^2$
($Z_c \approx 7.4\times 10^4 (S / 10^{10}\ {\rm erg\,cm^{-3}})^{1/2}(a / 0.1\ \mu{\rm m})^2$), while molecular ion
emission scales as $Z \propto N^{1/2}$; the smaller limit sets the ceiling. For a particle of radius $a$ and
$N = 4\pi \rho a^3 / (3 m_{\rm atom})$ atoms, three continuous limits compete:

$$
x_{\rm th} = q_{\rm th} N, \qquad
x_f(a) = \frac{a^2 \sqrt{4\pi S(a)}}{e}, \qquad
x_{\rm em}(a, N) = \sqrt{\left(\frac{(E_\infty / V_{\rm stat})\,a_{\rm em}^2}{e}\right)^2 + c_{\rm em}^2 N},
$$

where $V_{\rm stat} = 299.792458\ {\rm V\,statV^{-1}}$ (`V_PER_STATV`) converts $E_\infty$ from ${\rm V\,cm^{-1}}$
to ${\rm statV\,cm^{-1}}$, and the tensile strength transitions smoothly from ideal (flawless) $S_{\rm id}$ to bulk
(flawed) $S_\infty$ around $a_S$ ($0 < p_S \le 4$ keeps $x_f$ non-decreasing in $a$):

$$
S(a) = S_\infty + \frac{S_{\rm id} - S_\infty}{1 + (a / a_S)^{p_S}}.
$$

The highest surviving integer charge is $Z_{\rm top} = \min\!\big(\lfloor x_{\rm th}\rfloor,\ \lceil\min(x_f, x_{\rm em})\rceil - 1\big)$.
Steps past $Z_{\rm top}$ select catastrophic **Coulomb explosion** (`"th"` or `"f"`) when $x_{\rm th}$ or $x_f$
binds, or **ion field emission** (`"em"`) when $x_{\rm em} < x_f$ strictly below $\lfloor x_{\rm th}\rfloor$.

| Parameter | `CARBON` / `PAH` | `SILICATE` | `IRON` |
|---|---|---|---|
| $S_\infty$ [${\rm erg\,cm^{-3}}$] | $10^{10}$ | $10^{10}$ | $10^{10}$ |
| $S_{\rm id}$ [${\rm erg\,cm^{-3}}$] | $10^{12}$ | $1.3\times 10^{11}$ | $1.5\times 10^{11}$ |
| $a_S$ [nm] | $3.0$ | $3.0$ | $3.0$ |
| $p_S$ | $4.0$ | $4.0$ | $4.0$ |
| $E_\infty$ [${\rm V\,cm^{-1}}$] | $3\times 10^8$ | $3\times 10^8$ | $3\times 10^8$ |
| $c_{\rm em}$ | $1.81$ (`C_C60`) | $0$ | $0$ |
| $q_{\rm th}$ | $0.2$ | $0$ | $0$ |
| $\rho_{\rm em}$ [${\rm g\,cm^{-3}}$] | $2.24$ (`RHO_PAH`) | `None` (own $a$) | `None` (own $a$) |
| $m_{\rm atom}$ [amu] | $12.011$ | $24.61$ (or Mg-silicate) | $55.845$ |

*Notes:* `for_material` overrides `m_atom` for `forsterite` (${\rm Mg_2SiO_4}$, $20.10$ amu), `enstatite`
(${\rm MgSiO_3}$, $20.08$ amu), and `mg_silicate` (${\rm Mg_6Si_5O_{16}}$, $20.08$ amu). For carbon (`CODE D10`),
anchoring $c_{\rm em}$ to $\mathrm{C}_{60}^{14+}$ (Díaz-Tendero et al. 2005) and evaluating $a_{\rm em}$ at
`RHO_PAH = 2.24` ${\rm g\,cm^{-3}}$ guarantees continuity of $Z_{\rm top}$ across the PAH–grain seam at fixed
$N_{\rm C}$ (applying to 1–5.6 nm a-C at $\rho = 1.6\ {\rm g\,cm^{-3}}$ before fracture takes over above 5.6 nm;
silicate switches from emission to fracture at 2.8 nm). Legacy `rule="continuum"` (constant $S_\infty$, with no
disruption where $Z_c > a^2 (E_\infty / V_{\rm stat}) / e$) and `rule="holm11"` reproduce pre-law behaviour bit
for bit.

### First-passage rates, skip-gate, and reflecting vs. absorbing cap

The crossing rate into $Z_{\rm top} + 1$ is computed by `ChargeState.disruption_rates` as the quasi-steady
first-passage flux $k = {\rm Up}(Z_{\rm top})\,P(Z_{\rm top})$, where $P$ is the equilibrium distribution truncated
at $Z_{\rm top}$ over a fixed normalisation window (`window="fixed"` prevents the $2.15\times$ legacy jump when
$Z^*$ sits just above $Z_{\rm top}$). Because $k(a)$ jumps at every integer step of $Z_{\rm top}(a)$,
`cell._disruption_samples` refines near-threshold bins on their `node_radii` (`explosion_refine=True`) and stores
step-resolved rates (`disruption_steps`) in `DisruptionSamples`. In cold and warm gas, the `OPT L1+` skip-gate
exits immediately with zero rates whenever no grain bin satisfies
$\max(Z^*, \langle Z\rangle) + 15\max(\sigma_Z, 0.5) + 5 \ge Z_{\rm top}(a_{\rm lo})$.

With `Composition.charge_cap = "law"` (default), `ChargeState.capped(z_top)` truncates and renormalises $P(Z)$ at
$Z_{\rm top}$ before heating, cooling, recombination, and focusing are extracted (while disruption rates themselves
use the uncapped solve). Letting $p = P_e(Z > Z_{\rm top})$ be the truncated tail probability (`keep` $= 1 - p$),
each moment or rate blends the solve's closure error continuously via $X = X_c + (1 - p)(X_{\rm solve} - X_e)$.
This reflecting boundary is exact for ion field emission, where an emitted ion returns the grain to $Z_{\rm top}$.
For a catastrophic fracture sink (`CODE A13`), the true absorbing quasi-stationary distribution (QSD) vanishes at
$Z_{\rm top} + 1$; the reflecting cap matches the absorbing QSD whenever $Z^* \ll Z_{\rm top}$ (e.g. $10^6\ {\rm K}$)
and overestimates $\langle Z\rangle$ by only ~6 charges (~2 %, $280.0$ vs. $273.9$) for $a = 5\ {\rm nm}$ silicate
at $T = 10^7\ {\rm K}$, where grains disrupt rapidly.

```{figure} ../../_static/gsd/02-charging/reflecting_vs_absorbing.png
:width: 100%
:alt: CODE A13 comparison of reflecting charge cap versus absorbing quasi-stationary distribution for 5 nm silicate at 1e6 K and 1e7 K.

Birth–death comparison (`CODE A13`) between the reflecting charge cap (`ChargeState.capped`) and the absorbing
quasi-stationary distribution (QSD) for $a = 5\ {\rm nm}$ silicate at $T = 10^6\ {\rm K}$ (left, wall far in the
tail; identical $\langle Z\rangle = 164.2$) and $T = 10^7\ {\rm K}$ (right, equilibrium pushed against $Z_{\rm top}$;
$\langle Z\rangle = 280.0$ reflecting vs. $273.9$ absorbing, a ~6-charge / ~2 % shift).
```

### Mass/number sinks, ion field emission, and binary fission

In `cell.update`, the two disruption channels advance the grain size distribution differently:

- **Ion field emission (`"em"`):** each crossing sheds $\nu_{\rm em}$ atoms (`nu_em = 1.0`) without destroying the
  grain, yielding a continuous erosion rate $da/dt = -\nu_{\rm em} m_{\rm atom} k_{\rm em}(a) / (4\pi a^2 \rho)$
  (`DisruptionLaw.emission_speed`, `_emission_speed`). It is combined with thermal sputtering in a single
  `sputtering.sputter` remap using `EMISSION_TABLE_POINTS = 20000` and `walk=True` to resolve the sawtooth steps of
  $Z_{\rm top}(a)$ without cumulative crossing-time overflow.
- **Coulomb explosion (`"th"`, `"f"`):** applied as a size-dependent per-moment sink (`sinks.sink_per_moment` and
  `survival_weights`) on grain bins above `molecular_bins`:

  $$
  N'_i = \int e^{-k(a)\Delta t}\,dN, \qquad M'_i = \int m\,e^{-k(a)\Delta t}\,dN,
  $$

  integrated over `N_NODES = 32` intervals per bin (switching between `expm1` and `exp` at $f_{\rm kept} = 0.5$ to
  preserve precision at both small and large $k\Delta t$). Removed mass is routed by `Options.explosion_route`:
  `"fragments"` (default) deposits a power-law $dN/da \propto a^{-\alpha}$ ($\alpha = 3.3$) via
  `sinks.deposit_power_law` from `a_frag_min` to $a(\bar{m}/2)$ (returning fragments below and above the grid to the
  gas); `"binary"` (`CODE D15`, `_binary_fragments`) splits each exploded grain symmetrically into two equal-mass
  daughters ($m_f = \bar{m}/2$, $a_f = a / 2^{1/3}$), conserving mass exactly and doubling number; and `"gas"`
  returns all exploded mass directly to the gas. With `explosion_cascade=True`, fragments landing in bins with
  $k\Delta t > 1$ re-explode within the same substep up to `CASCADE_MAX = 100` generations until the hot fragment
  share drops below `CASCADE_TOL = 1e-8`, eliminating substep-size dependence.

```{figure} ../../_static/gsd/02-charging/disruption_d15.png
:width: 100%
:alt: DisruptionLaw maximum surviving charge Z_top against literature benchmarks and CODE D15 binary fission versus power-law fragments.

Left: maximum surviving charge $Z_{\rm top}(a)$ for `themis_ac`, `mg_silicate`, and `iron` compared with continuum
fracture ($S = 10^{10}\ {\rm erg\,cm^{-3}}$), ion field emission ($3\times 10^8\ {\rm V\,cm^{-1}}$), Holm et al.
(2011) PAHs, and $\mathrm{C}_{60}^{14+}$ (`CODE D10`). Right: post-explosion mass distribution from a single parent
bin under power-law fragmentation ($\alpha = 3.3$) versus symmetric binary fission (`CODE D15`, $m_f = \bar{m}/2$).
```

### What is modelled and what is approximated

- **Material charging and disruption proxies:** `iron`, `iron_oxide`, and `SiC` currently use `"silicate"` WDB06
  photoemission yields (`charging_material`); metallic iron photoelectric yields are not yet tabulated separately.
  Likewise, `iron_oxide` and `SiC` have no dedicated disruption preset (`disruption.for_material` raises
  `ValueError`, and `Composition.law()` falls back to `silicate` via `charging.wdb06_material`).
- **Ion pass-through and $z \ge 2$ ions:** ion pass-through is omitted from `rt_group_charging` (matters only above
  $T \gtrsim 3\times 10^7\ {\rm K}$), and `AreaNodeISRF` covers $z = 1$ ions only (`_try_isrf_precool` falls back to
  full solves whenever $z \ne 1$ ions or `recomb_gate=True` are active).
- **Photodetachment in F22 cells:** `photo_threshold` checks neutral-grain $\operatorname{IP}(Z = 0, a)$ and
  `PD_BAND_LO = 5.6` eV, omitting photodetachment from $Z < 0$ so passive IR groups do not keep cells photo-active
  (negligible in cold/hot gas, but can shift $\langle Z\rangle$ on $\sim 1\ {\rm nm}$ grains in IR-only warm ionised gas).
- **Reflecting charge cap on fracture:** `ChargeState.capped` treats $Z_{\rm top}$ as reflecting even for
  catastrophic fracture (`CODE A13`), differing by at most ~6 charges (~2 %) in the $T \gtrsim 10^7\ {\rm K}$ regime
  where grains disrupt promptly.
## Related GSD pages

- {ref}`gsd-physics` — operator-split architecture (`precool` -> `update`) and RAMSES tracer/memory budgets.
- {ref}`gsd-materials-registry` — material records routing charging and disruption presets.
- {ref}`gsd-multichain-accretion` — how hybrid Coulomb focusing $D_z$ and grain-assisted recombination `release_fraction` enter gas–grain accretion.
- {ref}`gsd-collision-velocities` — how `ChargeState.collision_charges` and `charge_points` enter discrete $P(Z)$ grain–grain Coulomb barriers.
- {ref}`gsd-sputtering-yields` — charged-grain Coulomb cross-sections in thermal sputtering.
- {ref}`gsd-seam-coupling` — `SeamChargeState` bridging discrete PAH charges below $a_{\rm mol}$ with `ChargeState` above.
