(calima-gsd-architecture)=
# CALIMA Two-Moment GSD & PAH Architecture (pyCALIMA & RAMSES)

This guide explains how CALIMA's coupled two-moment grain-size distribution
(GSD), PAH photophysics, and effective water-ice/thermal-spike model works
end-to-end across **pyCALIMA** (`pycalima.gsd`, `pycalima.pahchem`,
`pycalima.models`) and **RAMSES-CALIMA** (`calima/` compiled with `NGSD=1`).
It covers:

- the physical operators and their execution order in a single RTZ cooling
  substep;
- how every `pyCALIMA` module maps onto its Fortran counterpart in RAMSES;
- the namelist options that control each physical process;
- numerical verification against `pyCALIMA` and multi-regime ISM validation;
- computational cost and memory footprint relative to vanilla RTZ (no dust)
  and 1-moment CALIMA, along with recommended 3-D production layouts.

:::{note}
Like the {doc}`/physics/index` pages, this guide uses numbered hyperlinked
equations (`Eq. (N)`), numbered tables and figures (`Table N`, `Figure N`),
clickable blue citations linked to `## References`, and semantic callout boxes:
**teal** (`calima-extra`) for technical details, **amber** (`calima-choice`)
for modelling design choices, and **crimson** (`calima-open`) for current
limitations and planned extensions.
:::

---

## 1. End-to-End Physical Model & Operator Split

CALIMA evolves an arbitrary number of grain-composition chains (typically
carbonaceous `themis_ac`/`graphite`, Mg-rich or GEMS silicate `mg_silicate`/
`silicate`, and metallic `iron`) on a graded `MassGrid` with conserved bin
mass edges $m_{i-1/2} < m_{i+1/2}$ and mass ratio
$\eta_i = m_{i+1/2}/m_{i-1/2}$. Every bin advects **two conserved moments** —
number density $N_i$ [$\mathrm{cm^{-3}}$] and mass density $M_i$
[$\mathrm{g\,cm^{-3}}$] — represented inside each bin by the dimensionless
mean-mass coordinate

$$
s_i = \frac{M_i / (N_i\,m_{i-1/2}) - 1}{\eta_i - 1} \in [0, 1],
$$ (eq-arch-state)

which determines the intra-bin size reconstruction (piecewise-linear `PL2M` or
edge-aligned `EA/EAF` fronts; see {doc}`/physics/gsd/index`). Below the
molecular–grain seam $a_{\rm mol} \approx 1.06\,\mathrm{nm}$
($N_{\rm C} \approx 400$), the lowest bins of the carbonaceous chain are
governed by CALIMA's microphysical PAH operator
({doc}`/physics/pah-photophysics/index`,
{doc}`/physics/gsd/pah-seam-and-kernels`).

Every RTZ substep $\Delta t$ follows a two-stage operator split shared
identically between `pycalima.gsd.cell` and RAMSES `calima/dust_interface.f90`:

1. **Pre-cool stage (`cell.precool` $\leftrightarrow$ `gsd_precool`):**
   Evaluates per-bin surface-area nodes $(a^*_i, w_i)$, equilibrium dust
   temperatures $T_{d,i}$ (including CMB and cosmic-ray-induced FUV heating),
   equilibrium grain charge distributions $P_i(Z)$ (using WDB06 RT-group
   tables, low-IP metal-ion splitting, and the electrostatic disruption charge
   cap), Coulomb focusing factors $D_{i,z}$, photoelectric heating $\Gamma_i$,
   recombination cooling $\Lambda_i$, grain-assisted ion recombination
   $\alpha_i$, electrostatic disruption rates, effective per-bin water-ice
   coverage $f_{{\rm bare},i}$ with global oxygen-budget closure and
   single-photon thermal-spike desorption, and molecular-bin PAH equilibrium
   $(Z, N_{\rm H})$ from precomputed `AnchorKernels`.
2. **Cell update stage (`cell.update` $\leftrightarrow$ `gsd_cell_update`):**
   Advances $(N_i, M_i)$ and the shared gas-phase elemental abundances
   $n_e$ [$\mathrm{cm^{-3}}$] over $\Delta t$ in fixed physical order:
   1. **Grain–grain collisions:** coagulation (with bare/bare-ice/ice-ice
      surface-energy blending when ice mantles are enabled), self-shattering,
      optional cross-composition shattering, Ormel & Cuzzi turbulence plus
      MHD gyroresonance velocities, exact discrete $P(Z)$ Coulomb sums, and
      molecular–grain `PairRule` coupling across $a_{\rm mol}$;
   2. **Electrostatic disruption:** catastrophic Coulomb explosion cascade
      plus ion field-emission erosion;
   3. **Thermal sputtering:** exact characteristic remap with ZBL/PRAL
      size-corrected yields;
   4. **Simultaneous multi-chain gas–grain exchange:** backward-Euler
      accretion and sublimation sharing gas-phase C, O, Mg, Si, and Fe across
      all chains, plus optional explicit `a-C(:H)` UV photolysis and H-atom
      chemical sputtering;
   5. **Analytic PAH evolution (`gsd_pah_advance`):** stiff fragment inflow
      from grain shattering balanced against photolysis, cosmic-ray/hot-gas
      destruction, sequential carbon erosion, and optional fullerene cage
      folding.

```{mermaid}
%%{init: {"themeVariables": {"fontSize": "16px"}, "flowchart": {"nodeSpacing": 35, "rankSpacing": 45}}}%%
flowchart LR
    tables["Offline tables<br/>(Optics, WDB06, PAH anchors)"]
    env["Cell gas, radiation<br/>and cosmic rays"]
    pre["Stage 1: gsd_precool<br/>T_d, P(Z), D_z, ice, PAHs"]
    col["Collisions & disruption<br/>(coag, shatter, Coulomb)"]
    sput["Thermal sputtering<br/>(characteristic remap)"]
    exch["Multi-chain gas exchange<br/>(growth, sublimation, a-C:H)"]
    pah["Analytic PAH evolution<br/>(inflow, erosion, destruction)"]
    out["Updated (N_i, M_i),<br/>gas metals, heating & cooling"]
    tables --> pre
    env --> pre
    pre --> col --> sput --> exch --> pah --> out
    pre --> out
```

:::{admonition} Design choice: Zero extra hydro tracers for water ice and PAHs
:class: calima-choice

Advecting per-bin water-ice mantles or internal PAH charge/hydrogenation states
as hydro scalars would roughly double `NVAR` in 3-D galaxy simulations.
Instead, CALIMA closes the multi-chain water-ice oxygen budget algebraically
in `gsd_precool` ({doc}`/physics/gsd/ice-and-stochastic-heating`) and solves
the internal PAH $(Z, N_{\rm H})$ equilibrium per cell from compact
node-shared `AnchorKernels` tables ({doc}`/physics/gsd/pah-seam-and-kernels`).
Both operators add **zero** advected scalars to RAMSES `NVAR`.
:::

---

## 2. Code Layout: `pyCALIMA` $\leftrightarrow$ RAMSES Mapping

In RAMSES-CALIMA, the entire two-moment GSD implementation is isolated inside
`calima/` behind `#if NGSD > 0`, with no edits to RAMSES Makefiles or
non-`calima/` source files. When compiled with `NGSD=0`, the legacy 1-moment
solver is bit-identical to the baseline code. Self-contained modules for the
lean PAH operator (`dust_gsd_pah_core.inc`) and effective ice/thermal spikes
(`dust_gsd_ice_core.inc`) are included at the top of
`calima/dust_gsd_collisions.f90` under `#if NGSD > 0`.

:::{table} One-to-one mapping between `pyCALIMA` and RAMSES-CALIMA (`calima/`).
:name: tbl-arch-module-map

| Physics domain | `pyCALIMA` module(s) | RAMSES-CALIMA file(s) (`calima/`) |
|---|---|---|
| **Grid, moments & closures** (`PL2M`, `EA/EAF`, remap) | `gsd/grid.py`, `gsd/pl2m.py`, `gsd/closures.py`, `gsd/remap.py` | `dust_gsd_pieces.f90`, `dust_gsd_remap.f90`, `dust_gsd.f90`, `dust_gsd_closure.f90` |
| **Optics, $T_d$, CMB & CR-UV** | `gsd/optics.py`, `gsd/materials.py`, `gsd/carbon.py` | `dust_gsd_optics.f90`, `dust_interface.f90` |
| **Charging, $P(Z)$, $D_z$ & disruption** | `gsd/charging.py`, `models/dust_charge/rt_group_charging.py`, `disruption.py` | `dust_charging.f90`, `dust_gsd_charging.f90`, `dust_gsd_sinks.f90`, `dust_gsd_isrf.f90` |
| **Multi-chain growth, sublimation & `a-C(:H)` photolysis** | `gsd/exchange.py`, `gsd/ac_processing.py`, `gsd/silicate_gems.py` | `dust_gsd_exchange.f90` |
| **Grain–grain collisions, MHD gyro, icy coag & `PairRule`** | `gsd/collisions.py`, `gsd/shattering.py`, `gsd/coagulation.py`, `gsd/velocities.py`, `gsd/pairs.py` | `dust_gsd_collisions.f90`, `dust_gsd_collide.f90` |
| **Lean PAH operator & `AnchorKernels`** | `gsd/pah_kernels.py`, `gsd/pah_cell.py` | `dust_gsd_pah_core.inc` (`module dust_gsd_pah`), `dust_gsd_update.f90`, `dust_interface.f90` |
| **Effective equilibrium ice & thermal spikes** | `gsd/ice.py`, `gsd/spikes.py`, `models/dust_radiation/carbon_heat_capacity.py` | `dust_gsd_ice_core.inc` (`module dust_gsd_ice`), `dust_gsd_collisions.f90`, `dust_interface.f90` |
| **Overflow bin, cell orchestrator & namelist init** | `gsd/cell.py` | `dust_gsd_update.f90`, `dust_commons.f90`, `dust_init.f90`, `dust_interface.f90` |

:::

### Key RAMSES Namelist Flags (`&calima_params`)

Physics extensions beyond the base two-moment solver are controlled through
`&calima_params` in `calima/dust_commons.f90` ({numref}`tbl-arch-namelist`).

:::{table} Key `NGSD=1` namelist parameters in `calima/dust_commons.f90` (`&calima_params`).
:name: tbl-arch-namelist

| Namelist parameter | Default | Physics controlled |
|---|---|---|
| `gsd_cr_uv_source` | `'crispy'` | Local CR-induced FUV field (`'crispy'`, `'heays17'`, or `'none'`), invariant to reduced speed of light $c_{\rm red}$ across charging, $T_d$, ice, and PAHs. |
| `gsd_o_sticking` | `.true.` | Smooth {cite:t}`arch-HollenbachMcKee1979` O physisorption sticking and $\mathrm{H_2O}$ thermal desorption. |
| `gsd_exact_charge_collisions` | `.true.` | Discrete $P(Z)$ Coulomb rate sums for narrow charge distributions ($\sigma_Z < 3$) with $O(1)$ product bucketing. |
| `gsd_low_ip_split` | `.true.` | Splits low-IP metal ions ($\mathrm{Mg^+}$, $\mathrm{Si^+}$, $\mathrm{Fe^+}$) from $\mathrm{H^+/He^+}$ in grain charging. |
| `gsd_cross_shattering` | `.false.` | Opt-in lockstep multi-chain cross-composition shattering (`gsd_collide_multi`). |
| `gsd_mhd_gyro` | `.true.` | {cite:t}`arch-Yan2004` MHD gyroresonance velocity (zero cost when $B = 0$). |
| `gsd_ac_photolysis`, `gsd_ac_eta_chem` | `.false.`, `0d0` | Opt-in explicit `a-C(:H)` UV photolysis ({cite:t}`arch-Alata2014`) and H-atom chemical sputtering ({cite:t}`arch-Mennella2006`). |
| `gsd_overflow_bin`, `gsd_overflow_gate` | `.false.`, `1d-6` | Wide top overflow bin with passive/active mass-share gate (zero copy when off). |
| `gsd_pah_lean`, `gsd_pah_nbins`, `gsd_pair_rule` | `.false.`, `0`, `.false.` | Lean per-cell PAH operator (`AnchorKernels`, `SeamChargeState`), `PairRule` across $a_{\rm mol}$, and optional `gsd_pah_fold` fullerene folding. |
| `gsd_ice_effective`, `gsd_ice_spikes`, `gsd_ice_coag`, `gsd_ice_gamma` | `.false.`, `.false.`, `.false.`, `370d0` | Global O-closure ice, analytic $28\times 20$ thermal-spike tables, and icy coagulation (requires `gsd_ice_effective` & `gsd_o_sticking`). |

:::

---

## 3. Computational Expense Relative to Vanilla RTZ

To quantify the real runtime cost of the final two-moment solver in RAMSES, we
benchmark identical 4-rank 1-D RTZ cooling slabs (`slab1d`, 256 cells, 5
substeps, GNU Fortran 15 / OpenMPI 5 `-O3`) across four configurations:

1. **Vanilla RTZ (`CALIMA=0`):** non-equilibrium RTZ cooling and metal
   chemistry without dust;
2. **1-moment CALIMA (`NGSD=0`):** legacy single-moment dust model (4 dust
   bins + 2 PAH bins);
3. **2-moment GSD (`NGSD=1`, legacy RTZ):** two-moment solver (4 dust bins +
   2 PAH bins, two conserved moments per bin) on the legacy RTZ ODE solver;
4. **2-moment GSD (`NGSD=1`, `ros2_core` + R6–R12 optimisations):** final
   two-moment solver coupled to the implicit `ros2_core` RTZ solver with
   two-moment `gsd_precool` drift caching (`gsd_precool_cache_tol = 1d-2`),
   Stage-2 `rates_only` propagation, per-U-node lazy table collapse, and
   charging/disruption/collision fast-paths.

Benchmarks are run in two ISM regimes that bracket cooling stiffness: a
**diffuse warm slab** ($n_{\rm H}\sim 10^2\,\mathrm{cm^{-3}}$, optically thin
radiative cooling) and a **dense cold slab** ($n_{\rm H}\sim 10^6\,\mathrm{cm^{-3}}$,
strong CR-UV mixing and rapid grain–grain collisions). Results are shown in
{numref}`tbl-arch-cost` and {numref}`fig-arch-cost`.

:::{table} Measured 4-rank `slab1d` cooling wall time and overhead relative to vanilla RTZ (`CALIMA=0`).
:name: tbl-arch-cost

| Configuration | Diffuse warm ($n_{\rm H}\sim 10^2\,\mathrm{cm^{-3}}$) [s] | Ratio vs vanilla RTZ | Dense cold ($n_{\rm H}\sim 10^6\,\mathrm{cm^{-3}}$) [s] | Ratio vs vanilla RTZ |
|---|---:|---:|---:|---:|
| **Vanilla RTZ (`CALIMA=0`, no dust)** | 1.32 | $1.0\times$ | 3.49 | $1.0\times$ |
| **1-moment CALIMA (`NGSD=0`, 4d + 2p)** | 4.91 | $3.7\times$ | 5.19 | $1.5\times$ |
| **2-moment GSD (`NGSD=1`, legacy RTZ)** | 32.20 | $24.4\times$ | 38.53 | $11.0\times$ |
| **2-moment GSD (`NGSD=1`, `ros2_core` + R6–R12)** | **5.89** | **$4.5\times$** | **4.65** | **$1.3\times$** |

:::

```{figure} ../_static/guide/cooling_cost_trajectory.png
:name: fig-arch-cost
:width: 100%
:alt: Absolute cooling wall time and overhead factor relative to vanilla RTZ in diffuse warm and dense cold 1-D RTZ slabs.

Measured 4-rank cooling wall times on identical 256-cell 1-D RTZ slabs.
(a) Absolute cooling time across vanilla RTZ (no dust), 1-moment CALIMA,
2-moment GSD on the legacy RTZ solver, and the final optimised 2-moment GSD
solver (`ros2_core` + R6–R12: $5.47\times$ faster in diffuse gas and
$8.29\times$ faster in dense gas). (b) Overhead factor relative to vanilla RTZ.
```

:::{admonition} Performance notes for 3-D simulations
:class: calima-extra

1. **Cooling-only ratio vs full 3-D step cost:** {numref}`tbl-arch-cost`
   measures *cooling-substep* wall time in a 1-D slab where hydrodynamics,
   gravity, and RT advection are negligible. With `ros2_core` and the R6–R12
   optimisations, the two-moment GSD cooling cost drops to $4.5\times$ vanilla
   RTZ in diffuse warm gas (only $1.2\times$ legacy 1-moment CALIMA) and
   $1.3\times$ vanilla RTZ in dense cold gas (faster than legacy 1-moment
   CALIMA). In full 3-D AMR galaxy simulations where hydro, Poisson gravity,
   and RT transport account for a substantial fraction of the step, the
   end-to-end wall-time overhead is correspondingly smaller.
2. **Negligible marginal cost of ice and thermal spikes:** Enabling the full
   effective ice + thermal-spike + icy-coagulation stack adds only $+3.9\%$ in
   dense gas ($+11.0\%$ in diffuse gas) over default `NGSD=1`, because the
   $28\times 20$ spike tables are built once at startup (`23.3 ms` for 5
   materials), grains above $a_{\rm cut}\approx 5.8\text{–}9.8\,\mathrm{nm}$
   are skipped in $O(1)$, and icy coagulation short-circuits to the bare
   fast-path whenever $f_{\rm bare}\ge 1 - 10^{-12}$.
3. **Key algorithmic speedups built into the final solver:** Implicit
   `ros2_core` RTZ integration with Stage-2 `rates_only` propagation and
   two-moment `gsd_precool` drift caching (`gsd_precool_cache_tol = 1d-2`);
   per-U-node lazy table collapse (`gsd_collapse_rtr`/`gsd_values`) and $O(1)$
   generation invalidation; precomputed DS87 $\theta(\nu)$ tables, cold-gas
   `u_delta_zero` fast-path, and compact active-group lists in `kernels()`;
   LG5 PCHIP model $P(Z)$ for wide distributions ($Z_\sigma \ge 3$); early
   upper-tail exit (`LN_STOP = -120`) and single-pass fast path in
   `gsd_disruption_samples`; and `exp(0)`-free symmetric `charged_rates` plus
   1-stage MPE fast-path in `gsd_collide`.
:::

---

## 4. Memory Footprint Relative to Vanilla RTZ & Production Layouts

Memory overhead has two distinct components in RAMSES: **per-cell advected
hydro variables (`NVAR`)**, which scale with total AMR cell count, and **static
lookup tables**, which are stored in MPI-3 node-shared memory (`node_shared`)
whenever possible so per-rank RAM stays small on high-core-count nodes
({numref}`tbl-arch-memory` and {numref}`fig-arch-mem-parity`).

In 3-D RTZ without dust (`CALIMA=0`), RAMSES advects `NVAR = 72` variables per
cell (5 hydro variables + 1 passive metallicity + 66 RTZ ion/element scalars).
Adding 1-moment CALIMA (4 dust + 2 PAH) adds `+6` scalars (`NVAR = 78`,
`1.08×` vanilla RTZ); the two-moment GSD adds `2 N_g` scalars per dust chain
(`N_i` and `M_i`) plus `2 N_{\rm PAH}` scalars for molecular bins, with **zero**
additional scalars for ice mantles, thermal spikes, or internal PAH
charge/hydrogenation states.

:::{table} Per-cell hydro memory (`NVAR` in 3-D RTZ) and static lookup-table footprint relative to vanilla RTZ.
:name: tbl-arch-memory

| Configuration | Dust + PAH scalars | Total 3-D `NVAR` | `NVAR` vs vanilla RTZ | Grain optics & WDB06 tables | PAH anchors (`node_shared`) | Effective table RAM / rank (64-core node) |
|---|---:|---:|---:|---:|---:|---:|
| **Vanilla RTZ (`CALIMA=0`, no dust)** | 0 | 72 | $1.00\times$ | $0\,\mathrm{MiB}$ | $0\,\mathrm{MiB}$ | $0\,\mathrm{MiB}$ |
| **1-moment CALIMA (`NGSD=0`, 4d + 2p)** | 6 | 78 | $1.08\times$ | $46.8\,\mathrm{MiB}$ | $0\,\mathrm{MiB}$ | $46.8\,\mathrm{MiB}$ |
| **2-moment GSD (`NGSD=1`, 4d + 2p)** | 12 | 84 | $1.17\times$ | $64.0\,\mathrm{MiB}$ | $0\,\mathrm{MiB}$ | $64.0\,\mathrm{MiB}$ |
| **3-chain compact (`N_g = 8` + PAHs)** | 56 | 128 | $1.78\times$ | $27.0\,\mathrm{MiB}$ (compacted `f32`) | $176.1\,\mathrm{MiB/node}$ | $29.8\,\mathrm{MiB}$ |
| **3-chain high-accuracy (`N_g = 16` + PAHs)** | 104 | 176 | $2.44\times$ | $53.0\,\mathrm{MiB}$ (compacted `f32`) | $176.1\,\mathrm{MiB/node}$ | $55.8\,\mathrm{MiB}$ |
| **3-chain reference (`N_g = 32` + PAHs)** | 200 | 272 | $3.78\times$ | $105.0\,\mathrm{MiB}$ (compacted `f32`) | $176.1\,\mathrm{MiB/node}$ | $107.8\,\mathrm{MiB}$ |

:::

The analytic thermal-spike tables require only **$4.7\,\mathrm{KB/chain}$**
($9.4\,\mathrm{KB}$ for C+Sil, $14.1\,\mathrm{KB}$ for C+Sil+Fe), and the icy
coagulation state uses $0.6\,\mathrm{KB}$ per rank — negligible compared to the
grain and PAH tables.

```{figure} ../_static/guide/memory_and_parity.png
:name: fig-arch-mem-parity
:width: 100%
:alt: Per-cell hydro NVAR count and static lookup-table RAM per rank relative to vanilla RTZ across CALIMA layouts.

Memory footprint relative to vanilla 3-D RTZ (`NVAR = 72`). (a) Total advected
hydro variables per AMR cell across 1-moment, 2-moment 4d+2p, and 3-chain
production grids (`N_g = 8, 16`). (b) Static lookup-table memory per MPI rank
on a 64-core node, showing compacted `float32` grain tables and node-shared
PAH anchor tables (`176.1 MiB / 64 = 2.75 MiB/rank`).
```

### Recommended RAMSES Production Configurations

- **Compact 3-D galaxy production (`N_g = 8` bins/chain, 56 scalars for 3
  chains + PAHs):** `NVAR = 128` ($1.78\times$ vanilla RTZ per cell) and
  $\sim 30\,\mathrm{MiB/rank}$ total table RAM on 64-core nodes, achieving
  $3.9\%$ $D/G$ and $5.3\%$ $\langle a \rangle_M$ accuracy relative to a
  high-resolution reference grid.
- **High-accuracy / resolved-ISM production (`N_g = 16` bins/chain, 104
  scalars):** `NVAR = 176` ($2.44\times$ vanilla RTZ per cell) and
  $\sim 56\,\mathrm{MiB/rank}$ table RAM, achieving $1.05\%$ $D/G$ and $2.4\%$
  $\langle a \rangle_M$ accuracy.

---

## 5. Verification & Multi-Regime Validation

Every Fortran operator in `calima/` is verified directly against the `pyCALIMA`
Python reference ({numref}`tbl-arch-parity`), and the legacy `NGSD=0` build
passes all 6 reference-compared `tier1` regression tests bit-identically.

:::{table} Numerical parity between RAMSES-CALIMA Fortran operators and `pyCALIMA`.
:name: tbl-arch-parity

| Operator | Test scope | Max relative error | Notes |
|---|---|---|---|
| `AnchorKernels.solve` | 3 PAH anchors (`C24`, `C54`, `C96`) $\times$ 5 ISM regimes | $1.10\times 10^{-14}$ | `0.075 / 0.345 / 1.505 ms/solve` in `-O3` |
| `S_eff` PAH–grain sticking | Full size & radiation sweep | $4.80\times 10^{-15}$ | Exact match to `pairs.S_eff` |
| `gsd_pah_advance` | Stiff $k\Delta t = 50$, cage folding, C erosion | $1.01\times 10^{-14}$ | Mass conservation $2.81\times 10^{-15}$ |
| `PairRule` (`K_stick`, `K_dest`) | Neutral & charged, `mol+mol = 0`, cross-shatter skip | $2.43\times 10^{-15}$ | Exact `mol+mol = 0` |
| `SpikeYieldTable` `dN` & `rate_per_G0` | All 5 materials (`sil`, `mg_sil`, `C`, `gr`, `Fe`) | $4.06\times 10^{-13}$ / $2.91\times 10^{-12}$ | Built in `23.3 ms`; exact $a_{\rm cut}$ |
| `SpikeYieldTable.desorption_flux` | Lit RT, dark + CR-UV only, combined | $3.78\times 10^{-13}$ | CR-UV spikes active in dark gas |
| `equilibrium_ice_multi` | 4 ISM regimes + multi-chain O closure + PAH mask | $2.23\times 10^{-14}$ | Global O conservation `0.00e+00` |
| Icy coagulation | Silicate, graphite, iron ($\gamma_{\rm ice} < \gamma_{\rm Fe}$) | $4.38\times 10^{-15}$ (neutral) | $f_{\rm bare} = 1$ bit-identical to OFF |
| 4-regime coupled evolution (`1 Myr`) | WNM, CNM, PDR, dense core | $2.04\times 10^{-16}$ | Exact O & dust-mass conservation |

:::

To validate the coupled multi-chain physics end-to-end, a 2-chain (graphite +
silicate, 8 bins each, $5\,\text{\AA}$ to $0.3\,\mu\mathrm{m}$) population is
evolved for $1\,\mathrm{Myr}$ across four canonical ISM regimes — WNM
($8000\,\mathrm{K}$), CNM ($80\,\mathrm{K}$), diffuse PDR ($300\,\mathrm{K}$,
$G_0 = 100$), and a dark dense core ($12\,\mathrm{K}$,
$n_{\rm H}=10^5\,\mathrm{cm^{-3}}$, CR-UV active). The coupled solver recovers
turbulent shattering in WNM, CR-UV thermal-spike stripping of nano-grains
($f_{\rm bare}(5\,\text{\AA}) = 0.492$) alongside full freeze-out on large
grains ($f_{\rm bare}(0.2\,\mu\mathrm{m}) = 0.000$, $96.5\%$ gas O depletion),
and accelerated icy coagulation growth in dense cores ({numref}`fig-arch-t2`),
while conserving global oxygen and total dust mass to machine precision
($\le 2.04\times 10^{-16}$).

```{figure} ../_static/guide/t2_multiregime_validation.png
:name: fig-arch-t2
:width: 100%
:alt: Four-regime multi-chain ISM validation showing ice coverage, O-budget closure, and 1 Myr collisional grain evolution.

Coupled two-chain validation across WNM, CNM, diffuse PDR, and dark dense-core
conditions with cross-shattering, effective ice, thermal spikes, and icy
coagulation enabled. (a) Ice-free fraction $f_{\rm bare}$ on $5\,\text{\AA}$
nano-grains versus $0.2\,\mu\mathrm{m}$ large grains and retained gas-phase
oxygen fraction $n_{\rm O,eff}/n_{\rm O}$. (b) Evolution of the mass-weighted
mean grain radius over $1\,\mathrm{Myr}$.
```

:::{admonition} Current limitations and planned extensions
:class: calima-open

1. **MHD cell $|B|$ wiring (`SOLVERmhd`):** MHD gyroresonance velocities are
   implemented and verified in `dust_gsd_collisions.f90`; passing cell-centred
   $|B|$ from `hydro/cooling_fine.f90` is a one-line hook when running MHD
   simulations.
2. **Advected fullerene cage tracer:** `gsd_pah_fold` defaults to `.false.`
   and tracks cage formation in a diagnostic ledger until a dedicated advected
   cage-mass scalar is added to `NVAR`.
3. **Include-file rebuild note:** Because `calima/dust_gsd_pah_core.inc` and
   `calima/dust_gsd_ice_core.inc` are included via `#include` without modifying
   RAMSES Makefiles, editing either `.inc` file requires removing
   `dust_gsd_collisions.o` before rebuilding.
:::

## References

```{bibliography}
:filter: docname in docnames
:keyprefix: arch-
:labelprefix: arch-
```
