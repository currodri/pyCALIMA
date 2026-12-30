(calima-gsd-architecture)=
# CALIMA Two-Moment GSD & PAH Architecture (pyCALIMA & RAMSES)

This technical guide explains how the coupled two-moment grain-size distribution
(GSD), PAH photophysics, and effective water-ice/thermal-spike model works
end-to-end across **pyCALIMA** (`pycalima.gsd`, `pycalima.pahchem`,
`pycalima.models`) and **RAMSES-CALIMA** (`calima/` compiled with `NGSD=1`).
It serves as the single architectural reference for:

- how the physical operators are split and coupled in one RTZ cooling substep;
- how every Python module maps 1-to-1 onto its Fortran counterpart in RAMSES;
- the exact parity, regression, and multi-regime validation gates;
- the measured computational cost (`L5` paired cooling benchmarks) and full
  per-rank / node-shared **Memory Footprint Ledger**;
- recommended RAMSES production layouts and namelist configurations.

:::{note}
Like the {doc}`/physics/index` pages, this guide uses numbered hyperlinked
equations (`Eq. (N)`), numbered tables and figures (`Table N`, `Figure N`),
clickable blue citations linked to `## References`, and semantic callout boxes:
**teal** (`calima-extra`) for architecture/method details, **amber**
(`calima-choice`) for design choices, and **crimson** (`calima-open`) for
remaining caveats and future extensions.
:::

---

## 1. End-to-End Physical Model & Operator Split

CALIMA evolves an arbitrary number of grain-composition chains (typically
carbonaceous `themis_ac`/`graphite`, Mg-rich or GEMS silicate `mg_silicate`/
`silicate`, and metallic `iron`) on an arbitrary graded `MassGrid` with
conserved bin mass edges $m_{i-1/2} < m_{i+1/2}$ and mass ratio
$\eta_i = m_{i+1/2}/m_{i-1/2}$. Every bin advects **two conserved moments** —
number density $N_i$ [$\mathrm{cm^{-3}}$] and mass density $M_i$
[$\mathrm{g\,cm^{-3}}$] — represented inside each bin by the dimensionless
mean-mass coordinate

$$
s_i = \frac{M_i / (N_i\,m_{i-1/2}) - 1}{\eta_i - 1} \in [0, 1],
$$ (eq-arch-state)

which determines the intra-bin size reconstruction (`PL2M` or `EA/EAF` fronts;
see {doc}`/physics/gsd/index`). Below the molecular–grain seam
$a_{\rm mol} \approx 1.06\,\mathrm{nm}$ ($N_{\rm C} \approx 400$), the lowest
bins of the carbonaceous chain are governed by CALIMA's microphysical PAH
operator ({doc}`/physics/pah-photophysics/index`,
{doc}`/physics/gsd/pah-seam-and-kernels`).

Every RTZ sub-step $\Delta t$ follows a strict two-stage operator split shared
identically between `pycalima.gsd.cell` and RAMSES `calima/dust_interface.f90`:

1. **Pre-cool stage (`cell.precool` $\leftrightarrow$ `gsd_precool`):**
   Computes per-bin area nodes $(a^*_i, w_i)$, equilibrium dust temperatures
   $T_{d,i}$ (including CMB and CR-UV heating), equilibrium grain charge
   distributions $P_i(Z)$ (with WDB06 RT-group tables, low-IP ion splitting,
   and disruption-law charge cap), Coulomb focusing factors $D_{i,z}$,
   photoelectric heating $\Gamma_i$, recombination cooling $\Lambda_i$,
   grain-assisted ion recombination $\alpha_i$, electrostatic disruption
   samples, effective per-bin water-ice coverage $f_{{\rm bare},i}$ with global
   oxygen-budget closure and single-photon thermal spikes, and molecular-bin
   PAH equilibrium $(Z, N_{\rm H})$ via `AnchorKernels`.
2. **Cell update stage (`cell.update` $\leftrightarrow$ `gsd_cell_update`):**
   Advances $(N_i, M_i)$ and the shared gas-phase elemental abundances
   $n_e$ [$\mathrm{cm^{-3}}$] over $\Delta t$ in fixed physical order:
   1. **Grain–grain collisions** (coagulation with `ICE-I3` bare/bare-ice/ice-ice
      blending, self-shattering, optional cross-chain shattering, Ormel & Cuzzi
      turbulence + MHD gyroresonance, exact discrete $P(Z)$ Coulomb sums, and
      carbon `PairRule` across $a_{\rm mol}$);
   2. **Electrostatic disruption** (catastrophic Coulomb explosion cascade +
      ion field emission erosion);
   3. **Thermal sputtering** (exact characteristic remap with ZBL/PRAL
      size-corrected yields);
   4. **Simultaneous multi-chain gas–grain exchange** (backward-Euler accretion
      & sublimation sharing gas-phase C, O, Mg, Si, Fe across all chains, plus
      optional explicit `a-C(:H)` UV photolysis and H-atom chemical sputtering);
   5. **Analytic PAH evolution** (`gsd_pah_advance`: stiff fragment inflow from
      grain shattering balanced against photolysis, CR/hot-gas destruction,
      sequential C erosion, and optional `U45` fullerene cage folding).

```{mermaid}
%%{init: {"themeVariables": {"fontSize": "15px"}, "flowchart": {"nodeSpacing": 30, "rankSpacing": 42}}}%%
flowchart TB
    subgraph Offline["Offline microphysics & export (pyCALIMA)"]
        m1["pycalima.models<br/>(Optics, WDB06, Sputtering, Sublimation)"]
        m2["pycalima.pahchem<br/>(TD-DFT, Cascade, AnchorKernels v4)"]
        exp["calima-export / export_freeze<br/>(float32 tables + v4 .bin anchors)"]
        m1 --> exp
        m2 --> exp
    end
    subgraph Runtime["Per-cell RTZ substep (RAMSES calima/, NGSD=1)"]
        pre["Stage 1: gsd_precool<br/>a* -> T_d -> P(Z) & D_z -> Ice f_bare & Spikes -> PAH solve"]
        upd["Stage 2: gsd_cell_update<br/>Collide (ICE-I3/PairRule) -> Explode -> Sputter -> Multi-chain Exchange -> PAH advance"]
        pre --> upd
    end
    exp -->|"node_shared (1 copy/node)"| Runtime
```

:::{admonition} Design choice: Zero extra hydro tracers for ice and PAHs
:class: calima-choice

Advecting per-bin water-ice mantles or per-charge/hydrogenation PAH states as
hydro scalars would double `NVAR` in 3-D galaxy simulations. Instead, CALIMA
closes the multi-chain water-ice oxygen budget algebraically in `gsd_precool`
(`ICE-I2`, {doc}`/physics/gsd/ice-and-stochastic-heating`) and solves the
internal PAH $(Z, N_{\rm H})$ equilibrium per cell from compact node-shared
`AnchorKernels` tables ({doc}`/physics/gsd/pah-seam-and-kernels`). Both
operators add **+0 bytes** to RAMSES `NVAR`.
:::

---

## 2. Implementation Architecture: `pyCALIMA` $\leftrightarrow$ RAMSES Mapping

A core engineering requirement of the RAMSES port is **strict modularity**:
every new physics module, data structure, and optimization lives exclusively
inside `calima/` under `#if NGSD > 0`, with **zero Makefile edits**, **zero
non-`calima/` source edits**, and **bit-identical `NGSD=0` regression** against
`origin/staging`. Large self-contained modules (`dust_gsd_pah` and
`dust_gsd_ice`) are stored in `.inc` files included via `#include` at the top
of `calima/dust_gsd_collisions.f90` under `#if NGSD > 0`, ensuring clean
dependency ordering without touching any build file.

:::{table} One-to-one mapping between `pyCALIMA` (`main` `c568083`) and RAMSES-CALIMA (`feature/gsd` `a0f36f8e`).
:name: tbl-arch-module-map

| Physics domain | `pyCALIMA` module(s) | RAMSES-CALIMA file(s) (`calima/`) | Port topic(s) |
|---|---|---|---|
| **Grid, moments & closures** (`PL2M`, `EA/EAF`, remap) | `gsd/grid.py`, `gsd/pl2m.py`, `gsd/closures.py`, `gsd/remap.py` | `dust_gsd_pieces.f90`, `dust_gsd_remap.f90`, `dust_gsd.f90`, `dust_gsd_closure.f90` | Base + R3 |
| **Optics, $T_d$, CMB & CR-UV** | `gsd/optics.py`, `gsd/materials.py`, `gsd/carbon.py` | `dust_gsd_optics.f90`, `dust_interface.f90` | Base + R0c |
| **Charging, $P(Z)$, $D_z$ & disruption** | `gsd/charging.py`, `models/dust_charge/rt_group_charging.py`, `disruption.py` | `dust_charging.f90`, `dust_gsd_charging.f90`, `dust_gsd_sinks.f90`, `dust_gsd_isrf.f90` | Base + R0b + R5a + R5b |
| **Multi-chain growth, sublimation & `a-C(:H)` photolysis** | `gsd/exchange.py`, `gsd/ac_processing.py`, `gsd/silicate_gems.py` | `dust_gsd_exchange.f90` | Base + R1 |
| **Grain–grain collisions, MHD gyro, `ICE-I3` & `PairRule`** | `gsd/collisions.py`, `gsd/shattering.py`, `gsd/coagulation.py`, `gsd/velocities.py`, `gsd/pairs.py` | `dust_gsd_collisions.f90`, `dust_gsd_collide.f90` | Base + R1 + R2 + R4 + R5b |
| **Lean PAH operator & `AnchorKernels` v4** | `gsd/pah_kernels.py`, `gsd/pah_cell.py` | `dust_gsd_pah_core.inc` (`module dust_gsd_pah`), `dust_gsd_update.f90`, `dust_interface.f90` | R2 |
| **Effective equilibrium ice & thermal spikes** | `gsd/ice.py`, `gsd/spikes.py`, `models/dust_radiation/carbon_heat_capacity.py` | `dust_gsd_ice_core.inc` (`module dust_gsd_ice`), `dust_gsd_collisions.f90`, `dust_interface.f90` | R4 |
| **Overflow bin, cell orchestrator & namelist init** | `gsd/cell.py` | `dust_gsd_update.f90`, `dust_commons.f90`, `dust_init.f90`, `dust_interface.f90` | R0a–R5b |

:::

### Key RAMSES Namelist Flags (`&calima_params`)

All newly ported physics modules are **opt-in** (defaulting to OFF or backwards-
compatible settings) so existing simulations remain reproducible while new runs
can activate individual processes cleanly ({numref}`tbl-arch-namelist`).

:::{table} Key `NGSD=1` namelist parameters in `calima/dust_commons.f90` (`&calima_params`).
:name: tbl-arch-namelist

| Namelist parameter | Default | Physics enabled & coupling constraints |
|---|---|---|
| `gsd_cr_uv_source` | `'crispy'` | Local CR-induced FUV field (`'crispy'`, `'heays17'`, or `'none'`), $c_{\rm red}$-invariant across charging, $T_d$, ice, and PAHs. |
| `gsd_o_sticking` | `.true.` | Smooth {cite:t}`arch-HollenbachMcKee1979` O physisorption sticking and $\mathrm{H_2O}$ thermal desorption. |
| `gsd_exact_charge_collisions` | `.true.` | Discrete $P(Z)$ Coulomb rate sums for narrow charge distributions ($\sigma_Z < 3$) with $O(1)$ product bucketing. |
| `gsd_low_ip_split` | `.true.` | Splits low-IP metal ions ($\mathrm{Mg^+}$, $\mathrm{Si^+}$, $\mathrm{Fe^+}$) from $\mathrm{H^+/He^+}$ in grain charging. |
| `gsd_cross_shattering` | `.false.` | Opt-in lockstep multi-chain cross-composition shattering (`gsd_collide_multi`). |
| `gsd_mhd_gyro` | `.true.` | {cite:t}`arch-Yan2004` MHD gyroresonance velocity (zero cost when $B = 0$). |
| `gsd_ac_photolysis`, `gsd_ac_eta_chem` | `.false.`, `0d0` | Opt-in explicit `a-C(:H)` UV photolysis ({cite:t}`arch-Alata2014`) and H-atom chemical sputtering ({cite:t}`arch-Mennella2006`). |
| `gsd_overflow_bin`, `gsd_overflow_gate` | `.false.`, `1d-6` | Wide top overflow bin with passive/active mass-share gate (zero copy when off). |
| `gsd_pah_lean`, `gsd_pah_nbins`, `gsd_pair_rule` | `.false.`, `0`, `.false.` | Lean per-cell PAH operator (`AnchorKernels` v4, `SeamChargeState`), `PairRule` across $a_{\rm mol}$, and `U45` `gsd_pah_fold`. |
| `gsd_ice_effective`, `gsd_ice_spikes`, `gsd_ice_coag`, `gsd_ice_gamma` | `.false.`, `.false.`, `.false.`, `370d0` | Global O-closure ice (`ICE-I2`), analytic $28\times 20$ thermal-spike tables (`CODE D9`), and icy coagulation (`ICE-I3`; requires `gsd_ice_effective` & `gsd_o_sticking`). |

:::

---

## 3. Verification, Parity & Multi-Regime Validation

Every topic (`R0a`–`R5b`) passed a mandatory six-gate verification pipeline on
`megatron` (GNU Fortran 15 / OpenMPI 5, `-O3`):

1. **Three production builds:** `bin_r3_ngsd0` (`NGSD=0`), `bin_r3_ngsd1`
   (`NGSD=1`, 3-D), and `bin_r3_slab1d` (`NGSD=1`, 1-D PDR/cooling slab).
2. **L2 operator parity vs frozen `pyCALIMA main` (`c568083`):** Direct
   comparison of standalone Fortran drivers linked against `bin_r3_slab1d`
   objects against the Python reference ({numref}`fig-arch-mem-parity`b and
   {numref}`tbl-arch-parity`).
3. **L3 `NGSD=0` regression (`tier1`):** All 8 active suite tests PASS and all
   6 reference-compared tests (`t1_eq_calima`, `t1_eq_rtz`, `t1_pdr_calima`,
   `t1_pdr_isrf`, `t1_sink_accretion`, `t1_tva_shell`) are **byte-identical**
   (`identical 0`).
4. **T2 multi-regime physics validation:** Coupled 2-chain (graphite + silicate,
   8 bins each, $5\,\text{\AA}$ to $0.3\,\mu\mathrm{m}$) integration over
   $1\,\mathrm{Myr}$ across four canonical ISM environments — WNM ($8000\,\mathrm{K}$),
   CNM ($80\,\mathrm{K}$), diffuse PDR ($300\,\mathrm{K}$, $G_0 = 100$), and
   dark dense core ($12\,\mathrm{K}$, $n_{\rm H}=10^5\,\mathrm{cm^{-3}}$,
   CR-UV active) — confirming exact global oxygen conservation
   ($\le 1.93\times 10^{-16}$), exact dust mass conservation
   ($\le 2.04\times 10^{-16}$), turbulent shattering in WNM, CR-UV thermal-spike
   stripping of nano-grains ($f_{\rm bare}(5\,\text{\AA}) = 0.492$) alongside
   complete freeze-out on large grains ($f_{\rm bare}(0.2\,\mu\mathrm{m}) = 0.000$,
   $96.5\%$ gas O depletion), and enhanced icy coagulation growth in dense cores
   ({numref}`fig-arch-t2`).

:::{table} Summary of measured L2 parity and conservation gates against frozen `pyCALIMA main` (`c568083`).
:name: tbl-arch-parity

| Operator / gate | Test scope | Max relative error | Notes |
|---|---|---|---|
| `AnchorKernels.solve` (R2) | 3 anchors (`C24`, `C54`, `C96`) $\times$ 5 regimes | $1.10\times 10^{-14}$ | `0.075 / 0.345 / 1.505 ms/solve` in `-O3` |
| `S_eff` PAH–grain sticking (R2) | Full size & radiation sweep | $4.80\times 10^{-15}$ | Matches `pairs.S_eff` |
| `gsd_pah_advance` (R2) | Stiff $k\Delta t = 50$, `U45` fold, C erosion | $1.01\times 10^{-14}$ | Mass conservation $2.81\times 10^{-15}$ |
| `PairRule` (`K_stick`, `K_dest`) (R2) | Neutral & charged, `mol+mol = 0`, `XSKIP` | $2.43\times 10^{-15}$ | Exact `mol+mol = 0` & cross-shatter skip |
| `SpikeYieldTable` `dN` & `rate_per_G0` (R4) | All 5 materials (`sil`, `mg_sil`, `C`, `gr`, `Fe`) | $4.06\times 10^{-13}$ / $2.91\times 10^{-12}$ | 5 tables built in `23.3 ms`; exact `a_cut` |
| `SpikeYieldTable.desorption_flux` (R4) | Lit RT, dark + CR-UV only, combined | $3.78\times 10^{-13}$ | CR-UV spikes active in dark cells |
| `equilibrium_ice_multi` (R4) | 4 regimes + multi-chain O closure + PAH mask | $2.23\times 10^{-14}$ | Global O conservation `0.00e+00` |
| `ICE-I3` icy coagulation (R4) | Silicate, graphite, iron ($\gamma_{\rm ice} < \gamma_{\rm Fe}$) | $4.38\times 10^{-15}$ (neutral) | `f_bare = 1` **bit-identical (`0.0`)** to OFF |
| T2 4-regime coupled evolution (R5b) | WNM, CNM, PDR, Dense Core (`1 Myr`) | $2.04\times 10^{-16}$ | Exact O & mass conservation |

:::

```{figure} ../_static/guide/t2_multiregime_validation.png
:name: fig-arch-t2
:width: 100%
:alt: T2 four-regime multi-chain validation showing ice coverage, O-budget closure, and 1 Myr collisional grain evolution.

End-to-end T2 validation across WNM, CNM, diffuse PDR, and dark dense-core
conditions with the full R0–R4 physics stack enabled. (a) Ice-free fraction
$f_{\rm bare}$ on $5\,\text{\AA}$ nano-grains versus $0.2\,\mu\mathrm{m}$ large
grains and retained gas-phase oxygen fraction $n_{\rm O,eff}/n_{\rm O}$.
(b) Evolution of the mass-weighted mean grain radius over $1\,\mathrm{Myr}$
under cross-shattering and `ICE-I3` icy coagulation.
```

---

## 4. Computational Performance & Cost Optimisations (R5a + R5b)

Computational cost is measured with paired 4-rank `slab1d` benchmarks on
dedicated SMT sibling core pairs (`106–109` vs `234–237` on `megatron`, 2
swapped-core replicates per configuration) across two regimes that bracket ISM
cooling stiffness: **`b1e2`** (warm/diffuse, $n_{\rm H} \sim 10^2\,\mathrm{cm^{-3}}$)
and **`c1e6`** (cold/dense, $n_{\rm H} \sim 10^6\,\mathrm{cm^{-3}}$ with strong
CR-UV mixing and high collisional rates).

Two targeted, profile-driven optimisation passes inside `calima/` cut total
cooling wall time by **$-28.5\%$ (`b1e2`)** and **$-28.6\%$ (`c1e6`)** while
preserving physical accuracy ({numref}`fig-arch-cost` and
{numref}`tbl-arch-cost`):

- **Topic R5a (`dust_charging.f90`, `dust_gsd_charging.f90`):** Fast-return
  `rtgroups_gsd_node` + `gsd_generation` reuse, outward `rtgroups_gsd_pz` walk
  reusing `LG5` `pz_gg`, early-reach `rtgroups_gsd_disruption` with `skip_k`,
  and solve-free lower edge `rr(1)` (`-8.37%` on `b1e2`, `-17.05%` on `c1e6`).
- **Topic R5b (`dust_charging.f90`, `dust_gsd_update.f90`,
  `dust_gsd_collisions.f90`):**
  1. **Lazy per-bracket `gsd_collapse_rtr`** in `gsd_generation`: collapses only
     the 2 active bracketing radius tables (`jr`, `jr+1`) instead of all
     `16–32` per bin (also fixing a pre-existing shared-edge staleness bug).
  2. **`gsd_law_nodes` fast exit** in `gsd_cell_update`: skips `nb × 33`
     disruption-law evaluations whenever every sample step satisfies
     $\ln k \le \ln(10^{-20}/\Delta t) - 10^{-9}$.
  3. **`sqrt`/`exp`-free `crf_bare` & `crf_shat`** in `charged_rates`:
     precomputes $\alpha^2$, $v_c^2$, and $\exp(-\alpha^2 v_c^2)$ once per pair
     and applies an exact $746$ underflow skip for shattering across all 5
     charge-sum sites.

:::{table} L5 paired 4-rank `slab1d` cooling wall-time benchmarks on `megatron` (2-rep swapped cores, SMT `106–109` vs `234–237`).
:name: tbl-arch-cost

| Benchmark & mode | Pre-R5a (R3) [s] | After R5a [s] | After R4 [s] | After R5b [s] | R5b vs R4 | Cumulative vs R3 | `output_00003` vs R4 |
|---|---:|---:|---:|---:|---:|---:|---|
| **`b1e2` (default)** | 66.13 | 60.59 | 57.60 | **47.26** | **$-17.95\%$** | **$-28.5\%$** | Bit-identical (`0/4`) |
| **`b1e2` (R4 ice+spikes+coag ON)** | — | — | 56.20 | **50.65** | **$-9.87\%$** | — | Bit-identical (`0/4`) |
| **`c1e6` (default)** | 81.29 | 67.43 | 64.70 | **58.06** | **$-10.27\%$** | **$-28.6\%$** | `max_rel = 5.80e-3` |
| **`c1e6` (R4 ice+spikes+coag ON)** | — | — | 65.58 | **59.09** | **$-9.88\%$** | — | Bit-identical (`0/4`) |

:::

```{figure} ../_static/guide/cooling_cost_trajectory.png
:name: fig-arch-cost
:width: 100%
:alt: Cumulative L5 cooling cost trajectory from R3 through R5a and R5b and swapped-core R5b vs R4 comparison.

Measured 4-rank `slab1d` cooling wall times on `megatron`. (a) Cumulative
$-28.5\%$ (`b1e2`) and $-28.6\%$ (`c1e6`) speedup across R5a and R5b.
(b) 2-replicate swapped-core comparison of R5b against R4 with default flags
and with the full R4 ice/spike/icy-coagulation stack active.
```

:::{admonition} Why enabling R4 ice + spikes + icy coagulation adds negligible (or negative) overhead
:class: calima-extra

`SpikeYieldTable` is precomputed once at startup (`23.3 ms` for 5 materials)
and skips every grain above $a_{\rm cut} \approx 5.8\text{–}9.8\,\mathrm{nm}$
in $O(1)$. `equilibrium_ice_multi` is a single closed-form pass over `ndust`
bins per cell (`< 1 μs`), and `ICE-I3` short-circuits to the bare fast-path
whenever $f_{\rm bare} \ge 1 - 10^{-12}$. In cold, dense cells, smoother ice
coverage also reduces growth/collision sub-step stiffness, keeping full R4-ON
runs within $\sim 2\text{–}7\%$ of default wall time.
:::

---

## 5. Memory Footprint Ledger & RAMSES Production Layouts

Every static table in RAMSES-CALIMA is placed in MPI-3 node-shared memory
(`node_shared`) whenever possible, keeping per-rank private memory flat even on
high-core-count nodes ({numref}`tbl-arch-memory` and
{numref}`fig-arch-mem-parity`a).

:::{table} Complete RAMSES-CALIMA GSD port Memory Footprint Ledger (`R0a`–`R5b`).
:name: tbl-arch-memory

| Component | Allocation scope | Size (when OFF) | Size (when ON) | Notes |
|---|---|---|---|---|
| **Hydro tracers (`NVAR`)** | Per AMR cell | $0$ | **$+0\,\mathrm{B}$** | No new advected fields for ice, spikes, or PAH internal states; `2 N_g` tracers per chain (`N_i, M_i`) |
| **Compacted grain charging/optics tables** | Node-shared (`float32` pool) | — | $14 / 27 / 53 / 105\,\mathrm{MiB}$ | For $N_g = 4 / 8 / 16 / 32$ bins per chain (3 chains + PAHs) |
| **R2 `AnchorKernels` v4 (`C24`, `C54`, `C96`)** | Node-shared (`node_shared`) | $0$ | **$176.1\,\mathrm{MiB / node}$** | Only $2.75\,\mathrm{MiB/rank}$ on a 64-core node; `~4 KB` per-rank private state |
| **R4 `SpikeYieldTable` ($28\times 20 + 28$ `r0`)** | Per rank (analytic init) | $0$ | **$4.7\,\mathrm{KB / chain}$** | $9.4\,\mathrm{KB}$ (C+Sil), $14.1\,\mathrm{KB}$ (C+Sil+Fe); zero external files |
| **R4 `ICE-I3` collision state** | Static module (`dust_gsd_collisions`) | $0.6\,\mathrm{KB}$ | $0.6\,\mathrm{KB}$ | Reuses `dinfo%gsd_fbare` (`+0 B` per cell) |
| **R3 Overflow bin (`chains_inner`, `vtabs`)** | Static / lazy allocatable | **$+0\,\mathrm{B}$** | `~100 KB / chain` | Zero-copy `chs_act` slot map |
| **R5a & R5b cost optimisations** | — | **$+0\,\mathrm{B}$** | **$+0\,\mathrm{B}$** | Pure algorithmic / lazy-collapse improvements |

:::

```{figure} ../_static/guide/memory_and_parity.png
:name: fig-arch-mem-parity
:width: 100%
:alt: Effective per-rank table memory across RAMSES layouts and L2 parity errors against frozen pyCALIMA.

(a) Effective per-rank table RAM on a 64-core node across the four standard
3-chain RAMSES layouts ($N_g = 4, 8, 16, 32$ bins per chain), combining
compacted grain tables and node-shared PAH anchors (`SpikeYieldTable` is
$< 0.015\,\mathrm{MiB}$ and invisible at this scale). (b) L2 parity and
conservation errors across all ported operators vs frozen `pyCALIMA main`
(`c568083`).
```

### Recommended RAMSES Production Configurations

- **Compact 3-D galaxy production (`N_g = 8` bins/chain, 56 tracers for 3
  chains + PAHs):** Achieves $3.9\%$ $D/G$ and $5.3\%$ $\langle a \rangle_M$
  accuracy at $\sim 27\,\mathrm{MiB}$ grain tables ($+2.75\,\mathrm{MiB/rank}$
  for node-shared PAH anchors on 64-core nodes).
- **High-accuracy / resolved-ISM production (`N_g = 16` bins/chain, 104
  tracers):** Achieves $1.05\%$ $D/G$ and $2.4\%$ $\langle a \rangle_M$
  accuracy at $\sim 53\,\mathrm{MiB}$ grain tables.

:::{admonition} Remaining caveats and future extensions
:class: calima-open

1. **MHD cell $|B|$ plumbing (`SOLVERmhd`):** `gsd_mhd_gyro` is implemented
   and verified in `dust_gsd_collisions.f90`, while wiring cell-centred $|B|$
   from `hydro/cooling_fine.f90` remains a one-line future hook when MHD runs
   enable gyroresonance.
2. **Advected `U45` fullerene cage tracer:** `gsd_pah_fold` currently defaults
   to `.false.` and accounts for cage formation in a diagnostic ledger until a
   dedicated advected cage-mass scalar is added to `NVAR`.
3. **Makefile `.inc` dependency tracking:** Because `calima/dust_gsd_pah_core.inc`
   and `calima/dust_gsd_ice_core.inc` are included via `#include` without
   editing RAMSES Makefiles, editing either `.inc` file requires removing
   `dust_gsd_collisions.o` before rebuilding.
:::

## References

```{bibliography}
:filter: docname in docnames
:keyprefix: arch-
:labelprefix: arch-
```
