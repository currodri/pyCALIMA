(gsd-physics)=
# Grain-size distribution (GSD) physics

`pycalima.gsd` is a self-contained, RAMSES-ready grain-size distribution (GSD) model that tracks **arbitrary numbers of grain-composition chains** (e.g. carbonaceous `themis_ac` / `graphite`, Mg-rich or GEMS silicates, metallic `iron`, `iron_oxide`) on **arbitrary grain-size discretisations** (`MassGrid`). Every bin carries two conserved moments — number density $N_i$ [cm⁻³] and mass density $M_i$ [g cm⁻³] — so both the total mass and the in-bin mean grain mass $\bar{m}_i = M_i / N_i$ evolve continuously without numerical diffusion across bin edges.

This section documents the physics, governing equations, numerical closures, approximations, and code structure of every dust process in `pycalima.gsd`.

## Architecture and operator ordering

Every time step in `pycalima.gsd.cell` mirrors the RAMSES-RTZ operator split in two stages:

1. **Pre-cool (`cell.precool`):** Given the cell's gas state ($T$, $n_{\rm H}$, $n_e$, $n_{\rm HI}$, ions, $n_{\rm CO}$, $\zeta_{\rm CR}$) and radiation field (`PhotonGroups` + background $G_{0,\rm bg}$), compute per-bin equilibrium grain charge ($P(Z)$, $\langle Z \rangle$, $\sigma_Z$), hybrid Coulomb focusing $D_z$, photoelectric heating $\Gamma$, recombination cooling $\Lambda$, grain-assisted ion recombination $\alpha$, electrostatic disruption rates, `a-C(:H)` equilibrium band gap $E_g$, per-bin equilibrium dust temperatures $T_d$, effective water-ice coverage $f_{\rm bare}$, and molecular-bin equilibrium `(Z, N_H)` via `PAHCellModel`.
2. **Update (`cell.update`):** Advance every chain's $(N_i, M_i)$ and the shared gas-phase elemental densities over $\Delta t$ through:
   - Pass 1: grain–grain coagulation, self-shattering, and cross-chain shattering (`collide_multi`) + `CODE D17` analytic PAH fragment source/sink integration;
   - Pass 2: multi-chain gas–grain accretion & sublimation (`multi_chain_exchange`) + thermal/non-thermal sputtering (`sputter`) + electrostatic disruption sinks (`sinks`).

```{mermaid}
flowchart TB
    env["Cell state: gas (T, n_H, n_e, ions, metals, CO, zeta_cr) + RT photon groups"]
    pre["cell.precool: Optics -> T_d -> Charging & D_z -> Ice f_bare -> PAHCellModel"]
    p1["cell.update Pass 1: Coagulation, Shattering, Cross-chain, PAH D17 source/sink"]
    p2["cell.update Pass 2: Multi-chain Accretion, Sublimation, Sputtering, Disruption sinks"]
    out["Updated (N_i, M_i) per chain + conserved gas-phase metals"]
    env --> pre --> p1 --> p2 --> out
```

## Bin representation and closures

Each chain lives on a `MassGrid` (`pycalima.gsd.grid`) with mass edges $m_{i-1/2} < m_{i+1/2}$, bin mass ratio $\eta_i = m_{i+1/2} / m_{i-1/2}$, and dimensionless in-bin mean-mass state

$$
s_i = \frac{M_i / (N_i m_{i-1/2}) - 1}{\eta_i - 1} \in [0, 1],
$$

where $s_i = 0$ puts all mass at the lower radius edge $a_{i-1/2}$ and $s_i = 1$ puts all mass at $a_{i+1/2}$.

- **PL2M (`pycalima.gsd.pl2m`):** Reconstructs a single power law $n(a) \propto a^{\lambda(s)}$ inside each bin, with slope capped at $|\beta| \le \beta_{\max}(\eta)$ (collapsing to a Dirac spike at $\bar{m}_i$ beyond the cap).
- **EA / EAF (`pycalima.gsd.closures`):** Extends PL2M with left/right truncated fronts driven by neighbouring bin densities so sharp growth or erosion fronts propagate without smearing across empty bins.
- **Node tables (`pycalima.gsd.optics`):** All per-gram optics and rate integrals are evaluated on per-bin radius nodes and integrated analytically over each bin's reconstructed pieces (`node_average`) or via 5-node Chebyshev pseudo-bins (`pseudo_bin_tables`) for RAMSES RT coupling.

## Coupled multi-chain validation and RAMSES layout

Running the coupled 3-chain model (`themis_ac` + `mg_silicate` + `iron`, with PAHs, water ice, and single-photon thermal spikes) across canonical ISM phases (HIM, WIM, WNM, CNM, translucent, dense molecular) and a sign-switching CNM $\to$ WNM $\to$ HIM $\to$ CNM cycle demonstrates clean $O(N_g^{-2})$ bin convergence:

| Grains per chain $N_g$ | Total tracers (3 chains + PAHs) | Relative $D/G$ error | Relative $\langle a \rangle_M$ error | Compacted table RAM / rank |
|---|---|---|---|---|
| 4 | 32 | 15.1% | 19.4% | ~14 MiB |
| **8** *(compact RAMSES)* | **56** | **3.9%** | **5.3%** | **~27 MiB** |
| **16** *(high-accuracy RAMSES)* | **104** | **1.05%** | **2.4%** | **~53 MiB** |
| 32 | 200 | 0.27% | 0.61% | ~105 MiB |

```{figure} ../../_static/gsd/00-overview/phase_gsd.png
:width: 100%
:alt: Grain-size distributions across six canonical ISM phases for the coupled 3-chain model.

Steady-state and evolved grain-size distributions across six canonical ISM phases for the coupled 3-chain model (`themis_ac`, `mg_silicate`, `iron`, with PAHs, water ice, and thermal spikes).
```

```{figure} ../../_static/gsd/00-overview/bin_convergence.png
:width: 90%
:alt: O(N_g^-2) convergence of dust-to-gas ratio and mass-weighted mean grain radius from 4 to 64 bins.

Second-order $O(N_g^{-2})$ convergence of dust-to-gas ratio and mass-weighted mean grain size over a full CNM $\to$ WNM $\to$ HIM $\to$ CNM evolutionary cycle from $N_g = 4$ to $64$ bins per chain.
```

```{figure} ../../_static/gsd/00-overview/ramses_pareto.png
:width: 85%
:alt: RAMSES layout Pareto front trading accuracy against tracer count and per-rank table memory.

Pareto trade-off between physical accuracy, advected tracer count, and per-rank compacted table memory for RAMSES production layouts ($N_g = 8$ and $N_g = 16$ highlighted).
```

## Reading map

| Topic | Primary modules | What it covers |
|---|---|---|
| {doc}`materials-and-optics` | `materials`, `optics`, `carbon`, `export_ramses` | Material registry, bundled `stx3141_supp` + `MgO+SiO2`/Henke optics, B&H $O(x^4)$ magnetic-dipole Mie, Maxwell–Garnett GEMS, `PseudoBinOptics`, $T_d$ + CMB balance. |
| {doc}`charging-and-disruption` | `charging`, `isrf_table`, `sinks`, `disruption` | Grain charge balance, RT-group tables (`float32` pool), per-tag ion splitting, hybrid $D_z$, multi-material `DisruptionLaw`, binary fission, reflecting vs. absorbing cap. |
| {doc}`growth-and-composition` | `exchange`, `hydrogen`, `ac_processing`, `silicate_gems`, `stellar_yields` | Multi-chain shared-element accretion, carbon sticking & CO gate, `a-C(:H)` hydrogenation & UV/H chemisputtering, charge-balanced GEMS, O-budget carriers, CCSN/AGB yields. |
| {doc}`sputtering-and-sublimation` | `sputtering`, `dust_sputtering`, `sublimation_kinetics` | ZBL nuclear + Lindhard–Scharff electronic stopping, PRAL projected range $R_p(E)$, Bocchio+14/16 size correction, charged Coulomb cross-sections, exact characteristic remap, thermal sublimation. |
| {doc}`grain-collisions` | `collisions`, `coagulation`, `shattering`, `velocities`, `pairs` | Ormel & Cuzzi turbulence + YLD04 MHD gyroresonance & ambipolar drift, exact discrete $P(Z)$ Coulomb sums, coagulation & icy $\gamma_{ij}$, cratering & cross-chain shattering, sub-grid routing. |
| {doc}`ice-and-stochastic-heating` | `ice`, `spikes` | Evaporative-cooling single-photon thermal-spike tables (`SpikeYieldTable` vs. GD89 $P(T)$), effective per-bin water-ice equilibrium, multi-chain O-budget closure, `TrackedIceModel`. |
| {doc}`pah-seam-and-kernels` | `pah_cell`, `pah_kernels`, `release`, `pairs` | Molecular–grain seam at $a_{\rm mol} \approx 1.06\ {\rm nm}$, `AnchorKernels` v3 split multiphoton & 2-basis Padovani+18 cosmic rays, `PAHCellModel`, analytic stiff fragment source, `SeamChargeState`, aggregate release. |

```{toctree}
:maxdepth: 2

materials-and-optics
charging-and-disruption
growth-and-composition
sputtering-and-sublimation
grain-collisions
ice-and-stochastic-heating
pah-seam-and-kernels
```
