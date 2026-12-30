(gsd-pah-seam)=
# PAH–grain seam and lean PAH kernels

Carbon dust in CALIMA (`pycalima.gsd`) lives on a single graded carbon-mass grid (`carbon.CarbonLayout`, default
$N_{\rm C} \in [20, 400]$ across `n_pah_bins = 4` molecular bins below $a_{\rm mol} \approx 1.06\ {\rm nm}$ at
$\rho = 1.6\ {\rm g\,cm^{-3}}$, followed by nano-grains up to $a_{\rm nano} \approx 20\ {\rm nm}$ and larger grains).
Sharing one mass coordinate lets shattering, coagulation, and erosion cross the molecular–grain boundary without
remapping between grids. At the same time, the microphysics on each side of $a_{\rm mol}$ remains distinct:

- **Below $a_{\rm mol}$ (molecular bins `0 .. molecular_bins - 1`):** discrete molecular charge and hydrogenation
  $(Z, N_{\rm H})$ from CALIMA's PAH photophysics module (`pycalima.pahchem`; see {doc}`/physics/pah-photophysics/index`),
  evaluated per cell by the lean operator `PAHCellModel` (`pah_cell.py`) consuming pre-built `AnchorKernels`
  (`pah_kernels.py`). Grain Coulomb explosion, grain field emission, and grain accretion are skipped on these bins;
  grain-explosion fragments can still deposit into them.
- **Above $a_{\rm mol}$ (grain bins):** continuous-size `AreaNodeCharging` ({ref}`gsd-charge-balance`,
  {doc}`/physics/microphysics/charging-heating`, {doc}`/physics/microphysics/charging-cm20`), disruption-law
  explosion/field emission, thermal sputtering, and gas–grain exchange.
- **Across $a_{\rm mol}$ (the seam):** `SeamChargeState` merges discrete PAH charges with grain `ChargeState` for
  collisions, `PairRule` (`pairs.py`) governs molecule–grain sticking, rebound, and impact destruction, and
  `release.cell_release_fn` (`release.py`) computes the photo-release sticking efficiency $S_{\rm eff}$.

```text
AnchorKernels (v3/v4, offline from pycalima.pahchem)
   ├── photon_k, photon_w (single-photon) + mp_k(G0) (multiphoton, PAH-P4)
   ├── coll (e-, H I, ions on log10 T)
   └── cr_L, cr_H (exact 2-basis Padovani+18 L/H, PAH-P6)
           │
           ▼
PAHCellModel.solve (cell.precool) ──► PAHCellState ──► SeamChargeState ──► PairRule + release
           │                                                (collisions)      (S_eff)
           ▼
PAHCellModel.advance (cell.update) ──► CODE D17 analytic stiff sink + RAMSES erosion remap
```

As shown in {numref}`fig-gsdpah-seam`, joining the discrete molecular solver below $a_{\rm mol}$ to continuum grain
charging above it produces physical seam offsets in $\langle Z\rangle$ and photoelectric heating that reflect the
transition from molecular ionisation potentials to bulk work functions.

:::{figure} ../../_static/gsd/07-pah-seam/seam_continuity.png
:name: fig-gsdpah-seam
:width: 100%
:alt: Mean charge and photoelectric heating per carbon atom across the N_C = 400 PAH-grain seam

Mean charge $\langle Z\rangle$ (left) and photoelectric heating per carbon atom (right) across the $N_{\rm C} = 400$
($a_{\rm mol} = 1.06\ {\rm nm}$, dotted vertical line) seam in CNM, WNM, and PDR conditions. Solid curves show PAH
anchors solved by `PAHCellModel`; dashed curves show a-C grains solved by `AreaNodeCharging`. The visible offsets at
the seam (for example, PDR $\langle Z\rangle$ stepping from $\approx 0.3$ to $\approx 1.7$ and photoelectric heating
dropping by $\sim 3\times$) reflect the physical transition from discrete molecular ionisation potentials and
recombination cross-sections below $a_{\rm mol}$ to continuum grain charging (`AreaNodeCharging`) above it.
:::

(gsd-pah-kernels-v3)=
## Per-anchor kernels (`AnchorKernels`, Format v4)

`pah_kernels.py` compresses each compact anchor molecule's full CALIMA joint $(Z, N_{\rm H})$ network
(`KERNEL_PARAMS = {"hydrogen_chain": "joint", "cosmic_rays": True, "hot_gas": True, "all_charges_live": True}`,
`deep_emission=True`; see {doc}`/physics/pah-photophysics/hydrogenation` and {doc}`/physics/pah-photophysics/destruction`)
into a portable `.npz` archive (`FORMAT_VERSION = 4`, `KERNEL_PHYSICS_VERSION = 2`, carrying a top-level
`physics_stamp` digest of `pahchem._keys` versions, `params_hash`, and build inputs; `AnchorKernels.load` remains
backwards-compatible with v2 and v3 while warning on missing or stale stamps). None of the underlying PAH microphysics
is re-implemented: a photon-only network has no steady state, so each basis is extracted by differencing an active
`pycalima.pahchem` environment against a regularised reference (`G0_TINY = 1e-30`, `N_REG = 1.0` $\mathrm{cm}^{-3}$,
`T_PHOTON_K = 100.0` K). Because reaction rates are additive across inputs, the difference isolates that basis alone,
with negative round-off clipped within `DIFF_RTOL = 1e-10` and `DIFF_FLOOR = 1e-14`.

### Merged jumps, collisions, and the 12 observables

Every transition in the anchor's joint network is summed into its unique $(\Delta Z, \Delta N_{\rm H})$ vector
(`AnchorKernels.jumps`). Process-specific quantities that depend on reaction identity rather than jump vector are
accumulated into twelve state-resolved observable weights $W_o(Z, N_{\rm H})$ (`OBSERVABLES`, listed in
{numref}`tbl-gsdpah-observables`), so that any steady-state population $F(Z, N_{\rm H})$ yields
$O_o = \sum_{Z,N_{\rm H}} W_o(Z, N_{\rm H})\, F(Z, N_{\rm H})$.

:::{table} State-resolved observables accumulated in `AnchorKernels` (`OBSERVABLES`) and evaluated per cell from the steady-state $(Z, N_{\rm H})$ distribution.
:name: tbl-gsdpah-observables

| Observable | Units | Meaning |
|---|---|---|
| `heating` | $\mathrm{erg\,s^{-1}}$ | Photoelectric heating of the gas. |
| `pah_heating` | $\mathrm{erg\,s^{-1}}$ | IR power emitted by the PAH (`_pah_heating`): base `state_powers` plus `joint_deposit_powers` summed over emitting charges.[^pah-heat] |
| `cooling` | $\mathrm{erg\,s^{-1}}$ | Gas cooling via electron recombination. |
| `coll_cooling` | $\mathrm{erg\,s^{-1}}$ | Hot-gas collisional cooling ($\lambda_{\rm coll}$ when `hot_gas=True`: thermal electron/ion passages, ionisation work, and endothermic transfer deficits). |
| `absorbed` | $\mathrm{erg\,s^{-1}}$ | Total photon power absorbed by the molecule. |
| `carbon_erode` | $\mathrm{C\,s^{-1}}$ | Sequential carbon loss: bare-skeleton $\mathrm{C}/\mathrm{C}_2/\mathrm{C}_3$ channels, $2\times \mathrm{C}_2\mathrm{H}_2$, hot-ion knock-outs, and bare-skeleton $\mathrm{C}^+$ ion field emission (`Cp_atoms`) past an emission-limited top. |
| `carbon_cat` | $\mathrm{C\,s^{-1}}$ | Catastrophic whole-molecule loss ($N_{\rm C}$ per event): Coulomb explosions (including steps past a thermodynamic top), CR passages beyond the chain (`cr_beyond`), and hot-ion passages beyond it (`hot_beyond`). Checked at build time against `carbon_erode + carbon_cat == carbon`. |
| `fold` | $\mathrm{s}^{-1}$ | Cage-folding rate (PAH $\to$ cage, $\Delta N_{\rm C} = 0$, $N_{\rm C} \ge 66$; UNRESOLVED U45). Sunk out of the PAH bin into `Composition.cage_N`/`cage_M` without returning carbon to the gas. |
| `h2` | $\mathrm{s}^{-1}$ | $\mathrm{H}_2$ formation rate from processes with `h2_released > 0`. |
| `h_uptake` | $\mathrm{s}^{-1}$ | Atomic H added from the gas (H addition; $\Delta N_{\rm H} \cdot r$ for $\Delta N_{\rm H} > 0$). |
| `e_source` | $\mathrm{s}^{-1}$ | Net free electrons released (`electrons_per_event`: $+j$ for ionisation/positive deposits, $-1$ for captures/negative deposits, $+1$ for associative detachment, $0$ for ion charge exchange). |
| `ion_recomb` | $\mathrm{s}^{-1}$ | Ion neutralisation rate (`Population._ion_up`: mutual neutralisation and charge transfer only, excluding hot-gas H-knockouts and friction-heat H/$\mathrm{H}_2$ loss). |

:::

[^pah-heat]: `_pah_heating` evaluates `Population.joint_state_powers` across the intact/dehydrogenated ladder ($N_{{\rm H},0}$ through $N_{{\rm H},0}-3$), super-hydrogenated states at their shifted thresholds (`_superh_modes`, UNRESOLVED C20), and deep/bare states ($N_{\rm H} < N_{{\rm H},0}-3$ via `_deep_states` IR power when `deep_emission=True`, UNRESOLVED U54—matching `pahchem.energy_budget`, where deep photon bases carry `k_up * recomb_ev` while `joint_deposit_powers` is zero on deep states) and sums `joint_deposit_powers` over emitting charges in the source state's share.

Photon kernels are built for every `valid` RT group with upper bound $L_1 > 0.5\ {\rm eV}$ (`KERNEL_E_MIN_EV = 0.5`,
matching `population.E_PH_MIN_EV` on {doc}`/physics/pah-photophysics/absorption`) across four band-limited power-law
slopes $F_\nu \propto \nu^{-\alpha_{\rm PL}}$ with `ALPHAS = (-3.0, 1.0, 5.0, 12.0)`. For groups straddling
`KERNEL_E_MIN_EV` (such as the standard 0.1–1 eV group), `f_unit` and `e_mean` are normalised to the full $[L_0, L_1]$
power law while `pycalima.pahchem` integrates rates over $[0.5\ {\rm eV}, L_1]$, ensuring $\kappa F_g$ never overcounts
sub-0.5 eV photons. At runtime `slope_weights` interpolates linearly in each group's mean photon energy `e_mean[g]`,
clamped to the tabulated slope range.

Collision columns (`coll_cols`, `coll`) are stored for `"e"`, `"H"`, and each ion in `coll_kinds` on a 76-point grid
`LT` ($\log_{10}(T/\mathrm{K}) \in [0.5, 8.0]$ in $0.1\ {\rm dex}$ steps). `_interp_t` interpolates linearly in
$\ln(\text{rate})$ versus $\log_{10} T$ wherever both bracketing nodes are positive (reducing midpoint errors on steep
super-H addition barriers from $28\text{–}120\%$ to $3\text{–}8\%$), falling back to linear interpolation at zeros or
signed `e_source` entries.

### Split single/multiphoton kernels (`PAH-P4`)

Single-photon processes (photoionisation, photodetachment, and direct product H loss) are strictly linear in the group
photon flux $F_g$, so their per-flux cross-sections $\kappa = k/F_g$ built at `G0_LIN = 1.0` (`photon_k`, `photon_w`)
hold at any $G_0$. Multiphoton channels ($\mathrm{H}$, $\mathrm{H}_2$, $\mathrm{H}^+$, and $\mathrm{C}_2\mathrm{H}_2$
loss, plus bare-skeleton fragmentation) depend non-linearly on the internal energy distribution and therefore on $G_0$.

In `FORMAT_VERSION >= 3`, `build_anchor` evaluates each valid `(g, alpha)` basis across the 13-node half-decade grid
`G0_MP_NODES = np.geomspace(1.0, 1e6, 13)`. Any jump or observable column whose deviation satisfies
$\max|\kappa(G_0) - \kappa(G_{0,{\rm lin}})| > 10^{-6} \times \max|\kappa|$ (`MP_REL_TOL = 1e-6`, with maxima taken
over all groups, slopes, $G_0$ nodes, and states) is stored compactly in `mp_cols` and `mp_k` (shape
`[M, G, A, n_g0, Z, N]`).

In `photon_rates`, linear contributions for `mp_cols` are replaced by log–log interpolation of $\kappa_{\rm mp}(G_{0,g})$
in $\ln G_0$ (clamped to $[1, 10^6]$). The effective field $G_{0,g}$ is the field at which group $g$ alone would deposit
the molecule's actual total absorbed power $P_{\rm tot}$ (computed from the linear `absorbed` observable summed across
all active RT groups):

$$
G_{0,g}(Z, N_{\rm H}) = \frac{P_{\rm tot}(Z, N_{\rm H})}{P_{{\rm unit},g}(Z, N_{\rm H})}, \qquad
P_{{\rm unit},g}(Z, N_{\rm H}) = f_{{\rm unit},g}\, w_{{\rm abs},g}(Z, N_{\rm H}),
$$ (eq-gsdpah-g0-eff)

falling back to $F_g / f_{{\rm unit},g}$ wherever $P_{{\rm unit},g} = 0$, where $f_{{\rm unit},g}$ is the group flux at
$G_0 = 1$ and $w_{{\rm abs},g}$ is the unit-flux absorbed-power kernel of group $g$. For a single active group
{eq}`eq-gsdpah-g0-eff` reduces identically to $F_g / f_{{\rm unit},g}$, while in multi-group radiation fields it weights
each band by its actual energy deposition and prevents spurious optical-band $G_0$ inflation
({numref}`fig-gsdpah-multiphoton`).

:::{figure} ../../_static/gsd/07-pah-seam/multiphoton_g0.png
:name: fig-gsdpah-multiphoton
:width: 100%
:alt: Multiphoton carbon loss and bare-skeleton dehydrogenation for C22H12 from G0 = 1 to 1e6

Multiphoton carbon loss rate (left) and bare-skeleton fraction $f(N_{\rm H}=0)$ (right) for $\mathrm{C}_{22}\mathrm{H}_{12}$
across $G_0 = 1$ to $10^6$ in the 5.6–11.2 eV group. `FORMAT_VERSION >= 3` (`mp_k`, solid blue, using
{eq}`eq-gsdpah-g0-eff`) reproduces exact CALIMA (`pycalima.pahchem`) truth (black circles) across all six decades,
whereas linearised v2 kernels (dashed red) underpredict high-$G_0$ carbon loss by orders of magnitude.
:::

### Exact 2-basis cosmic-ray columns (`PAH-P6`)

Direct cosmic-ray passages (protons, PDG nuclei, and primary electrons attenuated through `STANDARD_COLUMN` $= 10^{21}\ {\rm cm}^{-2}$
of $\mathrm{H}_2$; see {doc}`/physics/pah-photophysics/energetic-particles`) are represented by the
{cite:t}`gsdpah-Padovani2018` `L` (Voyager-extrapolated) and `H` (high-flux) spectral models. Because CALIMA's standard
CR spectrum is an exact linear combination of these two bases, `build_anchor` stores only the non-zero jump and
observable columns (`cr_cols`) at the two unscaled end-members `cr_L`
($\zeta_L \approx 1.51\times 10^{-17}\ {\rm s}^{-1}\ {\rm per\ H}$) and `cr_H`
($\zeta_H \approx 2.99\times 10^{-16}\ {\rm s}^{-1}\ {\rm per\ H}$).

`AnchorKernels.cr_rates(zeta_cr)` adopts the RAMSES-RTZ convention where $\zeta_{\rm cr}$ is the **primary ionisation
rate per H atom** ($\zeta(\mathrm{H}_2) = 2\,\zeta_{\rm cr}$, `H2_PER_H = 2.0`), and blends the two bases via
`pahchem.cosmic_rays.blend_weights(zeta_cr)`:

$$
K_{\rm CR}(\zeta_{\rm cr}) = a_L(\zeta_{\rm cr})\, K_L + a_H(\zeta_{\rm cr})\, K_H, \qquad
W_{\rm CR}(\zeta_{\rm cr}) = a_L(\zeta_{\rm cr})\, W_L + a_H(\zeta_{\rm cr})\, W_H,
$$ (eq-gsdpah-cr-blend)

where $K_{L,H}$ and $W_{L,H}$ are the end-member jump and observable matrices, and the weights satisfy $a_L + a_H = 1$
convexly for $\zeta_{\rm cr} \in [\zeta_L, \zeta_H]$ with linear scaling of the nearest end-member outside that interval
({numref}`fig-gsdpah-cr`).

:::{admonition} Format v2 compatibility and dark-core CR-UV handling
:class: calima-extra

- **Format v2 compatibility:** `AnchorKernels.save` writes `version = 4` (or `version = 3` in legacy archives) whenever
  `mp_g0` or `cr_L` is present (`AnchorKernels.has_v3`) and `version = 2` otherwise; `AnchorKernels.load` accepts all
  versions. On a v2 kernel, `photon_rates` uses linear `G0_LIN = 1.0` cross-sections throughout, and `cr_rates` emits a
  `RuntimeWarning` and returns zeros if `zeta_cr > 0` is requested.
- **Direct CRs vs. CR-induced UV:** Direct cosmic-ray passages ({eq}`eq-gsdpah-cr-blend`) remain active in
  `PAHCellModel.solve` when `photon_free=True`, enabling dark-core PAH charging and knock-out carbon loss. Secondary
  CR-induced UV photons ({cite:t}`gsdpah-PrasadTarafdar1983` field, `CellInputs.G0_cr`) are *not* injected automatically
  into `PAHCellModel`: they are treated as radiation and must be supplied via `photons` or `G0_bg` when desired.
:::

:::{figure} ../../_static/gsd/07-pah-seam/cosmic_rays.png
:name: fig-gsdpah-cr
:width: 100%
:alt: Dark-core cosmic-ray charging, heating, and carbon knock-out loss versus primary CR rate

Dark-core ($G_0 = 0$, $T = 15\ {\rm K}$) PAH mean charge $\langle Z\rangle$ (left) and CR heating / carbon knock-out
loss (right) versus primary CR rate $\zeta_{\rm cr}$ per H. The exact 2-basis `L`/`H` blend ({eq}`eq-gsdpah-cr-blend`)
tracks full `pycalima.pahchem` truth across both the convex blend region $[\zeta_L, \zeta_H]$ (vertical dotted/dashed
lines) and the scaled wings.
:::

(gsd-pah-cell-operator)=
## Lean per-cell PAH operator (`PAHCellModel`)

`PAHCellModel` (`pah_cell.py`) couples an arbitrary list of `AnchorKernels` to the lowest `n_pah_bins` (equal to
`Composition.molecular_bins`) of a carbon `Composition` during `cell.precool` and `cell.update`.

### Anchor mapping, observable scaling, and frozen-H tie-break

At initialisation, each molecular bin $k$ with mass edges $(m_{{\rm lo},k}, m_{{\rm hi},k})$ and geometric-mean carbon
count $N_{{\rm C},k}^{\rm geom} = \sqrt{m_{{\rm lo},k} m_{{\rm hi},k}} / m_{\rm C}$ (where $m_{\rm C}$ is the mass of a
carbon atom) is assigned to its nearest anchor $j(k)$ (with carbon count $N_{{\rm C},j}^{\rm anc}$) in $\ln N_{\rm C}$:

$$
j(k) = \arg\min_j \left|\ln\!\left(\frac{N_{{\rm C},j}^{\rm anc}}{N_{{\rm C},k}^{\rm geom}}\right)\right|.
$$ (eq-gsdpah-anchor-map)

Inside `PAHCellModel.solve`, each distinct anchor in $\{j(k)\}$ is solved at most once per cell. Active RT photon fluxes
($F_g = c_{\rm red} N_g$ on `valid` groups, zeroed if `photon_free=True`) are summed with cached
{cite:t}`gsdpah-Mathis1983` ISRF group fluxes scaled to `G0_bg` (normalised to $5.29\times 10^{-14}\ {\rm erg\,cm^{-3}}$
in 6–13.6 eV). `CellInputs.ions` tuples are collapsed via `charging.effective_ions` to `("H+", n_eff)`; when `ions` is
`None` or empty this defaults to `("H+", n_e)`, whereas explicit `(name, n)` pairs are forwarded directly and any ion
absent from `coll_kinds` is silently dropped.

Each bin's actual mean carbon count $N_{{\rm C},k} = \bar{m}_k / m_{\rm C}$ (clipped to bin edges, defaulting to
$N_{{\rm C},k}^{\rm geom}$ when empty) defines the size ratio $s_k = N_{{\rm C},k} / N_{{\rm C},j(k)}^{\rm anc}$ used to
scale anchor observables into `PAHCellState`:

- **Absorption and destruction (linear in carbon count, $\propto s_k$):** `heating`, `carbon_erode`, and `carbon_cat`.
- **Collisional capture (area-like, $\propto s_k^{2/3}$):** `cooling` and ion recombination `alpha` mapped onto
  `rt_group_charging.RECOMB_IONS` (ions without an explicit kernel column inherit thermal-speed scaling
  $\alpha_i = \alpha_{\mathrm{H}^+}\sqrt{m_{\rm H}/m_i}$).
- **Charge moments and unscaled anchor dict:** `Zmean`, `Zsigma`, and discrete marginal `P_Z` are inherited directly
  from the anchor's steady state $F(Z, N_{\rm H})$. `PAHCellState.outputs` stores the **unscaled anchor** dictionary
  (`pah_heating`, `absorbed`, `h2`, `h_uptake`, `e_source`, hydrogenation fractions); only `heating`, `cooling`, `alpha`,
  and `carbon_*` are scaled to the bin ({numref}`fig-gsdpah-observables`).

When $n(\mathrm{H\,I}) = 0$, H addition vanishes; with no photons or CRs, H loss does too, and the chain can split into
several closed classes. When `PAHNetwork.steady_state_closed()` raises on multiple closed classes,
`AnchorKernels._solve_frozen_h` finds the strongly connected components (`scipy.sparse.csgraph.connected_components`),
selects the closed class containing (or reachable via breadth-first search from) the intact ground state
$(Z = 0, N_{\rm H} = N_{{\rm H},0})$—falling back to the first closed class if none is reachable—and solves its banded
balance equations with `gth_banded`.

:::{figure} ../../_static/gsd/07-pah-seam/pah_cell_observables.png
:name: fig-gsdpah-observables
:width: 100%
:alt: PAH lean operator mean charge and intact hydrogenation fraction versus G0/n_e at 100 K

Equilibrium mean charge $\langle Z\rangle$ (left) and intact hydrogenation fraction $f(N_{{\rm H},0})$ (right) from
`PAHCellModel.solve` at $T = 100\ {\rm K}$ as a function of $G_0/n_e$ for three compact anchors
($\mathrm{C}_{22}\mathrm{H}_{12}$, $\mathrm{C}_{78}\mathrm{H}_{22}$, $\mathrm{C}_{216}\mathrm{H}_{36}$). Small PAHs
dehydrogenate sharply once multiphoton H loss overtakes H addition, while larger PAHs remain intact to much higher
$G_0/n_e$.
:::

### Stiff catastrophic destruction (`CODE D17`) and erosion remap

Grain shattering and Coulomb-explosion cascades in Pass 1a/1b can inject fragments into PAH bins even while catastrophic
destruction is arbitrarily stiff ($k_{\rm cat}\Delta t \gg 1$), where naive operator splits either extinguish the bin or
overshoot linearly. In `cell.update` (Pass 1b), `PAHCellModel.advance` therefore evolves the molecular bins' moments
$(N, M)$ over $\Delta t$ in two stages:

1. **Analytic stiff fragment-source integration (`CODE D17`):** Let $k_{\rm cat} = \dot{C}_{\rm cat} / N_{\rm C}$
   [$\mathrm{s}^{-1}$] be the catastrophic destruction rate (`PAHCellState.k_cat`). On every step (not only when stiff),
   `cell.update` compares the post-Pass-1a/1b PAH moments against the starting moments $(N_0, M_0)$ per bin: a net loss
   becomes the new base with zero source, while a net gain $\Delta > 0$ becomes a steady source $S = \Delta / \Delta t$
   on top of the old moments (preventing double counting). `PAHCellModel.advance` then integrates
   $\mathrm{d}X/\mathrm{d}t = S_X - k_{\rm cat} X$ analytically for $X \in \{N, M\}$:

   $$
   M_1 = M_0\, e^{-k_{\rm cat}\Delta t} + \frac{S_M}{k_{\rm cat}}\left(1 - e^{-k_{\rm cat}\Delta t}\right), \qquad
   N_1 = N_0\, e^{-k_{\rm cat}\Delta t} + \frac{S_N}{k_{\rm cat}}\left(1 - e^{-k_{\rm cat}\Delta t}\right),
   $$ (eq-gsdpah-d17)

   reducing to $X_1 = X_0 + S_X\Delta t$ when $k_{\rm cat} = 0$, and evaluated via `-np.expm1(-min(x, 745)) / k_cat` for
   $x = k_{\rm cat}\Delta t > 10^{-8}$ and the Taylor series $\Delta t(1 - x/2 + x^2/6)$ for $x \le 10^{-8}$, followed
   by bin mean-mass realizability clipping $N_1 \in [M_1/m_{\rm hi}, M_1/m_{\rm lo}]$ ({numref}`fig-gsdpah-d17`). Carbon
   conservation $\sum_k M_{1,k} + M_{\rm dest,cat} = \sum_k M_{0,k} + \Delta t \sum_k S_{M,k}$ holds by construction
   (the residual defines `destroyed_cat`), and stiff bins ($k_{\rm cat}\Delta t > 1$) are exempted from the `duu`
   relative-change substep limiter in `cell.update`.

:::{figure} ../../_static/gsd/07-pah-seam/d17_stiff_source.png
:name: fig-gsdpah-d17
:width: 100%
:alt: CODE D17 analytic stiff fragment-source integration compared against naive operator splits

Final PAH mass $M(\Delta t)$ versus stiffness $k_{\rm cat}\Delta t$ for a steady fragment source $S_M$ (`CODE D17`,
{eq}`eq-gsdpah-d17`). The analytic ODE solution (solid black) relaxes smoothly to the quasi-steady equilibrium
$S_M/k_{\rm cat}$ (dash-dot grey), whereas naive operator splits either extinguish the bin exponentially ("add then
decay", dashed red) or diverge linearly with $\Delta t$ ("decay then add", dotted blue).
:::

2. **Sequential carbon erosion remap:** Whenever `state.carbon_erode > 0`, sequential C loss ($\dot{C}_{\rm erode}$) is
   converted to an equivalent radial erosion speed on the PAH sub-grid:

   $$
   \frac{\mathrm{d}a}{\mathrm{d}t} = -\frac{m_{\rm C}\,\dot{C}_{\rm erode}}{4\pi a^2 \rho},
   $$ (eq-gsdpah-erode)

   interpolated in $\ln a$ and advected with `sputtering.sputter(..., with_jump=False)` (exact RAMSES remap;
   {ref}`gsd-sputtering-remap`). To prevent double counting, grain-level sputtering and field emission in `cell.update`
   are masked to zero for $a \le a_{\rm mol}$ whenever `pah_operator` is active.

`cell.precool` forwards `zeta_cr = 0.0 if inputs.zeta_cr is None else float(inputs.zeta_cr)` to `PAHCellModel.solve`,
then writes the per-bin molecular heating ($N_k \Gamma_k$), cooling ($N_k \Lambda_k$), and recombination
($N_k \alpha_k$) into the lowest `molecular_bins` entries of `Precool`.

(gsd-seam-coupling)=
## Seam coupling across the molecular boundary

### Unified charge interface (`SeamChargeState`)

When a composition has both `charging` and `pah_operator`, `cell.precool` wraps the grain `ChargeState` and
`PAHCellState` in `SeamChargeState(grain_state, pah_state, a_mol)` (with seam threshold $a \le a_{\rm mol}(1 + 10^{-9})$).
All non-collision attributes delegate to `grain_state`, while the two collision hooks dispatch across the seam:

- `charge_points(a)`: 3-point Gauss–Hermite quadrature ($\mu \pm \sqrt{3}\sigma$, weights $[1/6, 2/3, 1/6]$)
  interpolating `pah_state.Zmean` and `pah_state.Zsigma` in $\ln a$ below $a_{\rm mol}$, padded to match the grain array
  width if needed.
- `collision_charges(a, min_weight=1e-10)`: returns each molecular radius's nearest PAH bin's discrete marginal $P(Z)$
  (pruned below `min_weight` and renormalised, or the modal charge if all entries fall below `min_weight`) combined with
  grain `collision_charges` above $a_{\rm mol}$, zero-padded to a common width `max_k`.

### Molecule–grain collisions (`PairRule`)

`pairs.PairRule` partitions radii on the shared carbon grid into molecules ($a \le a_{\rm mol}$), nano-grains
($a_{\rm mol} < a \le a_{\rm nano} \approx 20\ {\rm nm}$), and grains ($a > a_{\rm nano}$). `PairRule.apply` zeroes all
grain shattering/coagulation channels for pairs containing a molecule and inserts two mixed-pair channels governed by
impact speed (`V_STICK = 4e5` $\mathrm{cm\,s^{-1}}$, `V_DESTROY = 7e5` $\mathrm{cm\,s^{-1}}$):

- **Molecule + molecule:** no channel (van der Waals PAH dimers/clusters are not modelled).
- **Molecule + larger particle ($v < v_{\rm stick}$):** sticking into mass $m_1 + m_2$ with rate
  $K f_{\rm stick} S_{\rm eff}$, where $K = \pi(a_1 + a_2)^2 \langle v\rangle$.
- **Molecule + larger particle ($v_{\rm stick} \le v \le v_{\rm destroy}$):** elastic rebound (no channel needed).
- **Molecule + larger particle ($v > v_{\rm destroy}$):** molecule destroyed to gas (`a_frag < a_frag_min`, collector)
  at rate $K f_{\rm destroy}$, leaving the host intact.

When `velocity.charges` is present, `PairRule._fractions` accepts either 1-D shared weights (Gauss–Hermite) or 2-D
per-radius weights $W_{a,i}$ (from `SeamChargeState.collision_charges`), summing $\Phi_{\rm C}$—the Coulomb-modified
fraction of the geometric collision flux $\sigma \langle v\rangle$ falling within the speed window, which can exceed $1$
under attractive Coulomb focusing—over all charge-point pairs $(i, j)$:

$$
f_{\rm stick} = \sum_{i,j} W_{1,i}\, W_{2,j}\, \Phi_{\rm C}\!\left(\alpha_{\rm vel}, s, v_{{\rm C},ij}^2; 0, v_{\rm stick}\right), \qquad
v_{{\rm C},ij}^2 = \frac{2 e^2 Z_{1,i} Z_{2,j}}{(a_1 + a_2)\, m_{\rm red}},
$$ (eq-gsdpah-fstick)

where $\alpha_{\rm vel}$ and $s$ are the velocity-scale and normalised-drift parameters from {ref}`gsd-collision-velocities`,
$m_{\rm red}$ is the reduced mass, and the analogous upper-tail integral above $v_{\rm destroy}$ gives $f_{\rm destroy}$
(`velocities.coulomb_rate_factor`).

### Photo-release sticking efficiency (`release.cell_release_fn`)

A molecule of radius $a_{\rm molec}$ that sticks to a host of radius $a_{\rm host}$ remains incorporated only if buried
by one graphitic layer ($\Delta a_{\rm bury} = 0.34\ {\rm nm}$, `BURIAL_DEPTH`) before a photon desorbs it (`release.py`):

$$
S_{\rm eff} = \frac{1}{1 + R_{\rm rel}\, t_{\rm bury}}, \qquad
R_{\rm rel} = \sum_g R_{{\rm abs},g}\left[P_{\rm th}(E_g) + Y_{\rm pd}\right], \qquad
t_{\rm bury} = \frac{\Delta a_{\rm bury}}{\mathrm{d}a/\mathrm{d}t},
$$ (eq-gsdpah-seff)

with `Y_PD_DEFAULT = 0.0` (unmeasured non-thermal photodesorption yield, calibrated separately). When the host is not
growing ($\mathrm{d}a/\mathrm{d}t \le 0$, the default `da_dt = 0.0`), $t_{\rm bury} = \infty$ and $S_{\rm eff} = 0$
wherever $R_{\rm rel} > 0$, so sticking occurs only in zero photon flux.

For a molecule of $N_{\rm C}$ atoms bound to a host of $N_{\rm host}$ atoms, `p_thermal` evaluates the single-photon
thermal release probability $P_{\rm th}(E_g)$ in four steps:

1. **Binding energy:** $E_b = 0.052\, N_{\rm C}\ {\rm eV}$ {cite:p}`gsdpah-Zacharia2004`.
2. **Peak and microcanonical temperatures:** share $E_g$ over $N_{\rm tot} = N_{\rm C} + N_{\rm host}$ harmonic
   $\mathrm{sp}^2$ carbon atoms to find peak temperature $T_m$, then apply $T_e = T_m(1 - 0.2 E_b / E_g)$
   {cite:p}`gsdpah-Lange2023`.
3. **Arrhenius desorption rate:** $k(T_e) = \nu_{\rm des}\exp(-E_b / k_{\rm B} T_e)$ with
   $\nu_{\rm des} = 2.5\times 10^{17}\ {\rm s}^{-1}$ {cite:p}`gsdpah-Lange2023`.
4. **Cooling timescale and cap:** compute the e-folding time $\tau_e = (k_{\rm B} T_e^2 / E_b)/|\mathrm{d}T/\mathrm{d}t|$
   from radiative cooling $|\mathrm{d}T/\mathrm{d}t| = P_{\rm IR}(N_{\rm tot}, T_m) / C_{\rm tot}(T_m)$, and set
   $P_{\rm th} = \min\!\big(1,\, k(T_e)\tau_e\big)$.

The Rayleigh-limit IR power per carbon atom (`_ir_per_atom`) comes from a $1\ {\rm nm}$ `CARRIERS["aromatic"]` grain
({doc}`/physics/microphysics/carbon-optics`); if DustEM CM20 datasets are unavailable (`DatasetUnavailable`), it falls
back to an analytic Rayleigh cross-section per carbon atom
$C_{\rm abs}/\mathrm{atom} = \min\!\big(\kappa_{\rm abs}(\lambda)\, m_{\rm C},\, \pi a^2 / n_{\rm ref}\big)$ with
$\kappa_{\rm abs}(\lambda) = 30\,(100\,\mu\mathrm{m}/\lambda)^2\ {\rm cm^2\,g^{-1}}$ and $a = 1\ {\rm nm}$. To avoid
scalar loops inside `PairRule.apply`, `cell_release_fn` evaluates $R_{{\rm abs},g} = N_{\rm C}\sigma_{\rm C,UV} F_g$
with $\sigma_{\rm C,UV} = 6\times 10^{-18}\ {\rm cm^2/C}$ ({cite:t}`gsdpah-LiDraine2001` FUV plateau) over RT groups
with $E_g \ge 5.6\ {\rm eV}$ plus `G0_bg` (entering as one 6–13.6 eV {cite:t}`gsdpah-Mathis1983` pseudo-group using the
physical speed of light `C_L`, not `c_red`), tabulates $R_{\rm rel}$ on a `(n_mol=6, n_host=12)` log-radius grid, and
interpolates bilinearly in $(\ln a_{\rm molec}, \ln a_{\rm host})$.

## Symbols

All symbols used on this page are summarised in {numref}`tbl-gsdpah-symbols`.

:::{table} Summary of symbols used in the PAH–grain seam and lean PAH kernel equations.
:name: tbl-gsdpah-symbols

| Symbol | Units | Meaning |
|---|---|---|
| $a_{\rm mol}, a_{\rm nano}$ | $\mathrm{cm}$ | Seam radii on the carbon grid: molecular top ($N_{\rm C} = 400$, $\approx 1.06\ {\rm nm}$) and nano-grain top ($\approx 20\ {\rm nm}$). |
| $a_{\rm molec}, a_{\rm host}$ | $\mathrm{cm}$ | Radii of an adsorbing PAH molecule and its host grain in `release.cell_release_fn`. |
| $N_{\rm C}, N_{\rm H}, N_{{\rm H},0}$ | — | Carbon atom count, current hydrogen atom count, and intact parent hydrogen count of a PAH state. |
| $s_k$ | — | Bin-to-anchor carbon ratio $N_{{\rm C},k} / N_{{\rm C},j(k)}^{\rm anc}$ used for linear ($s_k$) and area ($s_k^{2/3}$) observable scaling. |
| $W_o(Z, N_{\rm H})$ | observable units | State-resolved observable weight for observable $o$ (`OBSERVABLES`), giving $O_o = \sum_{Z,N_{\rm H}} W_o F$. |
| $F_g, f_{{\rm unit},g}$ | $\mathrm{cm^{-2}\,s^{-1}}$ | Cell photon flux in RT group $g$ and unit-field ($G_0 = 1$) basis flux of group $g$. |
| $G_0, G_{0,g}$ | Habing | FUV energy density in units of $5.29\times 10^{-14}\ {\rm erg\,cm^{-3}}$ (6–13.6 eV); $G_{0,g} = P_{\rm tot}/P_{{\rm unit},g}$ is the state-dependent absorbed-power effective field for multiphoton kernels ({eq}`eq-gsdpah-g0-eff`). |
| $P_{\rm tot}$ | $\mathrm{erg\,s^{-1}}$ | Total absorbed photon power per molecule summed over all active RT groups (from the linear `absorbed` observable). |
| $\kappa, \kappa_{\rm mp}(G_0)$ | $\mathrm{cm}^2$ (jumps), obs.$\times\,\mathrm{cm}^2$ (obs.) | Per-flux single-photon (`photon_k`, `photon_w`) and multiphoton (`mp_k`, on `G0_MP_NODES`) jump or observable kernels. |
| $\zeta_{\rm cr}, \zeta(\mathrm{H}_2)$ | $\mathrm{s}^{-1}$ | Primary CR ionisation rate per H atom (RAMSES-RTZ convention) and per $\mathrm{H}_2$ molecule ($\zeta(\mathrm{H}_2) = 2\,\zeta_{\rm cr}$). |
| $k_{\rm cat}, \dot{C}_{\rm erode}$ | $\mathrm{s}^{-1}, \mathrm{C\,s^{-1}}$ | Catastrophic whole-molecule destruction rate (`carbon_cat / N_C`) and sequential carbon erosion rate (`carbon_erode`). |
| $S_N, S_M$ | $\mathrm{cm^{-3}\,s^{-1}}, \mathrm{g\,cm^{-3}\,s^{-1}}$ | Net Pass 1a/1b fragment-deposition source rates into PAH bins for `CODE D17` analytic integration ({eq}`eq-gsdpah-d17`). |
| $\Phi_{\rm C}$ | — | Coulomb-modified fraction of the geometric collision flux $\sigma\langle v\rangle$ in a speed window (`coulomb_rate_factor`; can exceed $1$ under Coulomb focusing). |
| $R_{{\rm abs},g}, R_{\rm rel}$ | $\mathrm{s}^{-1}$ | Adsorbed-molecule photon absorption rate $N_{\rm C}\sigma_{\rm C,UV} F_g$ in group $g$ and total photo-release rate $\sum_g R_{{\rm abs},g}(P_{\rm th} + Y_{\rm pd})$. |
| $S_{\rm eff}, t_{\rm bury}$ | —, $\mathrm{s}$ | Photo-release sticking efficiency $1/(1 + R_{\rm rel} t_{\rm bury})$ ({eq}`eq-gsdpah-seff`) and one-layer ($0.34\ {\rm nm}$) burial time. |

:::

(gsd-pah-seam-approximations)=
### Design choices and open caveats

:::{admonition} Choice: Absorbed-power multiphoton scaling, nearest-anchor mapping, and `CODE D17` analytic sinks
:class: calima-choice

- **Faithful kernel compression:** `AnchorKernels` extracts the full `pycalima.pahchem` joint $(Z, N_{\rm H})$ network
  (fission routing, C 1s Auger stack, super-H chain, bare-skeleton channels) by basis differencing rather than
  re-implementing simplified rate laws, pairing absorbed-power-weighted $G_{0,g}$ multiphoton interpolation
  ({eq}`eq-gsdpah-g0-eff`) with exact 2-basis {cite:t}`gsdpah-Padovani2018` cosmic-ray blending ({eq}`eq-gsdpah-cr-blend`).
- **Nearest-anchor scaling:** PAH bins scale observables from their nearest compact anchor in $\ln N_{\rm C}$
  ({eq}`eq-gsdpah-anchor-map`) by $s_k$ (absorption/destruction) or $s_k^{2/3}$ (collisional capture), keeping the
  anchor's $P(Z)$ unchanged across the bin.
- **Analytic stiff sinks (`CODE D17`):** Integrating {eq}`eq-gsdpah-d17` analytically avoids both exponential
  extinguishing and linear overshooting when fragment injection competes with stiff catastrophic destruction.
:::

:::{admonition} Open question: Seam transition, ion collapsing, PAH impact thresholds, and photo-release assumptions
:class: calima-open

- **Physical offset across $a_{\rm mol}$:** The step in $\langle Z\rangle$ and photoelectric heating at $N_{\rm C} = 400$
  ({numref}`fig-gsdpah-seam`) reflects the transition between discrete molecular physics and continuum grain charging;
  bridging intermediate nano-grains ($N_{\rm C} \sim 400$–$2000$) remains an open microphysical problem.
- **Ion collapsing:** `CellInputs.ions` tuples are collapsed to effective $\mathrm{H}^+$ density via `effective_ions`
  unless explicit `(name, n)` pairs are passed; ions absent from `coll_kinds` scale from $\mathrm{H}^+$ by
  $\sqrt{m_{\rm H}/m_i}$.
- **Pair-rule thresholds & clusters:** `V_STICK` ($4\ {\rm km\,s^{-1}}$) and `V_DESTROY` ($7\ {\rm km\,s^{-1}}$) are
  scaled from $\mathrm{C}_{60}$/cluster impact data (factor $\sim 2$ uncertainty), and molecule–molecule van der Waals
  clustering is omitted.
- **Photo-release simplifications:** `cell_release_fn` uses a flat FUV plateau cross-section
  ($6\times 10^{-18}\ {\rm cm^2/C}$), ignores host curvature and H heat capacity in `p_thermal`, and uses the analytic
  $\beta = 2$ Rayleigh IR fallback when DustEM CM20 tables are absent.
:::

## Validation

Lean PAH kernels, per-cell equilibrium observables, stiff source integration, and seam coupling are verified directly
against full `pycalima.pahchem` reference runs and analytical limits:

- **Multiphoton accuracy across six decades:** {numref}`fig-gsdpah-multiphoton` confirms that `FORMAT_VERSION >= 3`
  multiphoton kernels ({eq}`eq-gsdpah-g0-eff`) reproduce exact `pycalima.pahchem` carbon-loss rates and bare-skeleton
  fractions across $G_0 \in [1, 10^6]$.
- **Exact 2-basis cosmic-ray reproduction:** {numref}`fig-gsdpah-cr` verifies that {eq}`eq-gsdpah-cr-blend` matches full
  `pycalima.pahchem` dark-core charging, heating, and knock-out carbon loss across the {cite:t}`gsdpah-Padovani2018`
  $[\zeta_L, \zeta_H]$ blend interval and scaled wings.
- **Stiff fragment-source convergence & conservation:** {numref}`fig-gsdpah-d17` confirms that {eq}`eq-gsdpah-d17`
  relaxes smoothly to the quasi-steady equilibrium $S_M/k_{\rm cat}$ at arbitrary stiffness $k_{\rm cat}\Delta t \gg 1$
  while conserving carbon mass identically.
- **Build-time & interpolation checks:** Every anchor build asserts `carbon_erode + carbon_cat == carbon`, and
  log-space temperature interpolation (`_interp_t`) reduces midpoint errors on steep super-H addition barriers from
  $28\text{–}120\%$ to $3\text{–}8\%$.

## Related pages

- {ref}`gsd-physics` — shared carbon-mass grid (`CarbonLayout`) and `precool` / `update` ordering.
- {doc}`/physics/pah-photophysics/index`, {doc}`/physics/pah-photophysics/absorption`, {doc}`/physics/pah-photophysics/hydrogenation`, {doc}`/physics/pah-photophysics/destruction`, and {doc}`/physics/pah-photophysics/energetic-particles` — full molecule-resolved PAH photophysics compressed into `AnchorKernels`.
- {ref}`gsd-charge-balance`, {doc}`/physics/microphysics/charging-heating`, and {doc}`/physics/microphysics/charging-cm20` — continuum grain `ChargeState` joined to `PAHCellState` via `SeamChargeState`.
- {doc}`/physics/microphysics/carbon-optics` — `a-C(:H)` aromatic carrier IR optics used in `release.py`.
- {ref}`gsd-shattering` — sub-grid shattering fragment routing into molecular PAH bins (`CODE D3` + `CODE D17`).
- {ref}`gsd-sputtering-remap` — `sputtering.sputter` characteristic remap used for sequential PAH `carbon_erode`.
- {ref}`gsd-effective-ice` — dark-core cosmic-ray UV floor vs. direct cosmic-ray passages in `AnchorKernels`.

## References

```{bibliography}
:filter: docname in docnames
:keyprefix: gsdpah-
:labelprefix: gsdpah-
```
