(gsd-sputtering-sublimation)=
# Sputtering and sublimation

Thermal sputtering and thermal sublimation are the two grain-erosion processes that return refractory dust mass to the
gas phase in CALIMA's grain-size distribution module (`pycalima.gsd`). Sputtering operates in hot ionised gas
($T \gtrsim 10^6\ {\rm K}$), where energetic thermal ions knock atoms off the grain surface; sublimation operates
whenever grains are heated above $T_d \gtrsim 10^3\ {\rm K}$ by intense radiation or hot-gas collisions, driving vapour
emission from the solid surface. Both processes shrink grains along size-space characteristics $\dot{a}(a) \le 0$ and
return all eroded and below-grid mass to the gas phase following the pipeline

$$
Y(E) \;\longrightarrow\; \langle Y v \rangle_T(a) \;\longrightarrow\; \dot{a}(a) \;\longrightarrow\; \text{characteristic remap} \;\longrightarrow\; \Delta M_{\rm gas},
$$ (eq-gsdspu-pipeline)

where $Y(E)$ is the single-ion sputtering yield at impact energy $E$, $\langle Y v \rangle_T(a)$ is its Maxwellian
velocity average at gas temperature $T$ and grain radius $a$, $\dot{a}(a) \equiv da/dt$ is the radial erosion speed,
and $\Delta M_{\rm gas}$ is the total dust mass density returned to the gas.

(gsd-sputtering-yields)=
## Sputtering microphysics

Single-ion sputtering yields and Maxwellian-averaged erosion rates live in
`pycalima.models.dust_gas_collisions.dust_sputtering` and are wrapped for GSD bins by `pycalima.gsd.sputtering`.

### Semi-infinite Bohdansky / Nozawa yields

An incident ion of atomic mass $M_i$ [amu], atomic number $Z_i$, and impact kinetic energy $E$ [eV] sputters a target
grain of mean atomic mass $M_d$ (tabulated as $\bar{A}_d$ [amu] in {numref}`tbl-gsdspu-materials`), mean atomic number
$Z_d$ ($\bar{Z}_d$), surface binding energy $U_0$ [eV], and empirical fit parameter $K$ only above the sputtering
threshold (`threshold_energy`, {cite:t}`gsdspu-Bohdansky1984`):

$$
E_{\rm sp} = \begin{cases}
\dfrac{U_0}{g(1 - g)}, & M_i / M_d \le 0.3, \\[8pt]
8\,U_0\,(M_i / M_d)^{1/3}, & M_i / M_d > 0.3,
\end{cases}
\qquad g = \frac{4 M_i M_d}{(M_d + M_i)^2},
$$ (eq-gsdspu-threshold)

where $g$ is the maximum elastic energy-transfer fraction in a head-on collision. Above $E_{\rm sp}$,
`sputtering_yield` evaluates the semi-infinite yield of {cite:t}`gsdspu-Tielens1994` and {cite:t}`gsdspu-Nozawa2006`:

$$
Y_\infty(E) = \frac{3.56}{U_0}\,\frac{M_i}{M_i + M_d}\,\frac{Z_i Z_d}{\sqrt{Z_i^{2/3} + Z_d^{2/3}}}\,
\frac{\alpha(\mu)}{K\mu + 1}\,s_n(\varepsilon)\left[1 - \left(\frac{E_{\rm sp}}{E}\right)^{2/3}\right]
\left(1 - \frac{E_{\rm sp}}{E}\right)^2,
$$ (eq-gsdspu-yield-inf)

where $\mu = M_d / M_i$, and the dimensionless energy-redistribution factor (`alpha_energy`) is $\alpha(\mu) = 0.2$ for
$\mu \le 0.5$, $0.1/\mu + 0.25(\mu - 0.5)^2$ for $0.5 < \mu \le 1$, and $0.3(\mu - 0.6)^{2/3}$ for $\mu > 1$. The
nuclear stopping factor (`screened_Coulomb_function`) uses the Ziegler–Biersack–Littmark (ZBL,
{cite:t}`gsdspu-Ziegler1985`) universal nuclear stopping form paired with the Lindhard screening length
(`screening_length`), $a_{\rm sc} = 0.885\,a_0 / \sqrt{Z_i^{2/3} + Z_d^{2/3}}$ (with Bohr radius
$a_0 = 5.291\times 10^{-9}\ {\rm cm}$):

$$
s_n(\varepsilon) = \begin{cases}
\dfrac{0.5\ln(1 + 1.1383\,\varepsilon)}{\varepsilon + 0.01321\,\varepsilon^{0.21226} + 0.19593\sqrt{\varepsilon}}, & \varepsilon \le 30, \\[8pt]
\dfrac{\ln\varepsilon}{2\varepsilon}, & \varepsilon > 30,
\end{cases}
\qquad \varepsilon = \frac{M_d}{M_d + M_i}\,\frac{a_{\rm sc}}{Z_i Z_d e^2}\,E_{\rm erg},
$$ (eq-gsdspu-zbl)

where $\varepsilon$ is the reduced Lindhard energy, $e$ is the elementary charge in statcoulombs, and $E_{\rm erg}$ is
the ion energy in erg (cgs; `ion_energy * eV2erg`).

### Projected range $R_p(E)$ and Bragg's rule

When an ion's projected range $R_p(E)$ approaches or exceeds the grain diameter, ions traverse the grain and deposit
only part of their energy near the surface. `compute_penetration_depth_bragg` and `compute_penetration_depth`
implement a compound-target {cite:t}`gsdspu-Biersack1968` PRAL solver (`_pral_projected_range_arrays`) combining
nuclear stopping and harmonically blended electronic stopping via Bragg's rule:

- **Electronic stopping** (`electronic_stopping_cs`): for each target element $j$ (atomic number $Z_j$, atomic mass
  $M_j$), low-velocity {cite:t}`gsdspu-LindhardScharff1961` stopping
  $S_{{\rm LS},j} = 8\pi Z_i^{1/6} Z_i Z_j (Z_i^{2/3} + Z_j^{2/3})^{-3/2} a_0 e^2 (v / v_0)$ (with ion speed $v$ and
  Bohr velocity $v_0 = 2.18769\times 10^8\ {\rm cm\,s^{-1}}$) is blended harmonically ($p = 2$) with non-relativistic
  Bethe–Bloch stopping:

  $$
  S_{e,j} = \left(S_{{\rm LS},j}^{-2} + S_{{\rm BB},j}^{-2}\right)^{-1/2}, \qquad
  S_{{\rm BB},j} = \frac{4\pi Z_{\rm eff}^2 e^4 Z_j}{m_e v^2}\,\ln\!\left(\mathrm{e} + \frac{2 m_e v^2}{I_j}\right),
  $$ (eq-gsdspu-se)

  where $m_e$ is the electron mass, $Z_{\rm eff} = Z_i[1 - \exp(-125(v/c)Z_i^{-2/3})]$ is the Barkas/Bohr effective
  charge ($c$ is the speed of light), and $I_j$ are the ICRU Report 49 elemental mean excitation energies
  {cite:p}`gsdspu-ICRU1993` (`_icru49_mean_excitation_eV`). The $\ln(\mathrm{e} + 2 m_e v^2 / I_j)$ argument (with
  Euler's number $\mathrm{e}$) keeps $S_{e,j}$ infinitely differentiable at all energies while recovering exact
  Bethe–Bloch at high $E$.
- **Nuclear stopping**: $S_{n,j} = 4\pi a_{{\rm sc},j} Z_i Z_j e^2 \frac{M_i}{M_i + M_j}\,s_n(\varepsilon_j)$, where
  $a_{{\rm sc},j}$ and $\varepsilon_j$ are evaluated for target element $j$ via {eq}`eq-gsdspu-zbl`.
- **PRAL projected-range ODE**: summing over constituent elements with atomic fractions $f_j$, mean target atomic mass
  $\bar{m} = \sum_j f_j m_j$ ($m_j = M_j m_u$ in g), bulk solid density $\rho$, and elemental number densities
  $n_j = f_j \rho / \bar{m}$,

  $$
  \frac{d R_p}{d E} + \lambda(E)\,R_p = \beta(E), \qquad
  \lambda(E) = \frac{\sum_j n_j (M_j / M_i) S_{n,j}}{2 E \sum_j n_j (S_{n,j} + S_{e,j})}, \qquad
  \beta(E) = \frac{1}{\sum_j n_j (S_{n,j} + S_{e,j})},
  $$ (eq-gsdspu-pral)

  integrated upward using an exact integrating-factor exponential step (unconditionally stable even for stiff
  light-ion/heavy-target pairs such as H on Fe). For $E \in [1\ {\rm eV},\ 100\ {\rm MeV}]$, `_build_pral_range_table`
  seeds $R_p(1\ {\rm eV})$ with a 128-node sub-integration from $10^{-4}\ {\rm eV}$, performs one 256-node upward sweep
  per ion–material pair, caches $(\ln E, \ln R_p)$ in `_RANGE_TABLE_CACHE` (LRU capacity 256), and interpolates linearly
  in $(\ln E, \ln R_p)$. Outside $[1\ {\rm eV},\ 100\ {\rm MeV}]$, `compute_penetration_depth_bragg` and
  `compute_penetration_depth` integrate directly with 128 log-spaced nodes from $10^{-4} E_{\rm init}$ to $E_{\rm init}$.

As shown in {numref}`fig-gsdspu-ranges`, the PRAL + Bragg solver matches {cite:t}`gsdspu-NISTSTAR` PSTAR/ASTAR
reference ranges across graphite, ${\rm SiO_2}$, and iron.

:::{figure} ../../_static/gsd/04-sputtering/ranges_vs_nist.png
:name: fig-gsdspu-ranges
:width: 100%
:alt: Projected range rho*R_p versus ion energy for H and He in graphite, SiO2, and iron compared to NIST PSTAR and ASTAR.

Projected mass range $\rho R_p(E)$ for H (top) and He (bottom) in graphite, ${\rm SiO_2}$, and iron from
`compute_penetration_depth_bragg` (solid blue) compared against {cite:t}`gsdspu-NISTSTAR` PSTAR/ASTAR reference ranges
(black circles) and the legacy pre-PRAL penetration-depth implementation (dashed red).
:::

### Finite-grain size correction ({cite:t}`gsdspu-Bocchio2014`, {cite:t}`gsdspu-Bocchio2016`)

When `do_size_correction=True`, `sputtering_yield` multiplies {eq}`eq-gsdspu-yield-inf` by the {cite:t}`gsdspu-Bocchio2016`
finite-grain correction `max(0.0, bocchio_correction(x, fit_params))`, where $x = a / (0.7\,R_p(E))$:

$$
f_{\rm size}(x) = \begin{cases}
1 + p_1 \exp\!\left(-\dfrac{[\ln(x / p_2)]^2}{2 p_3^2}\right) - p_4 \exp\!\left(-(p_5 x - p_6)^2\right), & x \ge 1, \\[10pt]
a_B \exp\!\left(-\dfrac{[\ln(x / b_B)]^2}{2 c_B^2}\right), & x < 1,
\end{cases}
$$ (eq-gsdspu-bocchio)

where $p_1 \ldots p_6$ and $(a_B, b_B, c_B)$ (keys `'a'`, `'b'`, and `'c'` in `size_correction_fitparams`) are empirical
Monte-Carlo fit parameters bundled for `'C'`, `'MgSiO4'`, and `'MgSiO3'`. Near $x \approx 1$, the ion cascade reaches
both the front and back surfaces, boosting the yield strongly ($f_{\rm size} \approx 4.4$ for carbon at $x = 1$,
remaining $> 1$ across $x \sim 1$–$3$); for $x \ll 1$ (very small grains or very hot gas), ions pass through with little
energy deposition and the yield drops steeply ({numref}`fig-gsdspu-erosion`).

:::{figure} ../../_static/gsd/04-sputtering/erosion_before_after.png
:name: fig-gsdspu-erosion
:width: 100%
:alt: Neutral thermal sputtering rates for graphite and silicate grains from 1 nm to 1000 nm before and after the projected-range fix.

Neutral thermal sputtering rates $|da/dt|/n_{\rm H}$ (top) and new/old ratios (bottom) for `graphite` (left) and
`silicate` (right) across $a = 1$–$1000\ {\rm nm}$ before (dashed) and after (solid) the PRAL projected-range fix
({eq}`eq-gsdspu-pral`). Correcting $R_p(E)$ substantially lowers high-temperature ($T \gtrsim 10^7\ {\rm K}$) erosion
of nano-grains where fast ions traverse the grain.
:::

### Charged-grain Coulomb cross section

For a grain of charge number $Z_g$ (see {ref}`gsd-charge-balance`, {doc}`/physics/microphysics/charging-heating`, and
{doc}`/physics/microphysics/charging-cm20`) and an incident ion of charge number $Z_k$, define the electrostatic energy
shift in eV as $\phi = -Z_k Z_g e^2 / a$ divided by `eV2erg` ($\phi > 0$ attractive, $\phi < 0$ repulsive; in
`average_yields_T` and `average_yields_T_fixed_charge`, $E_{\rm charge} = -\phi$). An ion arriving from infinity with
kinetic energy $E_i$ strikes the grain at $E_{\rm eff} = E_i + \phi$ with an effective collision cross section
$\sigma(E_i) = \pi a^2 \max(0, 1 + \phi / E_i)$.

`average_yields_T`, `average_yields_T_fixed_phi`, `average_yields_T_phi_batch`, `average_yields_T_fixed_charge`, and
`export_rates_T_phi` include this $\max(0, 1 + \phi / E_i) = \max(0, E_{\rm eff} / E_i)$ Coulomb focusing/defocusing
factor in the Maxwellian velocity average:

$$
\langle Y v \rangle(T, \phi) = \int_{v_{\min}}^\infty f_{\rm MB}(v; M_i, T)\,v\,\max\!\left(0,\, 1 + \frac{\phi}{E_i}\right)\,Y(E_i + \phi)\,dv,
$$ (eq-gsdspu-charged-avg)

where $f_{\rm MB}(v; M_i, T)$ is the 3-D Maxwell–Boltzmann speed distribution for ion mass $M_i$ at temperature $T$, and
$Y(E_{\rm eff}) = Y_\infty(E_{\rm eff})\,f_{\rm size}(x)$ (or $Y_\infty$ in the bulk limit). The quadrature grid
(`_maxwellian_velocity_grid`) places `nbins_v` log-spaced velocity nodes from $v_{\min} = \sqrt{2 E_{\rm lo} / M_i}$
(with $E_{\rm lo} = \max(E_{\rm sp} - \phi,\ 10^{-4} k_{\rm B} T)$ converted to erg, `_FLOOR_KT = 1e-4`, where $k_{\rm B}$
is Boltzmann's constant) up to $E_{\rm lo} + 40\,k_{\rm B} T$ (`_TAIL_KT = 40.0`), eliminating step discontinuities in $T$.

:::{admonition} Exact Boltzmann identity for charged-grain sputtering
:class: calima-extra

Under the change of variables $E_{\rm eff} = E_i + \phi$ in {eq}`eq-gsdspu-charged-avg`, the Coulomb cross-section
factor cancels the $E_i$ Jacobian: $v\,(1 + \phi/E_i)\,dv \propto E_{\rm eff}\,dE_{\rm eff}$ while
$\mathrm{e}^{-E_i / k_{\rm B} T} = \mathrm{e}^{\phi / k_{\rm B} T}\,\mathrm{e}^{-E_{\rm eff} / k_{\rm B} T}$.
Consequently, for all potentials below threshold ($\phi < E_{\rm sp}$, covering every repulsive potential and all
attractive potentials below $E_{\rm sp}$), the charged-to-neutral sputtering ratio satisfies the exact analytical
Boltzmann identity $\langle Y v\rangle(T, \phi) / \langle Y v\rangle(T, 0) = \mathrm{e}^{\phi / k_{\rm B} T}$
({numref}`fig-gsdspu-charged`).
:::

:::{figure} ../../_static/gsd/04-sputtering/charged_sputtering_a7.png
:name: fig-gsdspu-charged
:width: 100%
:alt: Charged-grain sputtering ratio versus phi/kT for He on 10 nm graphite at 1e6 K compared to the exact Boltzmann identity.

Charged-grain thermal sputtering ratio $\langle Y v\rangle(T, \phi) / \langle Y v\rangle(T, 0)$ (top) and relative error
(bottom) for He on $10\ {\rm nm}$ graphite at $T = 10^6\ {\rm K}$ ({eq}`eq-gsdspu-charged-avg`). Including the
$1 + \phi/E_i$ Coulomb cross-section factor (solid blue) matches the exact Boltzmann identity
$\mathrm{e}^{\phi/k_{\rm B} T}$ (dotted black) to numerical precision, whereas omitting it (dashed red) introduces
large errors for both repulsive and attractive potentials.
:::

### Multi-material sputtering registry (`SPUTTERING_MATERIALS`)

`dust_sputtering.SPUTTERING_MATERIALS` defines the per-composition sputtering parameters consumed by both `gsd.sputtering`
and `export_rates_T_phi` (with aliases `'amorphous_carbon'` $\to$ `'a-c'`, `'olivine'` $\to$ `'silicate'`, and
`'fe'` $\to$ `'iron'`), summarised in {numref}`tbl-gsdspu-materials` and plotted in {numref}`fig-gsdspu-multimaterial`.
Custom parameter dictionaries are also accepted by `_get_composition_sputtering_setup` (requiring `rho_dust`, `am_dust`,
`an_dust`, `surface_energy`, and `Kparam`).

:::{table} Per-composition sputtering parameters registered in `dust_sputtering.SPUTTERING_MATERIALS` ($\bar{A}_d$ and $\bar{Z}_d$ enter {eq}`eq-gsdspu-threshold`–{eq}`eq-gsdspu-zbl` as $M_d$ and $Z_d$).
:name: tbl-gsdspu-materials

| Key | $\rho$ [${\rm g\,cm^{-3}}$] | $\bar{A}_d$ [amu] | $\bar{Z}_d$ | $U_0$ [eV] | $K$ | Bocchio fit | Bragg elements |
|---|---:|---:|---:|---:|---:|---|---|
| `graphite` | 2.24 | 12.011 | 6 | 4.0 | 0.65 | `C` | C |
| `a-c` | 1.60 | 12.011 | 6 | 4.0 | 0.65 | `C` | C |
| `graphite_t94` | 2.24 | 12.011 | 6 | 7.5 | 0.61 | `C` | C |
| `silicate` | 3.30 | 24.60 | 12 | 5.7 | 0.10 | `MgSiO4` | Mg, Fe, Si, O (${\rm MgFeSiO_4}$) |
| `forsterite` | 3.27 | 20.10 | 10 | 5.8 | 0.10 | `MgSiO4` | Mg, Si, O (${\rm Mg_2SiO_4}$) |
| `enstatite` | 3.19 | 20.08 | 10 | 6.0 | 0.10 | `MgSiO3` | Mg, Si, O (${\rm MgSiO_3}$) |
| `iron` | 7.87 | 55.845 | 26 | 4.31 | 0.23 | `None` (bulk only) | Fe |

:::

:::{figure} ../../_static/gsd/04-sputtering/multimaterial_rates.png
:name: fig-gsdspu-multimaterial
:width: 100%
:alt: Multi-material thermal sputtering rates in the bulk limit (100 nm) and nano-grain regime (1 nm) with Bocchio size correction.

Multi-material thermal sputtering rates $|da/dt|/n_{\rm H}$ ({eq}`eq-gsdspu-dadt`) for solar-abundance projectiles
(`SOLAR_IONS`) in the bulk/large-grain limit ($a = 100\ {\rm nm}$, no size correction, left) and nano-grain regime
($a = 1\ {\rm nm}$, {cite:t}`gsdspu-Bocchio2016` + PRAL + Bragg, right). Metallic `iron` has no Bocchio fit
(`bocchio_fitparams = None`) and is evaluated in the bulk limit only.
:::

(gsd-sputtering-remap)=
## Bin-level erosion and exact characteristic remap

In `pycalima.gsd.sputtering`, thermal sputtering shrinks neutral grains along $\dot{a}(a) \le 0$:

$$
\frac{da}{dt}(a) = -\frac{m_d}{2\rho}\,n_{\rm H}\sum_i x_i \langle Y_i v \rangle_T(a),
$$ (eq-gsdspu-dadt)

where $m_d = \mathrm{am\_dust} \times m_u$ [g] is the mean target atomic mass ($m_u$ is the atomic mass unit), $n_{\rm H}$
is the hydrogen nucleon number density [$\mathrm{cm^{-3}}$], $x_i = n_i / n_{\rm H}$ is the gas-phase abundance of
projectile species $i$, and the factor $\tfrac{1}{2}$ combines the $\tfrac{1}{4}$ isotropic geometric flux ratio
($\pi a^2 / 4\pi a^2$) with the factor of $2$ angle-averaged yield enhancement over normal incidence
{cite:p}`gsdspu-DraineSalpeter1979`. `erosion_rate` evaluates {eq}`eq-gsdspu-dadt` (defaulting to `ions=SOLAR_IONS`,
`size_correction=True`, `nbins_v=150`): when `size_correction=True`, $\dot{a}$ is tabulated on `n_a = 33` log-spaced
radii across $[10^{-8}, 10^{-3}]\ {\rm cm}$, interpolated linearly in $\ln a$, and clamped to the endpoint values
outside that range (`np.interp`); when `size_correction=False`, $\dot{a}$ is constant in $a$. Passing `rho=grid.rho`
ensures the bulk density used for both $R_p(E)$ and the mass-to-radius conversion matches the grid's mass conservation.

Two projectile sets are supported:

- `SOLAR_IONS`: fully ionised {cite:t}`gsdspu-Asplund2009` solar H, He, C, O abundances (undepleted), used when
  cell-level element densities are not supplied;
- `cell_ions(elements, n_H)`: constructs projectile tuples from the cell's gas-phase densities across the ten RTZ
  elements in `ELEMENTS` (`H`, `He`, `C`, `N`, `O`, `Ne`, `Mg`, `Si`, `S`, `Fe`), mirroring RAMSES
  `set_sputtering_law` (unknown elements raise `ValueError`).

`sputter(grid, N, M, adot, dt, ...)` advances the two-moment bin state $(N, M)$ by:

1. tabulating $\dot{a}(a)$ on `table_points = 2000` log-spaced radii over $[0.3\,a_{\min},\ 3\,a_{\max}]$
   (`remap.velocity_table`);
2. integrating characteristics $a \mapsto X(a)$ exactly for piecewise-linear $\dot{a}(a)$ (`remap.advance`, with
   `walk=True` stepping cell-by-cell when $\dot{a}$ spans many decades, as when combined with ion field emission in
   `cell.update`);
3. remapping each bin's reconstructed profile (PL2M power law or `closures` piece) analytically onto the fixed grid via
   `remap.remap`, which returns `(N1, M1, lost_N, overflow_N, overflow_M)`. `sputter` then returns `(N1, M1, dM_gas)`
   with `dM_gas = sum(M) - sum(M1)` returning all eroded and below-grid mass to the gas. When `with_jump=True`, it
   returns a fourth value—the initial mass of Dirac-spike sub-populations eroded below the grid (`remap.spike_jump`,
   excluding the lowest `jump_skip` bins), which is already part of `dM_gas`.

In the per-cell operator (`pycalima.gsd.cell`), `Composition.erosion(T, n_H, elements=None)` accepts either a material
name or a custom callable `sputtering(T, n_H) -> da/dt(a)`. For named materials, it automatically sets
`size_correction` from `_get_composition_sputtering_setup(self.sputtering, 1.0)["bocchio_fitparams"] is not None`
(so `iron` runs cleanly in bulk mode without raising, while carbon and silicates apply {cite:t}`gsdspu-Bocchio2016`),
binds `rho=self.grid.rho`, and caches up to `EROSION_CACHE = 64` cell conditions per composition in a FIFO cache (oldest
entries evicted first).

(gsd-thermal-sublimation)=
## Thermal sublimation

Thermal sublimation kinetics live in `pycalima.models.dust_radiation.sublimation_kinetics`, backed by the compiled
database `data/external_data/sublimation_kinetics/sublimation_models.toml` and coupled to bin-level growth/evaporation
in `pycalima.gsd.exchange` (with equilibrium dust temperatures $T_d$ supplied by {ref}`gsd-tdust-extinction` and
{doc}`/physics/microphysics/radiation`).

### Vapour pressure and Hertz–Knudsen–Langmuir vs. GD89 kinetics

`get_sublimation_model(material, dataset=None)` returns a frozen `SublimationModel` (default dataset `"fiducial"`,
configurable globally via `set_default_dataset`). Each dataset specifies the bulk evaporation flux $J(T)$
[solid units ${\rm cm^{-2}\,s^{-1}}$] at dust temperature $T$ in one of two forms:

- **Hertz–Knudsen–Langmuir (`form = "hkl"`, default `"fiducial"`):** sums over vapour channels $c$ (`VapourChannel`),
  each carrying $n_c$ (`units_per_molecule`) solid units per vapour molecule of mass $m_c$, equilibrium vapour pressure
  $P_c(T)$ (parameterised by $A_{10,c}$ and $B_{10,c}$), and sticking/evaporation coefficient $\alpha_c(T)$
  (parameterised by $\alpha_{0,c}$ and activation temperature $\alpha_{T,c}$):

  $$
  J(T) = \sum_c n_c\,\alpha_c(T)\,\frac{P_c(T)}{\sqrt{2\pi m_c k_{\rm B} T}}, \qquad
  \log_{10} P_c\ [{\rm dyn\,cm^{-2}}] = A_{10,c} - \frac{B_{10,c}}{T}, \qquad
  \alpha_c(T) = \min\!\left(1,\ \alpha_{0,c}\,\mathrm{e}^{-\alpha_{T,c}/T}\right).
  $$ (eq-gsdspu-hkl)

  `SublimationModel.flux(T)` evaluates {eq}`eq-gsdspu-hkl` directly (called by `CellLaw.E`), while `log_flux(T)`
  evaluates $\ln J(T)$ with `np.logaddexp.reduce` so low-$T_d$ rates never underflow (used by `sublimation_gate`).
  `condensation_alpha(T)` computes the log-space channel average of $\alpha_c(T)$ weighted by $n_c P_c(T) / \sqrt{m_c}$
  (omitting $\alpha_c$ from the weights) so detailed balance holds at saturation.
- **{cite:t}`gsdspu-GuhathakurtaDraine1989` (`form = "gd89"`):** legacy Arrhenius form
  $J(T) = \alpha P_0\,\mathrm{e}^{-B/T}$, retained for literature comparisons on `graphite`, `amorphous_carbon`,
  `silicate`, and `forsterite`. Calling `GrainMaterial.sublimation_model("GD89")` automatically falls back to
  `growth.vapour` (`"fiducial"`) for materials without a GD89 dataset (e.g. `enstatite`, `iron`).

### Kelvin curvature term, `CellLaw.E`, and `sublimation_gate`

Small grains sublimate faster because surface tension $\gamma$ (`sigma_erg_cm2` in the TOML file) lowers their
effective binding energy: $B(N) = B - \theta N^{-1/3}$, where `SublimationModel.theta` is either tabulated (`theta_K`)
or derived from surface energy as $\theta = (32\pi/3)^{1/3} V_{\rm unit}^{2/3} \gamma / k_{\rm B}$ (with solid-unit
volume $V_{\rm unit}$). In `exchange.CellLaw`, each evaporated unit removes volume $V_{\rm evap} = V_F / n_{\rm upf}$
(where $V_F = m_F / \rho$ is the formula-unit volume and $n_{\rm upf}$ is `GrowthData.units_per_formula`) with rescaled
Kelvin constant $\theta_F = \theta (V_{\rm evap} / V_{\rm unit})^{2/3}$ (`formula_unit_kelvin`), satisfying the
classical Kelvin equivalence $\theta_F N_F^{-1/3} / T_d = 2 V_{\rm evap} \gamma / (k_{\rm B} a T_d)$. This gives the
per-grain radial sublimation speed $E_{\rm subl}(a)$ [$\mathrm{cm\,s^{-1}}$] inside
$\dot{a}(a; n_k) = n_k G_k(a) - E(a)$ (`CellLaw.E`):

$$
E_{\rm subl}(a) = V_{\rm evap}\,J\!\left(T_d(a)\right)\,\exp\!\left(\min\!\left(\frac{\theta_F\,N_F^{-1/3}}{T_d(a)},\ 700\right)\right),
\qquad N_F = \max\!\left(\frac{4\pi a^3}{3 V_{\rm evap}},\ 1\right),
$$ (eq-gsdspu-esubl)

where $N_F$ is the number of formula units in the grain, $T_d(a)$ is interpolated linearly in $\ln a$ through bin
geometric centres, and any optional extra loss $E_{\rm extra}(a)$ is added on top.

To avoid evaluating negligible exponentials in cold ISM cells,
`sublimation_gate(model, a=GATE_RADIUS, t=GATE_TIME, V=None, theta=None)` uses `brentq` on $T \in [30,\,2\times 10^4]\ {\rm K}$
to find the temperature $T_{\rm gate}$ at which a `GATE_RADIUS` $= 10^{-7}\ {\rm cm}$ ($1\ {\rm nm}$) grain sublimates
by its own radius in `GATE_TIME` $= 10\ {\rm Gyr}$. Whenever $\max_b T_{d,b} < T_{\rm gate}$, `CellLaw.gated` is `True`
and `CellLaw.E` skips thermal sublimation (still returning any `E_extra`), which is guaranteed to be exact to the
$10\ {\rm Gyr}$ tolerance for all grains with $a \ge 1\ {\rm nm}$.

### Material-dependent fiducial sublimation curves

Key fiducial (`"hkl"`) parameters in `sublimation_models.toml` for the primary GSD refractory materials are listed in
{numref}`tbl-gsdspu-sublimation`. The database also bundles alternative datasets `GD89`
{cite:p}`gsdspu-GuhathakurtaDraine1989`, `W18` {cite:p}`gsdspu-Woitke2018`, `N03` {cite:p}`gsdspu-Nozawa2003`,
`vL14a` {cite:p}`gsdspu-vanLieshout2014`, and `Z70_TW57`, plus more than 20 additional species such as fayalite,
silica, troilite, corundum, SiC, TiC, and water ice.

:::{table} Fiducial Hertz–Knudsen–Langmuir ({eq}`eq-gsdspu-hkl`) sublimation parameters in `sublimation_models.toml` for the primary GSD refractory materials.
:name: tbl-gsdspu-sublimation

| Material | Vapour channel(s) | $A_{10}$ | $B_{10}$ [K] | $\alpha_0$ | $\alpha_T$ [K] | $\gamma$ [${\rm erg\,cm^{-2}}$] | Source / notes |
|---|---|---|---|---:|---:|---:|---|
| `graphite` / `amorphous_carbon` | C, ${\rm C_2}$, ${\rm C_3}$ | 14.078, 16.112, 16.174 | 37180, 44830, 41343 | 0.24, 0.50, 0.023 | 0 | 1400 | {cite:t}`gsdspu-Zavitsanos1966,gsdspu-Zavitsanos1970`; a-C proxies graphite |
| `silicate` / `forsterite` | ${\rm Mg_2SiO_4}$ | 14.809 | 28363 | 0.10 | 0 | 436 | {cite:t}`gsdspu-Nagahara1994` via {cite:t}`gsdspu-vanLieshout2014` ($7\text{–}40\times$ GD89) |
| `enstatite` | ${\rm MgSiO_3}$ | 14.345 | 27259 | 0.10 | 0 | 400 | {cite:t}`gsdspu-Woitke2018` free evaporation (formal congruent) |
| `iron` | Fe | 13.124 | 20924 | $4.22 = \mathrm{e}^{1.44}$ | 2595 | 1800 | {cite:t}`gsdspu-Chase1998` + {cite:t}`gsdspu-Tachibana2011` $\alpha(T)$ (capped at 1 for $T \gtrsim 1800\ {\rm K}$) |

:::

### Design choices and open caveats

:::{admonition} Choice: Fiducial HKL kinetics, canonical `f_corr=False`, and neutral GSD sputtering
:class: calima-choice

- **HKL `"fiducial"` over legacy GD89:** CALIMA adopts multi-channel Hertz–Knudsen–Langmuir kinetics ({eq}`eq-gsdspu-hkl`)
  calibrated to laboratory free-evaporation experiments rather than the single-Arrhenius {cite:t}`gsdspu-GuhathakurtaDraine1989`
  fit (which underestimates forsterite evaporation by $7\text{–}40\times$).
- **Canonical evaporation in `Population`:** The GD89 microcanonical factor `f_corr` is off by default so fixed-$T_d$
  small clusters do not freeze and canonical evaporation stays consistent with steady-state nucleation.
- **Neutral thermal sputtering in `gsd.sputtering`:** `erosion_rate` and `Composition.erosion` currently evaluate
  neutral-grain thermal sputtering (`do_dust_charge=False`); charged-grain $(T, \phi)$ tables ({eq}`eq-gsdspu-charged-avg`)
  are produced via `dust_sputtering.export_rates_T_phi` for RAMSES lookup.
:::

:::{admonition} Open question: Finite-size Fe sputtering, incongruent enstatite, and a-C vapour pressures
:class: calima-open

- **Metallic iron finite-size sputtering:** `iron` has `bocchio_fitparams = None` and is evaluated in the bulk limit
  (`size_correction=False`) because no {cite:t}`gsdspu-Bocchio2016` Monte-Carlo size-correction fit exists for metallic Fe.
- **Incongruent and amorphous sublimation:** `enstatite` (`congruent = false`) evaporates incongruently in laboratory
  experiments (losing ${\rm SiO_2}$ to leave a forsterite residue) and is represented by a formal congruent row;
  `amorphous_carbon` proxies `graphite` vapour pressures, which are a lower bound for metastable amorphous carbon.
:::

:::{note}
**Implementation history.** Several upgrades documented on this page correspond to tracked audit items in the codebase:
`CODE A1b` (Biersack PRAL + Bragg's rule + Lindhard–Scharff/Bethe–Bloch projected range), `CODE A7` (charged-grain
Coulomb cross-section factor $1 + \phi/E_i$), `CODE B1` (below-grid Dirac-spike mass tracking via `remap.spike_jump`),
`CODE B10` (bounded FIFO `EROSION_CACHE = 64`), and `CODE C5` (ten-element RTZ projectile densities via `cell_ions`).
:::

## Validation

Sputtering microphysics, projected-range tables, charged-grain quadrature, characteristic remapping, and sublimation
kinetics are anchored against experimental and analytical benchmarks:

- **Projected-range accuracy:** {numref}`fig-gsdspu-ranges` verifies `compute_penetration_depth_bragg` ({eq}`eq-gsdspu-pral`)
  against {cite:t}`gsdspu-NISTSTAR` PSTAR/ASTAR reference ranges for H and He in graphite, ${\rm SiO_2}$, and iron from
  keV to $100\ {\rm MeV}$, eliminating the high-temperature nano-grain over-erosion of the legacy range approximation
  ({numref}`fig-gsdspu-erosion`).
- **Charged-grain Boltzmann identity:** {numref}`fig-gsdspu-charged` confirms that {eq}`eq-gsdspu-charged-avg` matches
  the exact identity $\langle Y v\rangle(T, \phi) / \langle Y v\rangle(T, 0) = \mathrm{e}^{\phi/k_{\rm B}T}$ to
  numerical precision across both repulsive and attractive potentials below $E_{\rm sp}$.
- **Mass conservation & spike accounting:** Analytic characteristic remapping (`sputter`) conserves dust plus gas mass
  exactly (`dM_gas = sum(M) - sum(M1)`) and tracks below-grid Dirac-spike losses via `remap.spike_jump`.
- **Laboratory sublimation anchors:** Fiducial vapour pressures and evaporation coefficients in
  {numref}`tbl-gsdspu-sublimation` match laboratory measurements for graphite {cite:p}`gsdspu-Zavitsanos1966,gsdspu-Zavitsanos1970`,
  forsterite {cite:p}`gsdspu-Nagahara1994,gsdspu-vanLieshout2014`, enstatite {cite:p}`gsdspu-Woitke2018`, and metallic
  iron {cite:p}`gsdspu-Chase1998,gsdspu-Tachibana2011`.

## Related pages

- {ref}`gsd-physics` — operator ordering of sputtering and sublimation inside `cell.update`.
- {ref}`gsd-materials-registry` — sputtering and sublimation keys on `GrainMaterial`.
- {ref}`gsd-charge-balance`, {doc}`/physics/microphysics/charging-heating`, and {doc}`/physics/microphysics/charging-cm20` — grain potential $\phi$ entering charged-grain sputtering cross-sections.
- {ref}`gsd-tdust-extinction` and {doc}`/physics/microphysics/radiation` — equilibrium dust temperatures $T_d$ driving thermal sublimation.
- {ref}`gsd-multichain-accretion` — `CellLaw` coupling between accretion, sublimation $E_{\rm subl}$, and `E_extra`.
- {ref}`gsd-pah-cell-operator`, {doc}`/physics/pah-photophysics/destruction`, and {doc}`/physics/pah-photophysics/energetic-particles` — sequential PAH carbon erosion (`carbon_erode`) and hot-gas collisions below $a_{\rm mol}$.

## References

```{bibliography}
:filter: docname in docnames
:keyprefix: gsdspu-
:labelprefix: gsdspu-
```
