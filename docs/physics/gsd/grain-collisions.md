(gsd-grain-collisions)=
# Grain–grain collisions

When two dust grains collide at contact speed $v_{\rm imp}$, they stick below the coagulation threshold $v_{\rm coag}$,
bounce between $v_{\rm coag}$ and the shattering threshold $v_{\rm shat}$, and crater or shatter above $v_{\rm shat}$.
The operators in CALIMA's `pycalima.gsd.collisions`, `coagulation`, and `shattering` modules advance the per-bin number
and mass densities $(N_i, M_i)$ on a `MassGrid`; `velocities` and `pairs` supply their collision rates and outcome
channels. Below, we document the relative-velocity and Coulomb-barrier model, sticking and icy surface energies,
cratering and multi-chain shattering, sub-grid fragment routing, and the two-moment MPRK22 integrator.

## Bin representation

Each bin's in-bin closure (`closures.GSDMethod`) is represented by two nodes $(m_{i,a}, w_{i,a})$ (`bin_nodes`)—by
default the lower and upper number halves split at the median, or the 2-point Gauss rule in radius—reproducing $N_i$
and $M_i$ exactly. With `method.kernel_average > 1`, node-pair rates and products are averaged over $n \times n$
equal-number sub-slices (`_kernel_averaged_terms`).

## Collision models

A collision model supplies outcome channels (`Channel`) specifying a rate coefficient $K_c(p, q)$
[${\rm cm^3\,s^{-1}}$], optional remnant masses $m_{\rm rem}$, and power-law fragment spectra. Channels are required to
be symmetric under $p \leftrightarrow q$ (swapping the two grains' product sets), so each pair is evaluated only once
for $q \ge p$.

(gsd-collision-velocities)=
## Relative velocities and Coulomb barriers

`pycalima.gsd.velocities.RelativeVelocity` (backed by `pycalima.gsd.grain_motion`) computes, for every node pair
$(a_1, m_1, \rho_1)$ and $(a_2, m_2, \rho_2)$, the isotropic rms random speed $\Delta V$ and systematic relative drift
$\mu$ (`pair_statistics`, `pair_statistics_cross`):

$$
\Delta V^2 = \Delta V_{\rm Br}^2 + \Delta V_{\rm turb}^2 + v_{{\rm gyro}, 1}^2 + v_{{\rm gyro}, 2}^2, \qquad
\mu = \sqrt{\bigl|v_d(a_1) - v_d(a_2)\bigr|^2 + \mu_{\rm AD}^2},
$$ (eq-gsdcol-dv-mu)

where $\Delta V_{\rm Br}$ is the Brownian rms speed, $\Delta V_{\rm turb}$ is the turbulent relative speed,
$v_{{\rm gyro}, i}$ is the MHD gyroresonant speed of grain $i$, $v_d(a)$ is any external drift speed (e.g. radiation
pressure), and $\mu_{\rm AD}$ is the ambipolar relative drift. All stopping times are Epstein,
$t_s = \rho_s a / (\rho_g v_{\rm th})$ with gas mass density $\rho_g$, grain solid density $\rho_s$, and mean thermal
speed $v_{\rm th} = \sqrt{8 k_B T / (\pi \mu_p m_H)}$ (`epstein_stopping_time`, where $k_B$ is Boltzmann's constant,
$T$ is the gas temperature, $\mu_p$ is the mean particle weight, and $m_H$ is the hydrogen mass). Brownian motion
contributes $\Delta V_{\rm Br}^2 = 3 k_B T / m_{\rm red}$ (`brownian_rms_cross`), with reduced mass
$m_{\rm red} = m_1 m_2 / (m_1 + m_2)$. The neutral kinematic viscosity is $\nu = v_{\rm th} / (3 n_{\rm H} \sigma_n)$
(`sigma_neutral = 2e-15` ${\rm cm^2}$); when the ionisation fraction `x_ion` ($x$) is supplied, ion–ion Coulomb
scattering ($\ln\Lambda = 20$, `COULOMB_LOG`; {cite:t}`gsdcol-Braginskii1965`) is added as
$\nu = (v_{\rm th} / 3 n_{\rm H})[(1 - x)/\sigma_n + x / (x\sigma_C + (1 - x)\sigma_n)]$, where $\sigma_C$ is the
Coulomb scattering cross section.

### {cite:t}`gsdcol-OrmelCuzzi2007` turbulent coupling

Turbulence driven at velocity $v_{\rm turb}$ and outer scale $L$ (eddy turnover time $\tau_L = L / v_{\rm turb}$,
Kolmogorov timescale $\tau_\eta = \tau_L / \sqrt{\max(v_{\rm turb} L / \nu, 1)}$, Stokes number
${\rm St} = t_s / \tau_L$, Reynolds factor ${\rm Re}^{-1/2} = \tau_\eta / \tau_L$) is evaluated via the full
closed-form {cite:t}`gsdcol-OrmelCuzzi2007` (Eqs. 16–18) expression (`ormel_cuzzi_dv`, `ormel_cuzzi_dv_cross`) with
$V_g^2 = \tfrac{3}{2} v_{\rm turb}^2$ and $\Delta V_{\rm turb}^2 = \Delta V_{\rm I}^2 + \Delta V_{\rm II}^2$:

$$
\frac{\Delta V_{\rm I}^2}{V_g^2} = \frac{{\rm St}_1 - {\rm St}_2}{{\rm St}_1 + {\rm St}_2}
\left[\frac{{\rm St}_1^2}{{\rm St}_{12}^* + {\rm St}_1} - \frac{{\rm St}_1^2}{1 + {\rm St}_1} - (1 \leftrightarrow 2)\right],
$$ (eq-gsdcol-oc-1)

$$
\frac{\Delta V_{\rm II}^2}{V_g^2} = \sum_{i=1,2}\left[{\rm St}_{12}^* - {\rm Re}^{-1/2}
+ \frac{{\rm St}_i^2}{{\rm St}_i + {\rm St}_{12}^*} - \frac{{\rm St}_i^2}{{\rm St}_i + {\rm Re}^{-1/2}}\right],
$$ (eq-gsdcol-oc-2)

where ${\rm St}_{12}^* = \operatorname{clip}(\max({\rm St}_1^*, {\rm St}_2^*), {\rm Re}^{-1/2}, 1)$ and
${\rm St}^* = y^*({\rm St})\,{\rm St}$ for ${\rm St} < 1$ (and $1$ above). The class boundary $y^*$ solves
$\tfrac{2}{3} y(y - 1)^2 - (1 + y)^{-1} = -{\rm St}/(1 + {\rm St})$ by 60-step bisection (`y_star="exact"`,
`ormel_cuzzi_y_star`), or uses the constant approximation `y_star="approx"` ($y^* = 1.6$).

:::{admonition} Choice: Full smooth Ormel & Cuzzi expressions over piecewise regime limits
:class: calima-choice

`RelativeVelocity` always evaluates the smooth full forms {eq}`eq-gsdcol-oc-1`–{eq}`eq-gsdcol-oc-2` rather than the
piecewise regime limits (`form="limits"` on `grain_motion.ormel_cuzzi_dv` and `ormel_cuzzi_dv_cross`), avoiding the
$2.4\times$ discontinuities near $\tau_\eta$ that cause adaptive step-size chatter.
:::

### {cite:t}`gsdcol-Yan2004` MHD gyroresonance and ambipolar drift

Two magnetohydrodynamic velocity channels activate independently when the magnetic field strength $B > 0$ and grain
charges are supplied:

- **MHD fast-mode gyroresonance** (`yan_lazarian_gyro_v`; {cite:t}`gsdcol-Yan2004`): active when $B > 0$,
  `mhd_gyro=True`, turbulence is present ($v_{\rm turb} > 0$, $L > 0$), and `charges` is provided. Charged grains with
  Larmor frequency $\omega_L = |Z_{\rm rms}| e B / (m c)$ ($e$ is the elementary charge, $c$ is the speed of light, and
  $Z_{\rm rms}$ is the rms grain charge number) and magnetisation parameter $\Gamma_L = \omega_L t_s$ resonate with fast
  magnetosonic modes at $k_{\rm res} = \omega_L / v_{\rm ph}$ (fast-mode phase speed $v_{\rm ph} = \sqrt{v_A^2 + c_s^2}$,
  Alfvén speed $v_A = B / \sqrt{4\pi\rho_g}$, adiabatic sound speed $c_s$ with $\gamma_{\rm ad} = 5/3$) whenever
  $k_{\rm res} L \ge 1$. Along a Kraichnan $k^{-3/2}$ cascade driven at $v_{\rm drive} = v_{\rm turb}\min(1, M_A)$
  (Alfvén Mach number $M_A = v_{\rm turb}/v_A$),

  $$
  v_{\rm gyro}(a) = v_{\rm drive}\,(k_{\rm res} L)^{-1/4}\,\frac{\Gamma_L}{\sqrt{1 + \Gamma_L^2}}\,
  \exp\!\left[-\!\left(\frac{k_{\rm res}}{k_c}\right)^2\right], \qquad
  k_c = \min\!\left(k_{c,{\rm visc}},\, k_{c,{\rm in}}\right),
  $$ (eq-gsdcol-gyro)

  where the viscous cutoff wavenumber is $k_{c,{\rm visc}} = [v_{\rm turb}^2 / (\nu v_{\rm ph}\sqrt{L})]^{2/3}$ and,
  for $0 < x_{\rm ion} < 0.99$, ion–neutral damping gives
  $k_{c,{\rm in}} = [2\nu_{ni} v_{\rm turb}^2 / (v_A^2 v_{\rm ph}\sqrt{L})]^{2/3}$ with
  $\nu_{ni} = n_i \langle\sigma v\rangle_{in}$ (`SIGMA_V_IN = 1.9e-9` ${\rm cm^3\,s^{-1}}$;
  {cite:t}`gsdcol-Draine1983`). Because gyroresonance is uncorrelated across grains,
  $v_{{\rm gyro}, 1}^2 + v_{{\rm gyro}, 2}^2$ adds into $\Delta V^2$ in {eq}`eq-gsdcol-dv-mu` ({numref}`fig-gsdcol-yld04`).
- **Ambipolar drift** (`ambipolar_dv_cross`; {cite:t}`gsdcol-Guillet2020`, Eq. 18): active whenever $B > 0$,
  $V_{\rm AD} > 0$, and at least one population carries `charges` (independent of `mhd_gyro`). Each grain with Hall
  parameter $\Gamma = \langle Z\rangle e B t_s / (m c)$ drifts at $-\Gamma_\parallel V_{\rm AD}$ parallel and
  $\Gamma_\perp V_{\rm AD}$ perpendicular to the ion–neutral drift speed $V_{\rm AD}$, giving

  $$
  \mu_{\rm AD} = V_{\rm AD}\sqrt{(\Delta\Gamma_\parallel)^2 + (\Delta\Gamma_\perp)^2}, \qquad
  \Gamma_\parallel = \frac{\Gamma^2}{1 + \Gamma^2}, \qquad
  \Gamma_\perp = \frac{\Gamma}{1 + \Gamma^2},
  $$ (eq-gsdcol-ad)

  where $\Delta\Gamma_{\parallel,\perp} = \Gamma_{\parallel,\perp}(a_1) - \Gamma_{\parallel,\perp}(a_2)$. This
  ambipolar drift is combined in quadrature with any external `drift(a)` (e.g. radiation pressure via
  `terminal_drift_velocity`) in {eq}`eq-gsdcol-dv-mu`, treating the two drift directions as orthogonal.

:::{figure} ../../_static/gsd/05-collisions/yld04_mhd_velocities.png
:name: fig-gsdcol-yld04
:width: 100%
:alt: Grain relative velocities with YLD04 MHD gyroresonance versus hydrodynamic turbulence in CNM and WNM.

Equal-size relative speed $\Delta V(a)$ ({eq}`eq-gsdcol-dv-mu`) for `graphite`, `silicate`, and `iron` in a CNM
($T = 100\ {\rm K}$, $B = 6\ \mu{\rm G}$, $x_i = 10^{-3}$, left) and WNM ($T = 8000\ {\rm K}$, $B = 5\ \mu{\rm G}$,
right), comparing {cite:t}`gsdcol-Yan2004` MHD gyroresonance ({eq}`eq-gsdcol-gyro`, solid) against hydrodynamic
{cite:t}`gsdcol-OrmelCuzzi2007` turbulence ({eq}`eq-gsdcol-oc-1`–{eq}`eq-gsdcol-oc-2`, dotted). Horizontal dashed lines
mark each material's shattering threshold $v_{\rm shat}$.
:::

### Collision-speed distribution and Coulomb barriers

With $\alpha = \sqrt{3/2}/\max(\Delta V, \Delta V_{\min})$ ($\Delta V_{\min} = 10^{-10}\ {\rm cm\,s^{-1}}$, `DV_MIN`)
and normalised drift $s = \alpha\mu$, the relative speed $v$ at infinity follows the skewed Maxwellian of
{cite:t}`gsdcol-Guillet2020` (App. C):

$$
f(v) = \frac{\alpha}{\sqrt{\pi}\,\mu}\,v\left[e^{-\alpha^2(v - \mu)^2} - e^{-\alpha^2(v + \mu)^2}\right].
$$ (eq-gsdcol-skewed-mb)

Point-charge Coulomb focusing ($v_C^2 < 0$) or repulsion ($v_C^2 > 0$), where
$v_C^2 = 2 Z_1 Z_2 e^2 / [(a_1 + a_2) m_{\rm red}]$ and $u_C^2 = \alpha^2 v_C^2$, rescales the geometric impact cross
section $\sigma = \pi(a_1 + a_2)^2$ at speed $v$ at infinity to $\sigma_{\rm eff} = \sigma (1 - v_C^2 / v^2)$ and the
contact speed to $v_{\rm imp}^2 = v^2 - v_C^2$. `coulomb_rate_factor(alpha, s, vC2, v_lo, v_hi)` returns the fraction
of $\sigma\langle v\rangle$ with contact speed in $[v_{\rm lo}, v_{\rm hi}]$:

- When all pairs have $s < 10^{-4}$ (`np.all`), it evaluates the closed form $P(U_a) - P(U_b)$ with
  $P(U) = (1 + U^2 - u_C^2) e^{-U^2}$ and $U_{a,b} = \alpha\sqrt{\max(v_{{\rm lo},{\rm hi}}^2 + v_C^2, 0)}$.
- Otherwise, it evaluates `flux_above(U, s) - uC2 * inverse_moment_above(U, s)` in log space using `scipy.special.erfcx`.
- **Underflow cuts:** before evaluating exponentials or `erfcx`, pairs with $U_a^2 > 746$ (no drift) or $U_a > s$ and
  $(U_a - s)^2 > 746$ (with drift) are masked to zero—bit-identical in IEEE float64 without drift ($\exp(-746) = 0.0$),
  while with drift the dropped terms are $\lesssim 10^{-320}$.

For charged grains (with charge distributions from {ref}`gsd-charge-balance`, {doc}`/physics/microphysics/charging-heating`,
{doc}`/physics/microphysics/charging-cm20`, and {doc}`/physics/pah-photophysics/charge-balance`),
`GrainCollisions._pair_fields`, `CrossShattering._pair_fields_cross`, and `PairRule._fractions` average
`coulomb_rate_factor` over the charge points $(Z_i, w_i)$ of both partners. Only the collision rates are
charge-averaged; the quantile-channel impact speeds use the **mean-charge** barrier
$v_{\rm imp} = \sqrt{\max(v_q^2 - v_C^2(\langle Z\rangle), v_{\rm shat}^2)}$. Two charge-quadrature modes are
supported ({numref}`fig-gsdcol-charges`):

- **Default (`ChargeState.charge_points`, `Options.exact_charges=False`):** 3-point Gauss–Hermite quadrature
  (`GH3_X` $= \sqrt{3}\{-1, 0, 1\}$, `GH3_W` $= \{1, 4, 1\}/6$) around $(\langle Z\rangle, \sigma_Z)$.
- **Exact discrete $P(Z)$ (`ChargeState.collision_charges`, `Options.exact_charges=True`):** wherever both bracketing
  area nodes are narrow (`discrete` True, $\sigma_Z < 3$), the exact integer PMFs are mixed linearly in $\ln a$ on the
  union of their integer charges (pruning slots below `min_weight = 1e-10` and renormalising), preserving exact integer
  Coulomb barriers and $Z = 0$ neutral channels; wide distributions ($\sigma_Z \ge 3$) fall back to 3-point
  Gauss–Hermite.

:::{figure} ../../_static/gsd/05-collisions/a2_exact_vs_gh3.png
:name: fig-gsdcol-charges
:width: 100%
:alt: Equal-size coagulation and shattering kernels comparing exact discrete P(Z) sums against default 3-point Gauss-Hermite quadrature.

Equal-size collision kernels $K(a, a)$ for coagulation (blue) and shattering (red) in a CNM ($100\ {\rm K}$,
$n_{\rm H} = 30\ {\rm cm^{-3}}$, left) and WNM ($8000\ {\rm K}$, $n_{\rm H} = 0.5\ {\rm cm^{-3}}$, right), comparing
exact discrete $P(Z)$ sums (`collision_charges`) against the default 3-point Gauss–Hermite quadrature (`charge_points`).
The largest deviation occurs for nm-scale CNM grains where discrete integer charges ($Z \in \{-1, 0, +1\}$) govern the
coagulation barrier.
:::

(gsd-coagulation)=
## Coagulation and bin-to-bin transfer

Pure perfect-sticking coagulation (`pycalima.gsd.coagulation.coagulate`) wraps `collisions.CoagulationModel(kernel)`
and `collide`, merging every colliding pair $(m_p, m_q)$ into one remnant of mass $m_p + m_q$. Inside
`shattering.GrainCollisions(..., coagulation=True)`, grains stick when their contact speed falls below the
{cite:t}`gsdcol-Chokshi1993` / {cite:t}`gsdcol-HirashitaYan2009` (Eq. 8) threshold (`coagulation_threshold`):

$$
v_{\rm coag} = 2.14\,F_{\rm stick}
\left(\frac{a_1^3 + a_2^3}{(a_1 + a_2)^3}\right)^{1/2}
\frac{\gamma^{5/6}}{E^{1/3}\,R_{12}^{5/6}\,\rho^{1/2}}, \qquad
R_{12} = \frac{a_1 a_2}{a_1 + a_2}, \qquad
\frac{1}{E} = \frac{2(1 - \nu_P^2)}{E_Y},
$$ (eq-gsdcol-vcoag)

where $\gamma$ is the surface energy [${\rm erg\,cm^{-2}}$], $R_{12}$ is the reduced radius, $\rho$ is the grain solid
density, $E_Y$ is Young's modulus, $\nu_P$ is Poisson's ratio, $E$ is the Hertzian reduced elastic modulus, and
$F_{\rm stick} = 10$ {cite:p}`gsdcol-Blum2000,gsdcol-Yan2004,gsdcol-HirashitaYan2009`. Grains between $v_{\rm coag}$ and
$v_{\rm shat}$ bounce. For monomer-scale aggregate restructuring, `grain_motion.rolling_energy` additionally provides
the {cite:t}`gsdcol-DominikTielens1997` rolling energy $E_{\rm roll} = 6\pi^2 \xi_{\rm crit} \gamma_s a_\mu$
($\xi_{\rm crit} = 2\times 10^{-7}\ {\rm cm}$), where $\gamma_s$ is the monomer surface energy and $a_\mu$ is the
reduced monomer radius (for monomers of radius $2 a_\mu$).

### Icy surface energies

Water-ice mantles raise the surface energy from bare refractory values ($\gamma = 25\ {\rm erg\,cm^{-2}}$ for
silicate, $12\ {\rm erg\,cm^{-2}}$ for graphite; {numref}`tbl-gsdcol-elastic`) to
$\gamma_{\rm ice} = 370\ {\rm erg\,cm^{-2}}$ (`ice.IceParams.gamma_ice`; {cite:t}`gsdcol-DominikTielens1997`). In
`pycalima.gsd.ice`, `ice_pair_gamma(gamma_bare, gamma_ice=370.0)` and `blend_icy_kernels(K_bb, K_bi, K_ii, f_bare)` are
standalone helpers (not called automatically by `GrainCollisions` or `cell.update`): callers compute bare–bare
($K_{bb}$), bare–ice ($K_{bi}$), and ice–ice ($K_{ii}$) kernels using the geometric-mean surface energy
$\gamma_{ij} = \sqrt{\gamma_i \gamma_j}$ for bare–ice contacts and blend them per bin pair $(i, j)$ by their ice-free
fractions $f_i, f_j \in [0, 1]$ (from {ref}`gsd-effective-ice`):

$$
K_{ij} = f_i f_j\,K_{bb} + \bigl[f_i(1 - f_j) + (1 - f_i)f_j\bigr]\,K_{bi} + (1 - f_i)(1 - f_j)\,K_{ii}.
$$ (eq-gsdcol-icy-blend)

### Bin-to-bin mass/number transfer and MPRK22 integration

For each ordered node pair $q \ge p$ in `collisions._pair_rows`, the collision rate is
$r = (1 - \tfrac{1}{2}\delta_{pq}) K_c(p, q) w_p w_q$, adding $r$ to the number losses $L_i$ and $L_j$ (two grains per
collision) and attributing products to donor bins $i, j$ in proportion to mass shares $f_p = m_p / (m_p + m_q)$ and
$f_q = 1 - f_p$:

- **Remnant spreading (`_deposit_segment`):** a merged or cratered remnant of mass $m_{\rm rem}$ is deposited uniformly
  in mass over $[m_{\rm rem} - h_w, m_{\rm rem} + h_w]$, bounded inside the image of its parent nodes' mass intervals
  (`_bounded_hw`). This keeps the mean mass exact while avoiding discontinuous bin-flip jumps as node masses cross bin
  edges.

:::{admonition} Conservative MPRK22 integration and in-bin self-transfer netting
:class: calima-extra

Mass flows $F_{k, i}$ (including overflow $k = N_b$ and sink $k = N_b + 1$) are integrated in `collide` (`_patankar`,
`_number`) with the second-order modified Patankar–Runge–Kutta scheme of {cite:t}`gsdcol-KopeczMeister2018`,
guaranteeing positivity and exact mass conservation to round-off. Number losses are Patankar-implicit and number gains
follow the delivered mass ratios $\theta_i = z_i^{\rm new} / z_i^{\rm den}$, after netting out in-bin self-transfers
(`same` $= \min(L_i, H_{ii})$ and $F_{k,k} = 0$): left in, sweep-up self-terms can exceed net rates by
$10^3\text{–}10^9\times$ and degrade the scheme to first order. `_hold_mean_mass` projects $N_i$ onto
$[M_i / m_{i+1/2}, M_i / m_{i-1/2}]$ while keeping $M_i$ exact.
:::

(gsd-shattering)=
## Shattering and cross-chain collisions

Above $v_{\rm shat}$, `shattering.GrainCollisions` represents the collision flux by `n_speed` (default 4) equal-flux
quantile channels above $v_{\rm shat}$ (`flux_quantile`, tabulated on $(\operatorname{asinh} s, \ln y)$), each carrying
rate coefficient $K_{\rm shat} / n_{\rm speed}$ at its quantile impact speed. Each grain of a colliding pair
$(m_1, m_2)$ at contact speed $v$ loses ejected mass $M_{\rm ej,1}$ and keeps a cratered remnant $m_1 - M_{\rm ej,1}$
{cite:p}`gsdcol-HirashitaKobayashi2013`, under two selectable laws (`ejected_mass`):

- **`"KT10"` (default in `GrainCollisions`, hard-coded in `cell.update`; {cite:t}`gsdcol-KobayashiTanaka2010`;
  {cite:t}`gsdcol-HirashitaKobayashi2013`, Eqs. 6–9):**

  $$
  M_{\rm ej,1} = \frac{\phi}{1 + \phi}\,m_1, \qquad
  \phi = \frac{E_{\rm imp}}{m_1 Q_D^*}, \qquad
  E_{\rm imp} = \frac{m_1 m_2 v^2}{2(m_1 + m_2)}, \qquad
  Q_D^* = \frac{P_1}{2\rho},
  $$ (eq-gsdcol-kt10)

  where $\phi$ is the dimensionless specific impact energy ratio, $E_{\rm imp}$ is the centre-of-mass collision kinetic
  energy, $Q_D^*$ is the specific disruption energy, and $P_1$ is the critical shattering pressure
  ({numref}`tbl-gsdcol-hugoniot`).
- **`"JTH96"` ({cite:t}`gsdcol-Tielens1994`; {cite:t}`gsdcol-Jones1996`; {cite:t}`gsdcol-HirashitaYan2009`;
  {cite:t}`gsdcol-HirashitaKobayashi2013`, Eqs. 2–4):** the mass $M$ shocked to critical pressure $P_1$ is

  $$
  \frac{M}{m_2} = \frac{1 + 2R}{2(1 + R)^{9/16}}\,\sigma_r^{-1/9}
  \left(\frac{\mathcal{M}_r^2}{\sigma_1 \mathcal{M}_1^2}\right)^{8/9}, \qquad
  \sigma(\mathcal{M}) = \frac{0.30\,(s_H + \mathcal{M}^{-1} - 0.11)^{1.3}}{s_H + \mathcal{M}^{-1} - 1},
  $$ (eq-gsdcol-jth96)

  with sound speed $c_0$, Hugoniot slope $s_H$, Mach numbers $\mathcal{M}_r = v / c_0$ and
  $\mathcal{M}_1 = 2\phi_1 / (1 + \sqrt{1 + 4 s_H\phi_1})$, dimensionless pressure $\phi_1 = P_1 / (\rho c_0^2)$,
  $\sigma_1 = \sigma(\mathcal{M}_1)$, $\sigma_r = \sigma(\mathcal{M}_r / (1 + R))$, and shock-impedance ratio
  $R = u_p / u_t$ (ratio of projectile to target post-shock particle speeds). Self-collisions (`_ejecta`) fix $R = 1$;
  for unlike materials in `CrossShattering` with `law="JTH96"`, `shock_impedance_ratio` solves the exact linear-Hugoniot
  pressure-matching quadratic $\rho_t(c_t + s_{H,t} u_t) u_t = \rho_p(c_p + s_{H,p} u_p) u_p$ with $u_t + u_p = v$
  (reducing to $\sqrt{s_{H,t} \rho_t / (s_{H,p} \rho_p)}$ as $v \to \infty$). Cratering ejects
  $M_{\rm ej,1} = \min(f_M M, m_1)$ ($f_M = 0.4$), switching to catastrophic disruption ($M_{\rm ej,1} = m_1$) whenever
  $M > m_1 / 2$.

Ejected fragments follow $dN/da \propto a^{-\alpha_f}$ ($\alpha_f = 3.3$) from `a_frag_min` (default
$3\times 10^{-8}\ {\rm cm}$, or the grid minimum in `cell.update`) up to $a_{f,\max} = (0.0204\,f)^{1/3} a_1$ with
$f = M_{\rm ej,1}/m_1$ {cite:p}`gsdcol-Guillet2009,gsdcol-HirashitaKobayashi2013`; if $a_{f,\max} <$ `a_frag_min`, all
ejecta go directly to the collector. Whole-bin fragment integrals are accumulated in $O(1)$ per pair via difference
arrays (`_fragments`, `_finish`; {cite:t}`gsdcol-Rafikov2020`).

### Verified `ShatterMaterial` constants

Hugoniot, shattering, and elastic constants bundled in `shattering.MATERIALS` are listed in
{numref}`tbl-gsdcol-hugoniot` and {numref}`tbl-gsdcol-elastic`. `SILICATE` and `GRAPHITE` follow
{cite:t}`gsdcol-HirashitaYan2009` (Table 2). `IRON` uses the Hugoniot and shattering constants of
{cite:t}`gsdcol-Tielens1994` (Table 1) and {cite:t}`gsdcol-Jones1996` (Table 1), correcting the latter's $10\times$
decimal typo ($0.055 \to 0.55\times 10^{12}\ {\rm dyn\,cm^{-2}}$) so that $2 u_p(P_1) = 2.4\ {\rm km\,s^{-1}}$ is
consistent with $v_{\rm shat} = 2.2\ {\rm km\,s^{-1}}$; its elastic constants ($\gamma, E_Y, \nu_P$) are generic solid
metallic-Fe values rather than from {cite:t}`gsdcol-Tielens1994` or {cite:t}`gsdcol-Jones1996`. The vaporisation
pressure $P_v$ is stored on `ShatterMaterial` for completeness but is not used by the collision operators.

:::{table} Hugoniot and shattering constants in `shattering.MATERIALS` entering {eq}`eq-gsdcol-kt10` and {eq}`eq-gsdcol-jth96`.
:name: tbl-gsdcol-hugoniot

| Material | $\rho$ [${\rm g\,cm^{-3}}$] | $c_0$ [${\rm km\,s^{-1}}$] | $s_H$ | $v_{\rm shat}$ [${\rm km\,s^{-1}}$] | $P_1$ [${\rm dyn\,cm^{-2}}$] | $P_v$ [${\rm dyn\,cm^{-2}}$] |
|---|---:|---:|---:|---:|---:|---:|
| `SILICATE` | 3.30 | 5.0 | 1.2 | 2.7 | $3.0\times 10^{11}$ | $5.4\times 10^{12}$ |
| `GRAPHITE` | 2.20 | 1.8 | 1.9 | 1.2 | $4.0\times 10^{10}$ | $5.8\times 10^{12}$ |
| `IRON` | 7.87 | 4.1 | 1.5 | 2.2 | $5.5\times 10^{11}$ | $5.2\times 10^{12}$ |

:::

:::{table} Elastic and sticking constants in `shattering.MATERIALS` entering `coagulation_threshold` ({eq}`eq-gsdcol-vcoag`).
:name: tbl-gsdcol-elastic

| Material | $\gamma$ [${\rm erg\,cm^{-2}}$] | $E_Y$ [${\rm dyn\,cm^{-2}}$] | $\nu_P$ |
|---|---:|---:|---:|
| `SILICATE` | 25 | $5.4\times 10^{11}$ | 0.17 |
| `GRAPHITE` | 12 | $3.4\times 10^{10}$ | 0.50 |
| `IRON` | 2000 | $2.1\times 10^{12}$ | 0.29 |

:::

### Cross-chain shattering

When `Options.cross_shattering=True` in `cell.update` (or directly via `collisions.collide_multi`), unlike dust chains
shatter one another across arbitrary $N_{\rm chains}$ without unlike-material coagulation ({numref}`fig-gsdcol-cross`):

- **`CrossShattering`** (`shattering.py`) evaluates directed shattering of a target chain by a projectile chain over
  the full $P_t \times P_p$ node rectangle (`cross_terms`, `_cross_accumulate`), skipping molecular bins
  (`molecular_bins`, `proj_molecular_bins`). Its pair table rescales the projectile radius axis by $\rho_p / \rho_t$ so
  the {cite:t}`gsdcol-OrmelCuzzi2007` turbulent cusp ($\rho_t a_t = \rho_p a_p$) remains on the triangle diagonal. Target
  remnants and fragments return strictly to the target chain.
- **`collide_multi`** (`collisions.py`) advances all $N_{\rm chains}$ in lockstep MPRK22 with one shared adaptive step
  $h$, summing each chain's self-collision $(F, L, H)$ with all incoming `cross_models[(k, j)]` terms. Because
  cross-chain shattering never transfers mass between chains, the joint Patankar matrix is block-diagonal: each chain
  solves its own `_patankar` system, guaranteeing positivity, exact per-chain mass conservation, and chain-order
  independence.

:::{figure} ../../_static/gsd/05-collisions/d19_cross_chain_shattering.png
:name: fig-gsdcol-cross
:width: 100%
:alt: Three-chain coupled shattering of a-C/graphite, Mg-silicate, and metallic iron over 5 Myr in a WNM.

Three-chain coupled shattering (`collide_multi` + `CrossShattering`) of `a-C / Graphite`, `Mg-Silicate`, and
`Metallic Iron` over $5\ {\rm Myr}$ in a WNM ($v_{\rm turb} = 10\ {\rm km\,s^{-1}}$), comparing isolated self-shattering
(blue dashed) against coupled cross-chain shattering (red solid). Cross-chain impacts from denser silicate and iron
projectiles strongly accelerate large-grain destruction and small-grain production in carbon and silicate.
:::

### Sub-grid fragments and carbon routing

Fragments (and remnants) falling below the grid's minimum edge $a_0$ are routed by `collector`
(`COLLECTORS = ("smallest", "remove")`, set on `Composition.collector`, `GrainCollisions`, and `CrossShattering`),
contrasted in {numref}`fig-gsdcol-collector`:

- **`"remove"` (`keep_small = False`, default; {cite:t}`gsdcol-HirashitaKobayashi2013`):** sub-grid mass enters the
  sink slot $F_{N_b + 1, i}$ and is returned to the gas stoichiometrically in `cell.update` (`_to_gas`).
- **`"smallest"` (`keep_small = True`; {cite:t}`gsdcol-HirashitaYan2009`):** sub-grid mass is retained in bin $0$ at
  the smallest edge ($H_{0, i} \mathrel{+}= dm / m_0$), keeping $100\%$ of dust mass inside the grain grid.

:::{figure} ../../_static/gsd/05-collisions/d3_collector_and_iron.png
:name: fig-gsdcol-collector
:width: 100%
:alt: KT10 shattering ejecta fraction using verified JTH96-Table-1 iron constants versus a silicate-parameter proxy, and collector remove versus smallest comparison.

Left: KT10 ({eq}`eq-gsdcol-kt10`) ejected mass fraction $M_{\rm ej}/m_1$ versus impact speed comparing verified
{cite:t}`gsdcol-Jones1996`-Table-1 `IRON` constants ($P_1 = 5.5\times 10^{11}\ {\rm dyn\,cm^{-2}}$,
$v_{\rm shat} = 2.2\ {\rm km\,s^{-1}}$) against a silicate-parameter proxy for iron, `SILICATE`, and `GRAPHITE`. Right:
effect of `collector="remove"` ($85.6\%$ dust mass retained after $5\ {\rm Myr}$) versus `collector="smallest"`
($100.0\%$ retained, piling fragments into the lowest bin).
:::

For carbon chains on a `CarbonLayout` grid (`pycalima.gsd.pairs.PairRule`), grain collisions partition the grid into
molecules ($a \le a_{\rm mol}$, $N_{\rm C} \le 400$), nano-grains (up to `A_NANO_CM = 20e-7` ${\rm cm}$), and grains:

- **Molecule + molecule:** zeroed (no covalent growth; PAH clustering not modelled).
- **Molecule + larger particle:** sticks below $v_{\rm stick} = 4\ {\rm km\,s^{-1}}$ (`V_STICK = 4.0e5` ${\rm cm\,s^{-1}}$)
  multiplied by optional photo-release $S_{\rm eff} \in [0, 1]$ (`release(a_mol, a_host)`), rebounds intact between,
  and is destroyed to gas above $v_{\rm destroy} = 7\ {\rm km\,s^{-1}}$ (`V_DESTROY = 7.0e5` ${\rm cm\,s^{-1}}$;
  requiring `collector="remove"`).
- **Sub-chain PAH routing hook (`cell.update` Pass 1b):** when `Composition.pah_operator` is attached, net
  shattering/explosion fragment gains landing in the molecular bins (`[:molecular_bins]`) are extracted as non-negative
  source rates $(s_N, s_M)$ and handed to `pah_operator.advance` without double-counting molecular losses
  ({ref}`gsd-pah-cell-operator`).

### Performance and step control

- **Pair tables and threading:** `GrainCollisions` tabulates $(\ln K_{\rm shat}, v_{\rm imp}, \ln K_{\rm stick})$ on a
  log-radius grid (`table_ppd = 24`) triangulated along the diagonal—keeping the {cite:t}`gsdcol-OrmelCuzzi2007`
  $|{\rm St}_1 - {\rm St}_2|$ cusp on triangle edges—and evaluates fused threaded pair sums (`_shatter_rows`,
  `run_rows`, `PAIRS_PER_THREAD = 15_000`) while pruning pairs below `prune = 1e-12` of total number and mass rates
  (`_shatter_totals`).
- **Adaptive step controller:** each MPRK22 substep (`collide` and `collide_multi`) checks three relative error terms
  against `errmax = 1e-3` (with absolute scale floor `atol = 1e-8` times total mass or number): the stage-2 vs stage-1
  mass difference, the stage-2 vs stage-1 number difference, and the `_hold_mean_mass` number projection error. The step
  size updates by $0.9\sqrt{{\rm errmax}/{\rm err}}$ clipped to $[0.2, 5]$, with minimum step floor $10^{-12}\Delta t$.

### Design choices and open caveats

:::{admonition} Choice: Hertzian reduced modulus correction, `KT10` default, and `collector="remove"`
:class: calima-choice

- **Reduced modulus in {eq}`eq-gsdcol-vcoag`:** CALIMA adopts the exact Hertzian reduced modulus
  $1/E = 2(1 - \nu_P^2)/E_Y$ of {cite:t}`gsdcol-Chokshi1993`, correcting {cite:t}`gsdcol-HirashitaYan2009`'s
  $(1 - \nu_P)^2$ misprint (which underestimated $v_{\rm coag}$ by $[(1 - \nu_P)/(1 + \nu_P)]^{1/3}$: $0.89$ for
  silicate and $0.69$ for graphite).
- **Shattering law & sub-grid routing:** `cell.update` defaults to `"KT10"` ({eq}`eq-gsdcol-kt10`) for both self and
  cross-chain shattering and `collector="remove"` (returning sub-grid ejecta stoichiometrically to the gas).
:::

:::{admonition} Open question: Sticking calibration, PAH–grain thresholds, and MHD approximations
:class: calima-open

- **Sticking threshold calibration:** `coagulation_threshold` uses $F_{\rm stick} = 10$ with {cite:t}`gsdcol-Chokshi1993`'s
  reduced modulus; both $F_{\rm stick} = 10$ and elevated dry surface energies ($\sim 10\times$ CTH93) address the same
  laboratory gap {cite:p}`gsdcol-Kimura2015,gsdcol-Steinpilz2019`, so only one should be applied at a time.
- **Cross-chain scope:** `CrossShattering` models unlike-material shattering only (no heterogeneous coagulation) and
  currently requires `method.kernel_average == 1`.
- **Carbon molecule–grain impact thresholds:** $v_{\rm stick} = 4\ {\rm km\,s^{-1}}$ (`V_STICK = 4.0e5` ${\rm cm\,s^{-1}}$)
  and $v_{\rm destroy} = 7\ {\rm km\,s^{-1}}$ (`V_DESTROY = 7.0e5` ${\rm cm\,s^{-1}}$, uncertain by $\sim 2\times$)
  are scaled from ${\rm C}_{60}$/cluster surface-impact data (an adopted assumption, not measured for PAHs).
- **MHD gyroresonance and drift:** `yan_lazarian_gyro_v` uses the root-mean-square charge $|Z_{\rm rms}|$ per radius
  rather than integrating over $P(Z)$, and `terminal_drift_velocity` uses neutral Epstein + supersonic drag without
  Coulomb drag in ionised gas.
:::

## Validation

Collision velocities, Coulomb-barrier quadrature, shattering constants, and conservative multi-chain integration are
verified against analytical and literature benchmarks:

- **Discrete charge quadrature vs. Gauss–Hermite:** {numref}`fig-gsdcol-charges` benchmarks default 3-point
  Gauss–Hermite quadrature against exact discrete $P(Z)$ sums (`Options.exact_charges=True`), isolating the nm-scale CNM
  regime where integer charge states ($Z \in \{-1, 0, +1\}$) govern the coagulation barrier.
- **MHD vs. hydrodynamic turbulence:** {numref}`fig-gsdcol-yld04` confirms that {cite:t}`gsdcol-Yan2004` fast-mode
  gyroresonance ({eq}`eq-gsdcol-gyro`) lifts large-grain velocities above $v_{\rm shat}$ in WNM conditions while
  viscous/ion–neutral damping recovers {cite:t}`gsdcol-OrmelCuzzi2007` limits at small sizes.
- **Verified iron Hugoniot constants:** {numref}`fig-gsdcol-collector` verifies that correcting the
  {cite:t}`gsdcol-Jones1996` Table 1 typo ($P_1 = 5.5\times 10^{11}\ {\rm dyn\,cm^{-2}}$) restores Hugoniot
  self-consistency ($2 u_p(P_1) = 2.4\ {\rm km\,s^{-1}} \approx v_{\rm shat} = 2.2\ {\rm km\,s^{-1}}$).
- **MPRK22 conservation & multi-chain invariance:** `collide` and `collide_multi` ({numref}`fig-gsdcol-cross`) conserve
  mass per chain to machine round-off, maintain strict positivity of $(N_i, M_i)$, and are invariant under chain
  reordering.

## Related pages

- {ref}`gsd-physics` — Pass 1 collision ordering and multi-chain moment conservation.
- {ref}`gsd-charge-balance`, {doc}`/physics/microphysics/charging-heating`, and {doc}`/physics/microphysics/charging-cm20` — `ChargeState` discrete $P(Z)$ distributions and Gauss–Hermite nodes used in Coulomb barriers.
- {ref}`gsd-effective-ice` — per-bin ice coverage $f_{\rm bare}$ feeding the icy surface-energy blend ({eq}`eq-gsdcol-icy-blend`).
- {ref}`gsd-seam-coupling` and {doc}`/physics/pah-photophysics/charge-balance` — `SeamChargeState` and `PairRule` 2-D charge weights for PAH–grain collisions.
- {ref}`gsd-pah-cell-operator` — `CODE D17` analytic integration of collisional fragment sources into molecular PAH bins.

## References

```{bibliography}
:filter: docname in docnames
:keyprefix: gsdcol-
:labelprefix: gsdcol-
```
