(gsd-materials-optics)=
# Materials and optics

This page traces the GSD optical pipeline from material record to complex refractive index $(n, k)$, single-grain
efficiencies $Q(a, \lambda)$ and per-gram opacities $\hat{\kappa}$, bin-averaged opacities $\kappa(s)$, Chebyshev
pseudo-bins, equilibrium dust temperatures $T_d$, and exported RAMSES tables.

(gsd-materials-registry)=
## Material registry

Every GSD operator (optics, shattering, sputtering, charging, sublimation, and accretion) reads its material constants
from one frozen `GrainMaterial` record in `pycalima.gsd.materials`, so every process agrees on the bulk density
$\rho$ and the mechanical, thermal, and chemical inputs. Lookup through `get_material` resolves aliases via
`resolve_material_name` (currently `"olivine"` $\to$ `"silicate"`) and raises `KeyError` on any unknown name: nothing
silently falls back to another material.

Custom materials are added with `register_material(material, overwrite=False)`, which checks that `material` is a
`GrainMaterial` and that every element in its growth stoichiometry appears in `ELEMENT_AMU` (`C`: 12.011, `O`: 15.9994,
`Mg`: 24.305, `Si`: 28.0855, `Fe`: 55.845 amu). Each record carries a `GrowthData` block defining:

- `formula`, the formula unit $((e, \nu_e), \ldots)$ and optional `units_per_formula` (number of vapour-species units
  per formula unit), from which `unit_mass_amu` and `atoms_per_gram()` follow;
- `T_lo` and `T_hi` [K], across which the sticking probability ramps log-linearly in $T_d$ from the low-$T_d$
  adsorption value to the vapour's evaporation coefficient $\alpha$ (`SublimationModel.condensation_alpha`), enforcing
  detailed balance at saturation;
- `vapour`, the `sublimation_kinetics` dataset (default `"fiducial"`, laboratory vapour pressures; `sublimation_model`
  falls back from `"GD89"` to `growth.vapour` for materials without a legacy GD89 entry).

Low-$T_d$ atomic sticking is provided by `esmerian26_sticking(element, T_gas)`, a degree-4 Bernstein polynomial in
$x = \log_{10}(T_g / 3\,{\rm K}) / \log_{10}(10^4 / 3)$ fitted to ReaxFF molecular-dynamics chemisorption of neutral
atoms on amorphous carbon (Esmerian et al. 2026, arXiv:2607.14237, Table 2; clamped at $3$–$10^4\ {\rm K}$). C and O
use the estimated total chemisorption ("est. tot. chem.") fits and Al, Si, and Fe use chemisorption ("chem."); the
fits are upper limits for `a-C:H` and are applied to every material because no silicate surface was simulated, with
`Mg` proxied by `Si` (`ESMERIAN26_PROXY`) and neutral values applied to all ion stages. For UV-passivated carbon
accretion, `EFFECTIVE_CARBON_STICKING = 0.0022` ($+0.0009/{-0.0006}$) gives the calibrated net refractory incorporation
probability below $T_{\rm lo}$.

**Proxy transparency.** Whenever a material lacks laboratory measurements for a specific process and borrows constants
from another species, the borrowed fields are recorded explicitly in `GrainMaterial.proxies` and traced in `sources`.

| Material | Gas key element | $\rho$ [${\rm g\,cm^{-3}}$] | Optics set | Formula unit | $T_{\rm lo}$–$T_{\rm hi}$ [K] | Borrowed `proxies` |
|---|---|---|---|---|---|---|
| `themis_ac` | C | 1.60 | `themis_cm20` | C | 1000–2250 | `shatter`, `sputtering`, `sublimation` |
| `graphite` | C | 2.20 | `draine_graphite` | C | 1000–2250 | — |
| `silicate` | Si | 3.30 | `astrosilicate` | ${\rm O_4MgSiFe}$ | 1000–1160 | — |
| `mg_silicate` | Si | 3.23 | `jaeger_mg_silicate` | ${\rm Mg_6Si_5O_{16}}$ (6) | 1000–1160 | `shatter`, `sputtering`, `charging`, `sublimation` |
| `forsterite` | Si | 3.27 | `jaeger_mg2sio4` | ${\rm Mg_2SiO_4}$ | 1000–1160 | `shatter`, `charging` |
| `enstatite` | Si | 3.19 | `jaeger_mgsio3` | ${\rm MgSiO_3}$ | 1000–1160 | `shatter`, `charging` |
| `iron` | Fe | 7.87 | `palik_fe` | Fe | 800–1000 | `charging` |
| `iron_oxide` | Fe | 5.74 | `henning_feo` | FeO | 800–1000 | `shatter`, `sputtering`, `charging`, `sublimation` |
| `ac_o_mantle` | C | 1.60 | `themis_cm20` | ${\rm C_4O}$ (4) | 1000–2250 | `optics`, `shatter`, `sputtering`, `charging`, `sublimation` |

*Notes:* Parentheses in the formula column give `units_per_formula` when different from 1. Densities for `graphite`
and `silicate` follow Hirashita & Yan (2009, Table 2); `themis_ac` follows DustEM `GRAIN_J13` (Jones et al. 2013;
Ysard et al. 2015); `iron` follows Nozawa et al. (2006) with shattering constants from Tielens et al. (1994) and Jones,
Tielens & Hollenbach (1996, Table 1, correcting the $10\times$ decimal typo in $P_1 = 5.5\times10^{11}\ {\rm dyn\,cm^{-2}}$).

(gsd-bundled-optics)=
## Bundled optical constants and FUV/EUV bridges

Single-grain optics draw from three optical-constant families, routed through `pycalima.gsd.optics` and
`pycalima.gsd.carbon`:

1. **`stx3141_supp` bundled tables** (`material_optics.load_nk` + `gsd.optics.material_nk`, `_STX_MATERIALS`):
   sol-gel amorphous ${\rm Mg_2SiO_4}$ (`forsterite`) and ${\rm MgSiO_3}$ (`enstatite`) from Jäger et al. (2003),
   their 74 %/26 % Bruggeman cosmic olivine–pyroxene mix (`mg_silicate`), metallic iron `Fe.dat` from Lynch & Hunter
   (1991) in Palik (`iron`, measured across 0.000124–285.7 µm), and wüstite `FeO.dat` from Henning et al. (1995)
   (`iron_oxide`, 0.2–500 µm). Within a table, `material_optics.refractive_index` interpolates $(n, k)$ log-log in
   $\lambda$; beyond $\lambda_{\max}$, it fits power laws over the last `EXTRAP_DEX` = 0.5 dex. For dielectrics
   ($k < n$ at $\lambda_{\max}$), $n$ is held constant and $k \propto \lambda^{s_k}$ is clamped to $s_k \in [-2, 0]$,
   which in the Rayleigh limit ($Q_{\rm abs} \propto x k \propto \lambda^{s_k - 1}$) yields an opacity
   $\kappa \propto \lambda^{-\beta}$ with $\beta = 1 - s_k \in [1, 3]$; for metals both $n$ and $k$ continue as fitted
   power laws.
2. **`draine_lee_1984` legacy tables** (`mie_per_gram`): Draine (2003) 1/3–2/3 graphite (`callindex.out_CpaD03_0.01`,
   `callindex.out_CpeD03_0.01`) and the smoothed-UV revision of Draine & Lee (1984) astronomical silicate
   (`eps_suvSil`; Weingartner & Draine 2001; Draine 2003), evaluated through `MieTheory`. RAMSES exports use
   `mie_per_gram` with `extend_xrays=True`, whereas cell $T_d$ tables (`material_optics("silicate", ...)`) call
   `_silicate_per_gram` (`use_fast_path=False`, no X-ray extension, extrapolating below $10^{-3}\ \mu{\rm m}$;
   labelled).
3. **THEMIS CM20 and Jones (2012) `a-C(:H)`** (`pycalima.gsd.carbon`): all carbon populations share one graded grid
   in carbon mass (`CarbonLayout`). Fixed-gap `CARRIERS` convert carbon mass $m_{\rm C}$ to total mass
   $m_{\rm C}(1 + f_{\rm H})$, where $X_{\rm H} = {\rm H}/({\rm H}+{\rm C}) = E_g / 4.3\ {\rm eV}$ by atom number
   (Jones 2012) and

   $$
   f_{\rm H} = \frac{X_{\rm H} m_{\rm H}}{(1 - X_{\rm H}) m_{\rm C}} \quad [{\rm g\,H\;per\;g\,C}].
   $$

   The `aromatic` carrier (`cm20_mie`, $E_g = 0.1\ {\rm eV}$, $\rho = 1.6\ {\rm g\,cm^{-3}}$) uses pure a-C
   ($E_g = 0.1\ {\rm eV}$) below $a = 20\ {\rm nm}$ and an a-C:H core inside a 20 nm a-C mantle above, evaluated with
   coated-sphere Mie (`themis_optics.mie_efficiencies`, Henke at $\lambda < 40\ {\rm nm}$) to match DustEM `Q_CM20`
   where sound and replace it above $a \gtrsim 0.5\ \mu{\rm m}$; the large grains' core H is not counted (overestimating
   their carbon mass by up to ~10 %). `aromatic_dustem` keeps DustEM `Q_CM20` as a benchmark, and `aliphatic`
   (`jones2012`, $E_g = 2.5\ {\rm eV}$, $\rho = 1.33\ {\rm g\,cm^{-3}}$) uses size-dependent Jones (2012) tables.
   Tracked-hydrogen covalent bins (`HydrogenatedCarbon`) take the H/C atom ratio $x = n_{\rm H}/n_{\rm C}$ (from the
   bin's $M_{\rm H}, M_{\rm C}$) and solve radius and bulk band gap $E_g \in [0.1, 2.5]\ {\rm eV}$ jointly including
   surface H (`state`), or evaluate directly at fixed $E_g$ (`per_gram_carbon_at_gap`).

### FUV/EUV bridges

Laboratory sol-gel Mg-silicate measurements terminate at $\lambda_{\min} \approx 0.196\ \mu{\rm m}$ (6.3 eV),
missing the FUV valence-band absorption peak that governs photoelectric heating and stochastic UV spikes. In
`material_nk`, pure Mg-silicates (`forsterite`, `enstatite`) span six wavelength regimes:

| Wavelength range [µm] | Model in `material_nk` |
|---|---|
| $\lambda > \lambda_{\max}$ | Far-IR power-law extrapolation over the last 0.5 dex (`refractive_index`) |
| $\lambda_{\min} \le \lambda \le \lambda_{\max}$ | Jäger et al. (2003) sol-gel table ($\lambda_{\min} \approx 0.196\ \mu{\rm m}$) |
| $0.15 \le \lambda < \lambda_{\min}$ | Cosine log-blend in $(n, k)$ between $m(\lambda_{\min})$ and the oxide FUV mix |
| $0.0477 \le \lambda < 0.15$ | Bruggeman `MgO + SiO2` oxide FUV peak (`_oxide_fuv_nk`, `_OXIDE_MIN_UM` = 0.0477 µm) |
| $0.0413 < \lambda < 0.0477$ | Log-linear blend in $(n, k)$ (`_log_blend_nk`) between Henke and oxide mix |
| $\lambda \le 0.0413$ ($E \ge 30\ {\rm eV}$) | Henke atomic scattering factors (`_henke_nk` via `HenkeExtension`) |

In the cosine log-blend, the weight

$$
w(\lambda) = \frac{1}{2}\!\left[1 - \cos\!\left(\pi\,\frac{\ln(\lambda_{\min}/\lambda)}{\ln(\lambda_{\min}/0.15\ \mu{\rm m})}\right)\right]
$$

runs smoothly from $w = 0$ at $\lambda_{\min}$ to $w = 1$ at 0.15 µm; mixing the wavelength-dependent oxide $k(\lambda)$
with the fixed lab endpoint $m(\lambda_{\min})$ produces the shallow dip near 0.17 µm visible in the figure below. The
oxide mix uses stoichiometric molar volumes ($V_{\rm MgO} = 40.304/3.58 = 11.258\ {\rm cm^3\,mol^{-1}}$,
$V_{\rm SiO_2} = 60.084/2.20 = 27.311\ {\rm cm^3\,mol^{-1}}$), giving $f_{\rm MgO} = 0.4519$ for forsterite and
$0.2919$ for enstatite. `_henke_nk` raises `ValueError` below `_HENKE_GUARD_EV` = 29.3 eV (where Henke $f_1/f_2$
tables carry a `-0.9999` sentinel) and is queried at $E \ge$ `_HENKE_MIN_EV` = 30 eV ($\lambda \le 0.0413\ \mu{\rm m}$).

Metallic `iron` (`Fe.dat`) spans 0.000124–285.7 µm continuously and requires no UV bridge. `iron_oxide` (`FeO.dat`,
$\lambda_{\min} = 0.20\ \mu{\rm m}$) bridges 0.0413–0.20 µm by a labelled log-linear interpolation (`_log_blend_nk`)
between Henke at 30 eV and `FeO.dat`.

```{figure} ../../_static/gsd/01-optics/fuv_bridge.png
:width: 100%
:alt: Imaginary refractive index k(lambda) across the FUV/EUV bridge and resulting stochastic ice-desorption rates at G0 = 1.

Left: imaginary refractive index $k(\lambda)$ of `forsterite`, `enstatite`, `iron`, and `iron_oxide` across
0.01–1 µm, showing the sol-gel cutoff (0.196 µm), the shallow cosine-blend dip near 0.17 µm, the `MgO + SiO2` FUV
peak (0.0477–0.15 µm), and the Henke 30 eV boundary (0.0413 µm). Right: stochastic UV spike desorption rates
$R_{\rm des}(a)$ at $G_0 = 1$ for `mg_silicate`, GEMS ($f_{\rm vol,Fe} = 0.10$), and `iron` compared against the
Rayleigh `silicate` fallback.
```

(gsd-mie-emt)=
## Mie, small-particle expansion, and effective-medium optics

Throughout `pycalima.gsd.optics` and `material_optics`, the complex refractive index uses the passive convention
$m = n - i k$ ($n, k \ge 0$), so $\varepsilon = m^2$ satisfies $\operatorname{Im}\varepsilon \le 0$. For a spherical
grain of radius $a$ and bulk density $\rho$, `nk_per_gram(nk_fn, rho)` converts single-grain efficiencies into
per-gram cross sections $[{\rm cm^2\,g^{-1}}]$:

$$
\hat{\kappa}_q(a, \lambda) = \frac{3}{4 \rho a}\,Q_q(a, \lambda), \qquad q \in \{{\rm abs}, {\rm sca}, {\rm rp}\},
$$

$$
Q_{\rm rp} = Q_{\rm abs} + (1 - g)\,Q_{\rm sca}.
$$

### Small-particle expansion and Mie solver

With size parameter $x = 2\pi a / \lambda$, `_q_from_nk` splits evaluation at $|m| x <$ `SMALL_MX` = 0.1:

- **Small-particle regime ($|m| x < 0.1$):** absorption is computed with `material_optics.qabs_small`, implementing
  Bohren & Huffman (1983, Eq. 5.8) to $O(x^4)$:

  $$
  Q_{\rm abs}(m, x) = 4 x \operatorname{Im}\!\left[-r \left(1 + \frac{x^2}{15}\,r\,\frac{m^4 + 27 m^2 + 38}{2 m^2 + 3}\right)\right], \qquad r = \frac{m^2 - 1}{m^2 + 2}.
  $$

  The minus sign in $-r$ follows the $m = n - i k$ convention so that passive absorption gives $\operatorname{Im}(-r) > 0$.
  Retaining the $O(x^3)$ magnetic-dipole eddy-current term is essential for metallic Fe ($|m| \gg 1$) across the
  infrared and avoids catastrophic $Q_{\rm ext} - Q_{\rm sca}$ cancellation in transparent dielectrics. Scattering uses
  the Rayleigh limit $Q_{\rm sca} = \tfrac{8}{3} x^4 |r|^2$ with isotropic $g = 0$ ($Q_{\rm rp} = Q_{\rm abs} + Q_{\rm sca}$).
- **Mie regime ($|m| x \ge 0.1$):** `miepython.efficiencies(m, 2 * a * 1e4, lam)` (taking grain diameter in µm) returns
  the 4-tuple `(qext, qsca, qback, g)`, from which $Q_{\rm abs} = \max(Q_{\rm ext} - Q_{\rm sca}, 0)$ and
  $Q_{\rm rp} = Q_{\rm abs} + (1 - g) Q_{\rm sca}$.

### Effective-medium theories: Bruggeman and Maxwell–Garnett GEMS

Two effective-medium mixing rules operate on complex dielectric functions $\varepsilon = m^2$, returning branch-safe
$m = |\operatorname{Re}\sqrt{\varepsilon}| - i |\operatorname{Im}\sqrt{\varepsilon}|$ via `_eps_to_nk`:

- **Bruggeman symmetric EMT** (`bruggeman_eps(eps1, eps2, f1)`), used for `mg_silicate` ($f_1 = 0.74$ enstatite,
  $1 - f_1 = 0.26$ forsterite) and the FUV `MgO + SiO2` oxide mix, solves

  $$
  f_1\,\frac{\varepsilon_1 - \varepsilon}{\varepsilon_1 + 2\varepsilon} + (1 - f_1)\,\frac{\varepsilon_2 - \varepsilon}{\varepsilon_2 + 2\varepsilon} = 0,
  $$

  analytically via $r_{1,2} = \tfrac{1}{4}(B \pm \sqrt{B^2 + 8\varepsilon_1\varepsilon_2})$ with
  $B = (3 f_1 - 1)\varepsilon_1 + (3 f_2 - 1)\varepsilon_2$. The passive-medium root ($\operatorname{Im}\varepsilon \le 0$)
  is selected using a tolerance scaled to $10^{-13} \max(|\varepsilon_1|, |\varepsilon_2|, 1)$ so metal-like
  $|\varepsilon| \gg 1$ is not flipped by rounding: in the lossless tie-break ($|\operatorname{Im} r_1| \le {\rm tol}$)
  it picks the root with the larger real part, and if both roots are strictly passive it picks the one closer to
  $f_1\varepsilon_1 + f_2\varepsilon_2$.
- **Maxwell–Garnett EMT for GEMS** (`maxwell_garnett_eps(eps_host, eps_incl, f_incl)`, `gems_nk`, `gems_per_gram`)
  models isolated metallic ${\rm Fe^0}$ nanoinclusions of volume fraction $f_{\rm vol,Fe}$ (typical GEMS $\le 0.15$,
  default 0.10) embedded in a pure Mg-silicate host (`enstatite`, `forsterite`, or `mg_silicate`):

  $$
  \varepsilon_{\rm eff} = \varepsilon_h\,\frac{\varepsilon_i + 2\varepsilon_h + 2 f_{\rm vol,Fe} (\varepsilon_i - \varepsilon_h)}{\varepsilon_i + 2\varepsilon_h - f_{\rm vol,Fe} (\varepsilon_i - \varepsilon_h)}, \qquad \rho_{\rm GEMS} = (1 - f_{\rm vol,Fe})\rho_h + f_{\rm vol,Fe}\,\rho_{\rm Fe}.
  $$

```{figure} ../../_static/gsd/01-optics/kappa_abs.png
:width: 100%
:alt: Per-gram absorption opacity from 0.01 to 1000 um and IR zoom highlighting metallic Fe magnetic-dipole absorption and GEMS.

Left: per-gram absorption opacity $\hat{\kappa}_{\rm abs}(\lambda)$ at $a = 0.1\ \mu{\rm m}$ for `silicate` (DL84
`suvSil`), `forsterite`, `enstatite`, Maxwell–Garnett GEMS ($f_{\rm vol,Fe} = 0.05, 0.15$), metallic `iron`, and
`iron_oxide`. Right: IR zoom (5–1000 µm) comparing full Bohren & Huffman $O(x^4)$ magnetic-dipole + Mie `iron` against
electric-dipole-only absorption (which underpredicts far-IR metallic Fe emission by orders of magnitude).
```

**Approximations in GEMS and metallic Fe optics:**

- `gems_nk` uses bulk Palik `Fe.dat` for the ${\rm Fe^0}$ inclusions, which somewhat overstates far-IR absorption
  relative to nm-scale Fe inclusions with surface electron-scattering damping (labelled).
- In `_q_from_nk`, the $O(x^4)$ magnetic-dipole term for GEMS is evaluated on the uniform effective sphere rather than
  summed over individual sub-nm Fe inclusions (labelled).
- All Mie and small-particle cross sections assume homogeneous spheres (except THEMIS CM20 large grains, which use
  coated-sphere Mie).

(gsd-pseudobins)=
## Bin-averaged optics

A GSD bin's mass-weighted per-gram opacity depends on its in-bin state through the normalised mean mass
$s = (r - 1)/(\eta - 1) \in [0, 1]$, where $r = M / (N m_L)$ and $\eta = m_R / m_L$ ($s = 0$ places all grains at the
lower edge $a_L$, $s = 1$ at the upper edge $a_R$):

$$
\kappa(s) = \frac{\int_1^{\eta^{1/3}} \hat{\kappa}(u)\,u^{p(s)}\,du}{\int_1^{\eta^{1/3}} u^{p(s)}\,du}, \qquad u = \frac{a}{a_L}, \quad p(s) = 3\beta(s) + 5.
$$

`profile_weights` evaluates this integral exactly for piecewise-linear $\hat{\kappa}(u)$ on `n_nodes` uniform
intervals under the two-moment power-law reconstruction (PL2M; spikes at $u = r^{1/3}$ beyond the slope cap). For
closure-independent per-cell reconstruction (supporting PL2M, edge-adjusted EA, and edge-adjusted-front EAF closures),
`NodeTable` and `node_average` store $\hat{\kappa}(u)$ on an adaptive geometric or uniform node layout per bin.

For RAMSES radiative transfer and cell precooling (`PseudoBinOptics`), each GSD bin is represented by $n = 5$
Chebyshev pseudo-bins (`pseudo_states(5)`), which cluster nodes near the steep bin edges $s = 0$ and $s = 1$:

$$
s_j = \frac{1 - \cos\!\left(\frac{\pi j}{n - 1}\right)}{2} \in \{0,\ 0.1464,\ 0.5,\ 0.8536,\ 1\}, \qquad j = 0, \ldots, n - 1,
$$

evaluated with the PL2M profile (`pseudo_bin_tables`) and blended linearly in $s$ (`pseudo_blend`, `pseudo_lookup`).
Because photon-group averaging, stellar-spectrum weighting, and pseudo-bin blending are all linear in $\kappa$, the
bookkeeping is exact; ignoring EA fronts keeps A0 RT group totals within 4–6 % of exact EA averages. For contiguous
covalent `a-C(:H)` bins (`gap_bins`), `PseudoBinOptics` adds a second linear axis over `GAP_NODES = np.linspace(0.1, 2.5, 49)`
eV (matching `hydrogen.BinHydrogen`).

From a single per-gram evaluation on the concatenated group, background, and IR wavelength grids, `PseudoBinOptics`
precomputes per bin and pseudo-bin:

- **RT photon-group absorption** (`group`) averaged over blackbody in-group photon spectra on
  `rt_group_charging.TS_GRID`, matched per cell to each group's mean energy `egy` (`_shape`), together with the
  in-group share of 6.8–13.6 eV photons (`uv_share`, `hydrogen.UV_RANGE_EV`);
- **UV background absorption** (`bg_power`, `bg_uv`) for the Mathis (1983) radiation field over 1–13.6 eV
  normalised to $G_0 = 1$ Habing in 6–13.6 eV;
- **Planck-mean absorption** $\kappa_P(T)$ (`planck`) on 48 log-spaced temperatures `planck_t` $\in [5, 3000]\ {\rm K}$,
  integrated over `lam_ir` = 0.1–3000 µm (160 log-spaced points).

(gsd-tdust-extinction)=
## Dust temperature and extinction

### Equilibrium dust temperature and CMB floor

`PseudoBinOptics.dust_temperature` solves the per-gram steady-state power balance for each bin:

$$
4 \sigma T_d^4 \kappa_P(T_d) = P_{\rm abs} + P_{\rm CMB}(T_{\rm CMB}) + H(T_d),
$$

where $P_{\rm abs}$ is the sum of RT-group and UV-background absorbed power (`absorption`), and $H(T_d)$ is optional
collisional and electron-exchange heating. By Kirchhoff's law, $P_{\rm CMB}(T_{\rm CMB})$ equals the grain's own
emission $4\sigma T^4 \kappa_P(T)$ evaluated at $T_{\rm CMB}$ (`cmb_power`, `cmb_absorption`): it is interpolated
log-linearly between `planck_t` nodes, held constant above 3000 K, and extended below 5 K ($z < 0.83$) as the lowest
segment's power law $T^{4+\beta}$—where $\beta$ is the log-slope of $\kappa_P(T)$ between the first two `planck_t`
nodes—so $P_{\rm CMB}(z)$ is continuous at 5 K. Without $H(T_d)$, $T_d$ is obtained by direct log-linear inversion of
$4\sigma T^4\kappa_P(T)$; with $H(T_d)$, `_balance_temperature` brackets the sign change on `planck_t` and converges
via the Illinois method in $\ln T$ to $|\Delta \ln T| \le 10^{-13}$ (up to `TD_MAXIT` = 100 iterations; monotonicity
holds where $H(T_d)$ does not grow with $T_d$, as for collisional heating). Both branches clamp $T_d$ to 5–3000 K.

```{figure} ../../_static/gsd/01-optics/dust_temperatures.png
:width: 100%
:alt: Equilibrium dust temperatures versus grain radius in CNM (G0 = 1) and PDR (G0 = 100) environments.

Equilibrium dust temperature $T_d(a)$ in a CNM ($G_0 = 1$, left) and PDR ($G_0 = 100$, right) for `silicate`,
`forsterite`, `enstatite`, GEMS ($f_{\rm vol,Fe} = 0.10$), metallic `iron`, and `iron_oxide`. Small metallic iron
grains run much hotter than silicates because their far-IR magnetic-dipole absorption scales as $Q_{\rm abs} \propto x^3$
($\hat{\kappa}_{\rm abs} \propto a^2$), suppressing IR cooling relative to UV absorption; `iron_oxide` and GEMS sit
moderately above pure Mg-silicates.
```

### Extinction diagnostics and single-grain `qabs_callable`

`extinction(grid, N, M, tables)` computes the volume extinction coefficient
$\alpha_{\rm ext}(\lambda) = \sum_i M_i C_{{\rm ext}, i}(\lambda; s_i)$ $[{\rm cm^{-1}}]$ directly from the pseudo-bin
tables handed to RAMSES, and `extinction_curve` derives $A_\lambda / A_V$ and $R_V = A_V / (A_B - A_V)$ by log-log
interpolation at 0.55 and 0.44 µm. For stochastic heating spikes (`spikes.SpikeYieldTable`) and photodesorption
(`ice`), `qabs_callable(material, f_vol_fe=0.0)` exposes a broadcasting single-grain $Q_{\rm abs}(a_{\rm cm}, E_{\rm eV})$
callable backed by `material_nk`, `gems_nk`, or `mie_per_gram` (note that `qabs_callable` raises `ValueError` for
`themis_ac`).

```{figure} ../../_static/gsd/01-optics/extinction_benchmark.png
:width: 100%
:alt: UV-optical extinction curve benchmark and IR silicate 9.7 and 18 um features compared to Hensley & Draine (2023).

Left: UV–optical extinction curve $A_\lambda / A_V$ against inverse wavelength for illustrative MRN-like mixtures
(70 % `suvSil` + 30 % graphite, 70 % pure ${\rm MgSiO_3}$ + 30 % graphite, and 60 % GEMS + 10 % nano-Fe + 30 %
graphite by mass; not fits) compared with Hensley & Draine (2023). Right: IR 9.7 and 18 µm silicate features and
mid-IR continuum.
```

(gsd-caching-export)=
## Caching and RAMSES export

### Disk cache and physics provenance

`material_optics(material, grid, groups, gap_bins=(), n_nodes=32, cache=True)` builds and pickles `PseudoBinOptics`
for the 8 materials in `CELL_OPTICS` (`ac_o_mantle` raises `ValueError`) under
`model_data/gsd_cell_tables/optics-<material>-<hash>.pkl` via atomic write (`_disk_cached`). The cache key combines
`(CELL_OPTICS_VERSION, material, grid.m_edges, grid.rho, groups, gap_bins, n_nodes, GAP_NODES)` with
`optics_physics_hash()`, a 10-hex-digit SHA-1 over the source bytes of all 12 `OPTICS_MODULES` and every bundled file
in `OPTICS_DATA` (`draine_lee_1984`, `stx3141_supp`, `henke`, `material_optics.toml`). Any edit to those modules or
bundled tables invalidates stale caches automatically; external DustEM THEMIS files, Jones (2012) $(n, k)$ tables,
the `miepython` version, and `pycalima.gsd.materials` are not hashed.

### RAMSES process-5 tables and contract guard

`pycalima.gsd.export_ramses` writes the per-chain tables consumed by RAMSES-CALIMA process 5:

- `gsd_charging_Chain_NN_Rjj.dat`: area-node WDB06rt (Weingartner, Draine & Barr 2006 radiative-transfer) charging
  tables at `radii_per_bin` (default 3) geometric radii per bin, sharing interior edges;
- `gsd_optics_DustBin_MM_Pk.txt`: per-gram $(C_{\rm abs}, C_{\rm sca}, C_{\rm rp})$ for each bin's $n = 5$ pseudo-bins
  on `RAMSES_LAMBDA_UM` (241 log-spaced wavelengths from $10^{-3}$ to $10^3\ \mu{\rm m}$), with Mathis-ISRF averages;
- `gsd_tdust_Chain_NN.dat`: per-bin, per-pseudo-bin $\kappa_P(T)$ on the 48 `planck_t` nodes plus $G_0 = 1$ `bg_power`
  and `bg_uv`;
- `VERSION_gsd_p5.txt`: provenance string, commit, photon groups, chains, and radii.

Every optics and $T_d$ table embeds `#@` contract lines (`CONTRACT_VERSION` = 1: `gsd_contract`, `material`, `rho`,
`a_edges`, plus `npseudo` or `pseudo`/`s_k`, read back by `read_contract`). RAMSES `gsd_optics_init` verifies these
against the run layout and aborts on any mismatch. Because Fortran `gsd_optics_init` currently accepts only
`RAMSES_CONTRACT_MATERIALS = ("graphite", "silicate")`, `export_optics` and `export_tdust` raise `ValueError` for other
materials unless `allow_unsupported_material=True` is passed directly to them (the top-level `export()` helper and CLI
do not yet forward this flag).

### What is modelled and what is approximated

- **Equilibrium vs. stochastic temperatures:** `PseudoBinOptics.dust_temperature` computes equilibrium $T_d$ for every
  size (as RAMSES does); stochastic temperature spikes of small grains are not tracked inside `PseudoBinOptics` and
  instead query `qabs_callable` in the spike and ice modules.
- **Pseudo-bin fronts:** RT pseudo-bins use the PL2M profile and neglect EA fronts (within 4–6 % of exact EA group
  totals); exact closure-specific averages are available via `kappa_direct` or `node_average`.
- **UV/X-ray bridges and proxies:** `iron_oxide` uses a log-linear FUV bridge (0.0413–0.20 µm), `_silicate_per_gram`
  extrapolates below $10^{-3}\ \mu{\rm m}$ without X-ray extension, GEMS uses bulk Palik `Fe.dat` with a uniform-sphere
  magnetic-dipole term, and all cross-material substitutes are explicitly flagged in `GrainMaterial.proxies`.
## Related GSD pages

- {ref}`gsd-physics` — operator-split architecture (`precool` -> `update`) and RAMSES bin-layout convergence.
- {ref}`gsd-gems-and-oxygen` — charge-balanced GEMS stoichiometry and Fe$^0$ volume fraction $f_{\rm vol,Fe}$ feeding `gems_nk` / `gems_per_gram`.
- {ref}`gsd-ac-hydrogenation-processing` — `a-C(:H)` hydrogenation and equilibrium band gap $E_g$ driving `GAP_NODES` optics.
- {ref}`gsd-thermal-spikes` — single-photon thermal-spike tables consuming `optics.qabs_callable`.
- {ref}`gsd-charge-balance` — grain charging and collisional heating terms entering the $T_d$ energy balance.
