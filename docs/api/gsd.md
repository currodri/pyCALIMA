(api-gsd)=
# `pycalima.gsd` — discretised grain size distributions

A standalone solver for the full grain size distribution of several
compositions, under growth and sublimation (signed, size-dependent
$\dot a$), nucleation, coagulation and shattering, coupled to the gas. The
design and the literature behind it are in
{doc}`/development/gsd_solver_review`.

The state is the number $N_i$ and mass $M_i$ per bin of a fixed grid
geometric in grain mass, or graded: geometric within each segment, with a
mass ratio per bin (`MassGrid.graded`, `MassGrid.etas`). Inside a bin the
distribution is rebuilt from $(N_i, M_i)$ by a closure (see
{ref}`Methods <gsd-methods>`); by default the edge-aware EA, which is the power law
$dN/dm \propto m^\beta$ with $\beta$ fixed by $M_i/N_i$ (`pl2m`) except in front
bins (which continue their neighbour's exponent up to a cut-off inside the bin)
and isolated bins. Growth and sublimation move grains along characteristics and
remap the profiles analytically onto the grid (`remap`): number is exact and
there is no CFL limit. Nucleation is injected along the characteristic from the
critical size.

The size-space velocity is tabulated and the characteristics are integrated
exactly for a velocity linear between table points (`_kernels.advance`), so
there are no time steps and equilibrium radii (roots of $\dot a$) are
approached but never crossed. The hot loops are compiled with numba when it
is installed.

`exchange` couples populations of one material (a
`sublimation_kinetics` model, any dataset) to the gas: recondensation,
sublimation with the Kelvin term and steady-state nucleation, implicit in
the gas density (backward Euler on the key species, solved for the
end-of-step density), so steps of any length are stable and every key
element is conserved to round-off. While nucleation is active the step is
halved until the gas density changes by less than 0.5% per sub-step;
otherwise one exchange step on 136 bins takes ~1.5 ms. New grains are
injected past the nucleation barrier (the Zeldovich width above n*).
Verified against Wagner's (LSW) self-similar ripening and against Nozawa &
Kozasa (2013) dust formation in expanding gas (within ~1-4% in
$a_{\rm ave}$; see the review, s. 7.6).

`sputtering` erodes grains in hot gas along $\dot a(a) < 0$ through the same
remap: the yield of `dust_sputtering` (the CALIMA tables) averaged over each
ion's Maxwellian, with the Bocchio et al. (2016) size correction that spares
nm grains, and all mass lost from the grains returned to the gas.

`coagulation` collides grains of one population: each bin's profile is
represented by two nodes (its number halves) that reproduce $N$ and $M$
exactly, node pairs deposit their products in the bin containing
$m_1 + m_2$, and the mass transfers are integrated with MPRK22 (mass
conserved to round-off and positive for any step; number Patankar-implicit,
with grains that stay in their bin left out of its gains and losses, as for
the mass), with adaptive sub-steps from the first/second-order stage
difference. Second order: on Marchand et al. (2021) Fig. 1 the default
`errmax` = 1e-3 matches an explicit RK4 reference to 1e-5 dex in the
mass-weighted $\langle\log a\rangle$.
Verified against the constant, additive (Golovin) and multiplicative
Smoluchowski solutions; ~2 ms per sub-step on 150 bins. Different
materials do not coagulate with each other.

`collisions` is the general operator behind coagulation and shattering:
a model returns, per node pair and outcome channel, a rate coefficient and
the products of each grain (a remnant, deposited spread over its parent
node's width, and fragments $dN/da\propto a^{-\alpha_f}$ integrated exactly
over the bins with difference arrays, so a pair costs $O(1)$). Fragments
below the grid go to a collector (kept in the smallest bin, HY09, or
removed, HK13); an optional constant source feeds the step. Large problems
run on up to 4 threads.

`velocities` gives continuous relative velocities for collisions: for
every node pair the rms random speed from Brownian motion and the full
Ormel & Cuzzi (2007) turbulence (`grain_motion.ormel_cuzzi_dv`),
plus an optional systematic drift between sizes (e.g. radiation pressure),
with the skewed-Maxwellian speed distribution of Guillet et al. (2020).
Shattering is split into equal-flux channels above $v_{\rm shat}$ at their
flux-quantile speeds and sticking takes the flux below $v_{\rm coag}$, so
both thresholds are smooth in grain size and gas state (the HK13 step and
the HY09 four directions remain available for their benchmarks).
Its building blocks are in `grain_motion`, as matrices over grain pairs:
thermal and sound speeds, the Jeans length, Epstein stopping times, the
Brownian mean and rms relative speeds, Ormel & Cuzzi (2007), ambipolar drift,
the Coulomb factor of point charges, the rolling energy of aggregates, and the
mean speed of the collisions below a sticking limit (Guillet et al. 2020,
Eq. 18 and App. C).

`shattering` provides the physics: HY09 Table 2 materials, the KT10 and
JTH96 ejecta laws in the form of Hirashita & Kobayashi (2013), fragments up
to $(0.0204 f)^{1/3} a$, HY09's four velocity directions and the Chokshi
sticking threshold (HY09 eq. 8). Velocity laws should be continuous: a node
sitting on a jump makes the step control chatter. Verified against the
Dohnanyi/Tanaka steady cascade ($a^{-3.5}$ for any fragment slope), the
HK13 worked example and their $P_1/t$ scaling
(`diagnostics/gsd/check_shattering.py`).

`charging` gives every radius its charge distribution with the RAMSES-CALIMA
group solver (WDB06 photoemission including inner shells and Auger
electrons, DS87 capture, hot-gas secondaries), on photon groups extended to
10 keV and potentials to 30 kV for AGN illumination (`AGN_GROUPS`; tables
cached on disk, keyed by the groups, the potential grid and `physics_hash`, a
hash of the charge code and its data, so a physics change rebuilds them). `PhotonGroups` converts any spectrum, and
`xray_power_law` adds the corona that the SKIRTOR SED lacks. The
`ChargeState` provides:

* $\langle Z\rangle$, $\sigma_Z$ and three Gauss-Hermite charge points,
  for the Coulomb focusing or barrier of grain-grain collisions in
  `velocities` (closed-form skewed-Maxwellian integrals with
  $\sigma_{\rm eff} = \sigma(1 - v_C^2/v^2)$; shattering on the impact speed,
  sticking on the relative speed at infinity, as Guillet et al. 2020);
* the ion-capture factor $\langle\tilde J\rangle$ over the exact $P(Z)$, which
  `exchange` applies to the ionised fraction of a key species;
* Coulomb-explosion rates: the first-passage flux into the charge at which
  $(U/a)^2/4\pi$ reaches the tensile strength (Waxman & Draine 2000;
  Tazaki, Ichikawa & Kokubo 2020), zero where ion field emission caps the
  charge first; `destroy` applies such a rate to a population.

`AreaNodeCharging` is RAMSES's grain-rate method (decided 2026-11-18): one
charge solve per bin at its area node
$a^* = \int a^3\,dN / \int a^2\,dN$ (`closures.area_node`). The node's table
is blended in $\ln a$ from tables at a few radii per bin (`blend_table`), and
the bin's area-like rates are $w\,g(a^*)$ with
$w = \int a^2\,dN / a^{*2}$. This is exact for rates proportional to $a^2$
and $a^3$.

`cell` is the per-cell operator, the two calls RAMSES-CALIMA makes per
cooling substep. `precool` mirrors `compute_dust_precool` and gives the
charges at the area nodes, the photoelectric heating, the recombination
cooling and the grain area. `update` mirrors `compute_dust_update` and
advances the dust in this order: collisions, then the Coulomb explosion,
then sputtering, then the exchange with the gas.
Carbon's molecular bins (`Composition.molecular_bins`, N$_{\rm C}$ up to 400)
skip the grain explosion and accretion. A molecule's charge and fission
follow pahchem's routing in the PAH operator, and molecular growth is off.
The exchange's growth law and its options are described in
{ref}`The growth law of the cell <gsd-growth-law>`.

`sinks` removes grains at a size-dependent rate $k(a)$ without moving them
along the size axis. Held fixed over a step, the exact solution is
$dN/da\,e^{-k\,\Delta t}$, so each bin keeps $\int e^{-k\Delta t}\,dN$ and
$\int m\,e^{-k\Delta t}\,dN$ over its reconstruction. N and M decay at their
own rates (the per-moment rule of 2026-11-17), and the survivors stay
realisable. `deposit_power_law` places an $a^{-\alpha}$ fragment spectrum
exactly. The cell's Coulomb explosion uses both. Its rate between the area
nodes is taken log-linear in $a$ (labelled).

`optics.PseudoBinOptics` holds a bin's RT optics as 5 PL2M pseudo-bins
(the Chebyshev in-bin states $s_k$), blended linearly in the cell's $s$, as
RAMSES's cool step does (decided 2026-11-18). From them it gives the group
absorption, the absorbed power and UV photons, the Planck means and the
equilibrium dust temperature per bin. The covalent a-C(:H) bins also carry a
band-gap axis. `hydrogen.equilibrium_gap` finds their steady band gap from
the UV loss and H addition, and `material_optics` builds the tables of a GSD
material, cached under a hash of their code and data.

`pairs` is carbon's pair rule (decided 2026-11-23). Molecules (N$_{\rm C}$ up
to 400) have no outcome with each other. With a larger particle, by impact
speed, they stick below 4 km/s, rebound between, and are destroyed above
7 km/s, their carbon going to the gas (labelled). Grain-grain pairs are
unchanged. `GrainCollisions(pair_rule=...)` applies it. `release` gives the
sticking factor $S_{\rm eff} = 1/(1 + R_{\rm abs}(P_{\rm th} + Y_{\rm pd})
t_{\rm bury})$ on every host. $P_{\rm th}$ is the single-photon thermal
release, which matters only on ~1 nm hosts. $Y_{\rm pd}$ is a labelled
calibrated photodesorption yield, default 0.

`drift` moves a bin's number and mass at their own velocities,
$w^N = \int w\,dN/N$ and $w^M = \int w\,m\,dN/M$, over the bin's PL2M
profile, after Diallo et al. (2026) for cosmic-ray momentum bins (the rule of
2026-11-17). Inside a bin the drift $w(a)$ follows a law through its values at
fixed sizes (`law_radii`, `LAWS`): piecewise linear in $a$ through the bin's
edges and geometric centre, one quadratic through the same, or one cubic
through the edges and the geometric thirds (the default, `DEFAULT_LAW`). All are exact for $w \propto a$
and hold a direction change or a maximum inside the bin; the drift CFL is on
the law's own maximum (`law_max_abs`). `tva_step` mirrors one direction of RAMSES's TVA step. Its face states
are $N$ and $M$ with limited slopes, scaled together so both stay inside the
bin, and each grain crosses a face at its own velocity with a MUSCL-Hancock
predictor. Under the drift CFL ($c\,\max|w| \le 1/2$) every cell then
stays realisable, with $N$ and $M$ conserved exactly. `tva_fluxes` gives the
face fluxes, for an AMR level's refluxing, and `prolong` and `restrict` are
the level operations (children at their parent's in-bin state).
`beta_tables` gives the tables of $\beta$ that RAMSES interpolates, in the log
mean mass $q = \ln(\bar m/m_L)/\ln\eta$ (in the linear in-bin state the lower
half of a wide bin fell inside the table's first interval).
`tva_step_velocities` takes one velocity per moment and cell, for
comparisons; it can leave the bin.

`pah_kernels` holds the per-anchor kernels of the PAH lean operator. The
molecular bins are in equilibrium per cell, and each is represented by compact
anchor molecules (no quartet H). The kernels read pahchem's joint
$(Z, N_{\rm H})$ chain read-only (`Population.joint_networks`,
`joint_state_observables`) on basis environments: each a difference from a
regulariser, with every charge of the ladder live. Per anchor they give:
- the processes merged into their $(\Delta Z, \Delta N_{\rm H})$ jumps;
- the observables per state: photoelectric heating of the gas, the PAH's own
  heating (its IR power, with the deposits pahchem puts on the charge that emits
  them, `Population.joint_deposit_powers`), recombination cooling, absorbed
  power, carbon loss split into erosion and catastrophic loss, H$_2$, H uptake,
  and the free electrons, with the $\Delta Z = +2, +3$ steps counted;
- linear photon kernels per RT group and in-group slope, per unit group photon
  flux;
- collision columns per unit $n_e$, $n({\rm H\,I})$ and ion density, on
  $\log T$.

`AnchorKernels` folds them with a cell's group fluxes and gas into a network
and solves its steady state. The multiphoton processes are linearised through
pahchem's lowest table node. The groups below 1 eV, pahchem's lowest photon
energy, have no kernels; those reaching the C K edge (the top standard group)
are built since pahchem PR #40. The kernels store their pahchem `Params`.

`materials` holds one record per grain material (bulk density, optics set,
shattering constants, sputtering, sublimation and charging inputs, with
sources), so every operator reads the same density; constants borrowed from
another material are listed as proxies, and unknown names raise. `carbon`
lays out the carbon carriers on one graded grid in carbon mass: a few bins
for the PAH range (N_C 20-400 by default), the grains above, and the bins
that also carry the a-C:H population. Its `CARRIERS` give the optics of the
aromatic (THEMIS CM20) and aliphatic (Jones 2012 a-C:H) populations per gram
of carbon, each grain carrying its band gap's H at its own density; see
{doc}`/physics/microphysics/carbon-optics`. With a tracked hydrogen mass (rung M1),
`HydrogenatedCarbon` gives the optics of the covalent bins at any band gap,
`bin_h_per_c` and `bin_h_limits` map a bin's M_H/M_C to it, and `hydrogen`
evolves that H/C under the laboratory UV-loss and H-addition laws with the exact
step RAMSES would take; see {doc}`/physics/microphysics/grain-hydrogen`.

`GrainCollisions(table_ppd=...)` tabulates the collision rates per
environment on a log-radius grid (linear on triangles split along the
diagonal, where Ormel & Cuzzi's velocity has a cusp) and interpolates
them, which matters once the rates are averaged over charge points.

(gsd-growth-law)=
## The growth law of the cell

The exchange of `cell.update` (accretion and sublimation) takes its law from
`Options.growth`, an `exchange.GrowthOptions`. Every choice is a run-time
parameter with the default decided on 2026-11-28, so that runs can
marginalise over the accretion modelling:

| option | default | choices |
|---|---|---|
| `law` | `'reactants'` | `'reactants'`: poptrans's law (below); `'lebourlot12'`: RAMSES's classic law, $S(T) = 1/(1 + 10^{-4} T^{1.5})$ (Le Bourlot et al. 2012, an H-atom law) $\times$ the ice factor, the element totals, RAMSES's flux rule for the key, the cap; `'gd89'`: the earlier mirror law (`Population`, GD89 condensation with $\alpha = 0.1$), for parity |
| `sticking` | `'esmerian26'` | the low-$T_d$ sticking of `'reactants'`: Esmerian et al. (2026) Table 2 per element (`materials.esmerian26_sticking`; molecular dynamics on amorphous carbon, applied to every material; Mg takes Si's fit and every ion stage its neutral atom's, both assumptions); `'unity'`; `'constant'` (`alpha`, e.g. 0.3); `'lebourlot12'` |
| `alpha` | 0.3 | the constant of `sticking='constant'` |
| `ice` | the law's own | `'bare'` (default of `'reactants'`): growth on the ice-free surface only, $s_{\rm ice} = f_{\rm bare}$ ($s_{\rm ice,0} = 0$); `'lebourlot12'` (default of `'lebourlot12'`): RAMSES's $S_{\rm ice} = 0.1 + 0.9 f_{\rm bare}$ in $[0.1, 1]$; `'none'` (default of `'gd89'`) |
| `co` | `'auto'` | carbon in CO does not grow grains: `'auto'` uses the cell's $n_{\rm CO}$ (`CellInputs.n_CO`, RAMSES with `-DCO`; its C and O are excluded) if given, else `'dubois'`: no gas carbon above $n_{\rm H}$ = `co_density` = $10^3$ cm$^{-3}$ (Dubois et al. 2024, Sect. 3.4); `'cell'`; `'none'` |
| `cap` | $10^{-7}$ s$^{-1}$ | `'lebourlot12'` only: RAMSES's `max_accretion_rate` on $\dot M/M$, i.e. $\dot a \le$ cap $a/3$; `None` switches it off |

**`'reactants'`.** Per grain, $\dot a(a) = n_k G_k(a) - E(a)$ with

$$G_k = \frac{V_F}{\nu_k}\,\alpha_k(T, T_d)\,s_{\rm ice}\,\bar v_k \sum_z x_{k,z} D_z(a)/4,
\qquad E = V_u J(T_d)\,e^{\min(\theta N_u^{-1/3}/T_d,\,700)} .$$

- $V_F$ is the volume of the material's formula unit (`materials.GrowthData`;
  silicate is RAMSES's O4MgSiFe), $\nu_k$ the key element's stoichiometry.
- The key $k$ is chosen per cell: the least area-weighted arrival per
  stoichiometric unit, $\arg\min_e n_e \sum_b A_b G_{e,b}$ with $A_b$ the bins'
  $\int a^2\,dN$. At RTZ's default gas fractions O4MgSiFe is Fe-limited.
- Each ion stage $z$ of the key accretes with its own Coulomb factor $D_z$ at
  the grains' charge (`Precool.focus`: precool's area-node charge state,
  $\langle\tilde J(Z, z)\rangle$ over the exact $P(Z)$); $x_{k,z}$ are the
  stage fractions of the free gas (`CellInputs.stages`).
- $\alpha_k$ is the `sticking` option up to `GrowthData.T_lo` (1000 K) and the
  vapour's evaporation coefficient from `T_hi` (1160 K for silicate, 2250 K for
  carbon), log-linear in $T_d$ between: growth and sublimation then balance at
  the vapour's saturation.
- $f_{\rm bare}$ per bin is `cell.bare_fraction`, the hook the effective ice
  model will replace. Until then it is the Hollenbach et al. (2009) Eq. 22
  coverage as RAMSES's `Hollenbach2009_icemodel` computes it,
  $\exp(-2 n_{\rm O} v_{\rm O}/(G_0 F_0 Y))$ with $F_0 Y = 3\times10^5$
  cm$^{-2}$ s$^{-1}$, no ice at $T_d \ge 100$ K, and without RAMSES's 0.1
  floor (it has no source).
- $E$ is the laboratory ('fiducial') sublimation of `GrowthData.vapour`. It is
  skipped where every bin's $T_d$ lies below `exchange.sublimation_gate`, the
  temperature at which a 1 nm grain sublimates by 1 nm in 10 Gyr: exact to that
  tolerance. `'lebourlot12'` has the same sublimation term.

`exchange.CellLaw` evaluates `'reactants'` and `'lebourlot12'` once per cell
and substep: the per-bin quantities, $G_k$ at the area nodes (log-log between
them) and $G_k$, $E$ cached on the velocity table, as RAMSES will cache them.
`exchange.chain_exchange` then advances the chain:
- the key by backward Euler in its density (conserved to round-off);
- every other element of the formula by stoichiometry. One that would go
  negative raises `StepRejected`, and `update` restores the compositions so
  the caller retries a shorter step (as RTZ halves its substep);
- each element's ion stages by their area-weighted flux share. A stage asked
  for more than it holds passes the excess to the others, as poptrans's
  `GrowthSystem.settle` does.

Everything returned to the gas goes to every element of the formula, into
the stages in their existing fractions (labelled). `UpdateResult.d_stages`
gives the per-stage changes and `UpdateResult.keys` the key elements.

`python -m pycalima.gsd.export_exchange --materials themis_ac silicate`
writes each chain's constants for RAMSES, `gsd_exchange_Chain_NN.dat` (under
1 kB each, with the pyCALIMA commit in the header): the formula, the sticking
ramp and Esmerian+26 coefficients, the vapour channels and $\theta$, the GD89
constants and the sublimation gate.

(gsd-methods)=
## Methods

Every operator (`remap`, `exchange.Population`, `sputtering.sputter`,
`collisions.bin_nodes`/`collide`, `coagulation.coagulate`, `charging.destroy`,
`optics`) takes `method=`: a name of `closures.METHODS` or a
`closures.GSDMethod(closure, eps, front_exponent, nodes, rate_nodes,
kernel_average)`; `None` means `closures.DEFAULT_METHOD`. Unknown names raise.
All methods store the same two scalars per bin and keep $N$, $M$, positivity
and $m_L \le M/N \le m_R$ exactly.

| `closure` | in-bin profile |
|---|---|
| `ea` (default) | edge-aware: a bin whose neighbour is empty (mean $dn/da$ below `eps` = 1e-6 of its own) is a front, continuing its other neighbour's exponent on a truncated support (exact for power-law segments with sharp cut-offs); a bin with both neighbours empty is a spike at its mean mass; elsewhere PL2M |
| `eaf` | as `ea` with a fixed front exponent, $dN/da \propto a^{-3.5}$ (`front_exponent`), so that its shapes depend on $s$ alone |
| `pl2m` | one power law per bin (the method before 2026-11-18) |
| `affine` | $dn/da$ linear in $a$, a triangle with partial support beyond (local) |
| `exp` | $dN/dm \propto e^{-\kappa m}$, the maximum-entropy profile (local) |

`nodes` (collisions) and `rate_nodes` (rates at nodes, `charging.destroy`) are
`median` (number halves at their mean masses) or `gauss` (2-point Gauss rule
in radius: $N$, surface and $M$ exact). `DEFAULT_METHOD` is `ea` with
`median` collision nodes and `gauss` rate nodes; `method="pl2m"` reproduces
the earlier results bit for bit. `kernel_average = n > 1` averages each node
pair's kernel and products over $n \times n$ sub-slices (sharp kernel
thresholds; costs $n^2$ kernel evaluations per pair, channel models only).
Per-moment drift velocities (`closures.moment_velocities`) always use the
local base closure, never the isolated-bin spike.

**Tables for any closure: node tables.** EA's fronts depend on the
neighbour's exponent as well as on $s$, so it cannot use $s$ tables.
`optics.node_table` stores a per-gram quantity at a few radii per bin
(uniform or geometric in $u = a/a_L$, the cheapest layout per bin whose bin
averages meet a tolerance over power laws at every in-bin state and truncated
fronts of every slope, `optics.probe_profiles`), and `optics.node_average`
integrates that piecewise-linear $k(u)$ exactly over a cell's own
reconstruction. The same table serves `ea`, `eaf`, `pl2m`, `affine` and
`exp`; for the A2 carbon grid it is about the size of the PL2M $s$ tables
(`diagnostics/gsd/check_node_tables.py`).

**EAF tables.** Each EAF component is a function of the in-bin state $s$
alone: the PL2M profile (base; `optics.profile_weights` as before), the right
front ($a^{-3.5}$ on $[a_L, a_c]$), the left front (on $[a_c, a_R]$) and the
spike. `optics.component_kappa_tables` tabulates the four per bin, and a
bin's value is $\sum_c f_c\,\kappa_c(s)$ with the fractions $f_c$ from its
neighbours' $N$ (`closures.component_fractions`, `optics.combine_components`).

Benchmarks (8 bins): growth-test mass error 14 % (PL2M) to 1.6 % (EA; 2.2 %
EAF, whose fixed front slope also puts peaks at the edges of flat profiles);
worst A0 observable 12 % to 4.4 %, at +22 % compiled cost of the growth step;
`results/gsd_overview/variants/` and `diagnostics/gsd/bench_pl2m_variants.py`.

## Performance

`diagnostics/gsd/benchmark_gsd.py` times the main workloads (wall and CPU).

* **Collision sums** run in compiled code without the GIL on Python
  threads (`collisions.run_rows`), not on numba's threading layers. Those are
  limited on Apple silicon: the pip wheels have no TBB layer, and the OpenMP
  layer needs Homebrew's keg-only `libomp`, so numba falls back to
  `workqueue`.
* **Threads:**
  * Workers are marked user-interactive (macOS QoS), so the scheduler keeps
    them on the performance cores.
  * `default_threads()` takes the performance cores less the current load
    (or `PYCALIMA_GSD_THREADS`), because oversubscribing a busy machine is
    slower than serial.
  * Threads pull row-chunks from a shared counter.
* **`GrainCollisions` with a `RelativeVelocity`** tabulates rates and impact
  speeds per environment (`table_ppd = 24` by default; the table rebuilds
  when the gas, turbulence or charge provider changes). Its pair sum is
  fused (`_shatter_rows`): table interpolation, ejecta and deposits in one
  compiled loop, with no intermediate arrays. Pairs below 1e-12 of the total
  number and mass rates are skipped (`prune`).
* **`n_speed`:** the default of 4 is converged to ~1% against 8. With
  `n_speed = 2` it costs ~3% and halves the time.

Measured on an idle M-series machine (10 performance + 4 efficiency cores):

| Workload | Wall | CPU |
|---|---|---|
| Exchange step, 136 bins | 1.9 ms | 1.9 ms |
| Collision rate evaluation, 120 bins (MRN, charges, table) | 1.1 ms | 6 ms |
| WIM shattering + sticking, 10 Myr (253 steps) | 1.1-1.3 s | 7 s |
| Coagulation, 150 bins, one collision time | 0.94 s | 1.5 s |
| Charging solve, 22 radii | 1.9 ms | 1.9 ms |

Shattering scales 5.5x from 1 to 10 threads and gains nothing on the
efficiency cores (12-14 threads). Coagulation sums are small and run best
on 3-4 threads, so `threads_for(work)` gives one thread per 15k
channel x pair evaluations.

Status: transport, gas exchange, coagulation, shattering and per-size
charging (phases 2a-2e of the plan). The AGN rim on the solver follows.

## Modules

```{eval-rst}
.. autosummary::
   :toctree: generated
   :template: autosummary/module.rst

   pycalima.gsd.grid
   pycalima.gsd.materials
   pycalima.gsd.carbon
   pycalima.gsd.hydrogen
   pycalima.gsd.closures
   pycalima.gsd.pl2m
   pycalima.gsd.remap
   pycalima.gsd.exchange
   pycalima.gsd.sputtering
   pycalima.gsd.collisions
   pycalima.gsd.coagulation
   pycalima.gsd.shattering
   pycalima.gsd.velocities
   pycalima.gsd.grain_motion
   pycalima.gsd.charging
   pycalima.gsd.isrf_table
   pycalima.gsd.cell
   pycalima.gsd.sinks
   pycalima.gsd.pairs
   pycalima.gsd.release
   pycalima.gsd.drift
   pycalima.gsd.pah_kernels
   pycalima.gsd.pah_cell
   pycalima.gsd.spikes
   pycalima.gsd.ice
   pycalima.gsd.ac_processing
   pycalima.gsd.silicate_gems
   pycalima.gsd.stellar_yields
   pycalima.gsd.optics
   pycalima.gsd._kernels
   pycalima.gsd._jit
```
