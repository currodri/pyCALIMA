(pah-photophysics-numerics)=
# Numerical methods

How the population is solved: the state bases and their caches, the charge and hydrogenation solvers, and the tables written for RAMSES.

A cell's PAH population is the product of two very different kinds of work. The microcanonical cascades, the multiphoton steady states and the collision responses are expensive, depend on the radiation-field *shape* but not on the cell, and are computed once and kept. The charge, hydrogenation and population of a cell are cheap, depend on every cell parameter, and are solved afresh each time. This page describes that split, the numerical choices on each side of it, the disk caches that make the first half reusable, and the tables built from the second half for RAMSES.

## What is precomputed and what is solved per cell

Heating by a stellar field is a single-photon process for these sizes, and every field is a fixed spectral shape multiplied by $G_0$. Each charge state of each molecule therefore has a **state basis** under each field shape (`StateBasis`, built by `build_state_basis` in `pycalima.pahchem.population`): the emission, the photoionisation (or detachment) rate and the absorbed power, all at $G_0 = 1$, so that a cell takes $G_0$ times the stored value. Hydrogen loss is not linear in $G_0$, because for small PAHs two photons inside one cooling time dominate it. The basis therefore also holds the loss rates of the intact molecule and of its dehydrogenated neighbours, from the full multiphoton steady state, on a grid of $G_0$ nodes. The loss products ({doc}`molecules-cascade`, {doc}`hydrogenation`), the collision responses ({doc}`energetic-particles`) and the line spectra ({doc}`emission`) are stored the same way.

```text
per molecule, charge and field shape  (computed once, stored on disk)
    state basis:  cascade, absorbed power, ionisation rate, emission
                  loss-rate tables on the G0 nodes (H, H2, C2H2, proton)
    responses:    collision deposits, sequential loss products, escape tables
    line spectra: rows per state, per band convention

per cell  (G0, n_H, T, n_e, zeta, ...; a few array operations)
    interpolate the loss tables to the cell's G0
    solve the charge chain         ->  charge fractions
    solve the hydrogenation chain  ->  populations N_H
    (couple the two by iteration where the physics couples them)
    sum bases, deposits and spectra with those populations
```

A cell that shares its field shape with an earlier one costs milliseconds to seconds, whatever the molecule count; a new field shape rebuilds the bases once ({numref}`tbl-num-cost`).

## The $G_0$ axis

The loss tables are tabulated on 13 nodes, $G_0 = 1, 10^{0.5}, 10, \dots, 10^6$, 0.5 dex apart (`K_H_G0_GRID`). A Draine field with old-star light is a shape of its own, because the old stars do not scale with $G_0$. Its nodes are the same ladder shifted to end at $10^5 / r$, where $r$ is its old-star light per unit $G_0$ (`g0_nodes`), so that cells with an optical interstellar field between 0.1 and $10^5$ times the solar-circle value lie on the grid.

Between nodes the tables are interpolated by a monotone cubic (PCHIP, {cite:t}`num-FritschCarlson1980`) in $(\ln G_0, \ln k)$:

$$
\ln k(G_0) = \mathcal{P}\bigl[\ln G_0;\; \ln G_{0,j},\, \ln k_j\bigr],
$$ (eq-num-pchip)

where $G_{0,j}$ are the nodes, $k_j$ the tabulated rate and $\mathcal{P}$ the PCHIP interpolant through them. It passes through every node and keeps a monotone table monotone. It replaces a straight line in $(\ln G_0, \ln k)$, which is biased high where the loss crosses over from one photon to two: the log-slope of the tables goes from 1 to about 2 over two decades, and the chord of a convex curve always lies above it.

::::{figure} ../../_static/pah_photophysics/09-numerics/g0_interpolation_error.png
:name: fig-num-g0-interp
:width: 80%
:alt: Midpoint error of the G0 interpolation of the loss tables, log-log linear against PCHIP.

Error of the $G_0$ interpolation at the midpoint of each pair of nodes, against the directly computed rate, over 160 loss tables ($\mathrm{C_{24}H_{12}}$ and $\mathrm{C_{54}H_{18}}$, charges $-1$ to $+2$, H, $\mathrm{H_2}$, $\mathrm{C_2H_2}$ and proton loss, Kurucz $40\,\mathrm{kK}$ and Draine fields). Solid: the largest error over the tables; dashed: the median. Red: log-log linear interpolation; blue: PCHIP as used. Vertical lines mark the nodes; the dotted line is 1 %.
::::

At the midpoints, the worst of the 160 tables is off by 0.92 % with PCHIP (median $8.7\times10^{-5}$), against 4.89 % with log-log linear interpolation (median $7.2\times10^{-4}$) ({numref}`fig-num-g0-interp`). The midpoint is where an interpolant between two nodes usually errs most, so these figures stand for the in-between $G_0$ values.

Outside the nodes:

- **$G_0 = 0$.** Every photon-driven rate is zero (the limit of the continuation below), and a cell with only cosmic rays or hot gas takes its rates from the collision responses alone.
- **Below the first node.** Each rate continues the log-log slope of its first interval, which is 1 where single photons dominate at $G_0 = 1$ and up to about 2 where two do. The single-photon floor that would flatten a large PAH's rate further down is not followed.
- **Above the last node.** The interpolation raises an error rather than extrapolating a multiphoton rate. For a Draine shape with old-star light, the nodes end where the old stars reach $10^5$ times the solar-circle value, and a cell beyond that raises with a message naming the limit.

## Energy grids

The multiphoton loss cascades run on an energy grid in $200\,\mathrm{cm^{-1}}$ bins up to 45 eV, which holds three 13.6 eV photons. The ceiling rises in 15 eV steps for a large molecule while the jumps clamped at the top still add more than 1 % to the loss rate, up to 150 eV; a state that absorbs harder photons without ionising starts with the same headroom above its hardest deposit. The loss rates are converged in the ceiling to round-off (moving it from 45 to 60 and 75 eV changes them by $\le 10^{-15}$) and in the bin to about 0.3 % ($200\to100\,\mathrm{cm^{-1}}$: $\le 1.9\times10^{-3}$ in $k_{\rm H}$).

Hot-gas and cosmic-ray collisions deposit up to 335 eV, and the cost of a cascade grows as the square of the number of bins. The *deposit responses* of those collisions (the "heat" responses, whose deposits are a fixed set of nodes) therefore use $400\,\mathrm{cm^{-1}}$ bins above 45 eV (`RESPONSE_DE_CM`), and only those. Against the $200\,\mathrm{cm^{-1}}$ grid this changes $k_{\rm H}$ by $\le 2.8\times10^{-3}$, the hydrogen-loss probability at 10 eV by $\le 0.6$ %, and at 20 and 40 eV by $\le 5\times10^{-4}$, and it makes each table 3 to 4 times cheaper. Every grid that a photon-only cell reads, including the stellar-photon bases, their sinks, the captures and the sequential products, stays at $200\,\mathrm{cm^{-1}}$, so a PDR cell does not feel the coarser grid. Cells with cosmic-ray or hot-gas deposits move by up to about $5\times10^{-4}$ in band fluxes and in the carbon-loss channels.

## Solvers

**Charge and hydrogenation chains.** The default (charge-averaged) chains are one-dimensional ladders in which no net flux crosses any cut between neighbouring states. The charge ladder, with up-steps of one or more charges and single down-steps, and the hydrogenation ladder are both solved by that cut balance, summed in logarithms. Nothing is subtracted, so a state holding $10^{-60}$ of the population is resolved as well as the leading one.

The joint $(Z, N_{\rm H})$ network of {doc}`hydrogenation` and the comparison model of {ref}`below <pah-photophysics-numerics-baseline>` have no such ladder, and are solved by the **Grassmann–Taksar–Heyman (GTH) elimination** ({cite:t}`num-Grassmann1985`). GTH is Gaussian elimination of the states from the last to the first, rearranged so that the diagonal is never formed: censoring state $k$ redirects every path through it,

$$
R_{ij} \;\leftarrow\; R_{ij} + \frac{R_{ik}\,R_{kj}}{s_k},
\qquad
s_k = \sum_{j<k} R_{kj},
$$ (eq-num-gth)

where $R_{ij}$ is the rate of $i \to j$ and the pivot $s_k$ is the sum of the remaining exit rates, so every operation adds positive numbers. The stationary populations follow by back-substitution. Because nothing is subtracted, the populations come out to high *relative* accuracy, not only near the peak ({cite:t}`num-OCinneide1993`). A general linear solve resolves only down to about $10^{-16}$ of the largest population and returns rounding noise below it. That matters here, since the fully dehydrogenated fraction of a large PAH can be $10^{-40}$ and carries the carbon loss. In the cells checked the rates span 38 to 79 decades, and the solution balances every state to $\le 1.2\times10^{-15}$ relative. The accuracy is relative to the rates supplied; the rates are uncertain by tens of per cent at best, so tighter tolerances would be cosmetic.

The joint network's rates link only states a few steps apart in the $N_{\rm H}$-major ordering, and `gth_banded` eliminates within that band, at a cost of $O(n\,b^2)$ for $n$ states and bandwidth $b$ instead of $O(n^3)$. Where the network is reducible (a state that no rate reaches, as when $G_0 = n_e = 0$), `closed_class_stationary` finds the strongly connected closed class, solves it alone and gives the transient states zero. It raises if there is more than one closed class, since the steady state is then not unique.

**Coupled chains.** Where the charge fractions depend on the hydrogenation and the other way round (hot ions emit protons at a rate that depends on the hydrogenation, which depends on the charge), the two are iterated to a fixed point with **Anderson acceleration** ({cite:t}`num-WalkerNi2011`). It mixes the last $m = 5$ iterates by a least-squares combination of their residuals, with no damping ($\beta = 1$). CALIMA's version works in $\ln x$, since the fractions span hundreds of decades and no mixed iterate can then turn negative; it weights the least squares by the fractions so that the states that hold molecules lead it; and it normalises each mixed row.

One safeguard is CALIMA's own: if a mixed row would move any state by more than a factor of 10 from the plain step $g(x)$, it takes the plain step and restarts its history (the extrapolation of an ill-conditioned least squares can put a whole row on a state that holds $10^{-15}$). The published safeguards are conditioning control ({cite:t}`num-WalkerNi2011`) and bounds on the mixing coefficients ({cite:t}`num-TothKelley2015`); CALIMA's guard is a simpler stand-in and is not tuned further. The iteration stops when no fraction moves by more than $10^{-18}$ absolute and $10^{-12}$ of itself, and raises after 400 iterations. In PDR, diffuse and shielded cells it needs one or two evaluations. In a dark cell at $\zeta = 10^{-16}\,\mathrm{s^{-1}}$ it needs 18 where plain iteration needs 44, and the two agree to $5\times10^{-9}$.

## Caches

The products on the left of the diagram above are stored under `Population(..., cache_dir=...)`. Without a `cache_dir`, bases are kept only in memory for the life of the process. With one, a later process, another script or another machine reads what an earlier one built.

**What is stored.** One directory holds the bases as `<key>.npz` and one sub-directory per kind of product:

- `tshares`: the temperature shares of the emission;
- `responses`, `responses_seq`: the collision deposits and their sequential products;
- `seq`: the sequential loss tables;
- `bare`, `deep_c2h2`, `deep_emit`, `superh`: the tables of the bare, deeply hydrogenated and super-hydrogenated states;
- `escape`, `cosmic_rays`, `hot`: the particle passages;
- `spectra`: the stored line-spectra rows.

The rows of the state and deposit spectra are keyed by the basis or response they come from, the temperature-share files, the frequency grid, and the band convention with its constants. Spectra computed with a fixed profile, shift or band shape are not stored, because they are a fit's trials and each is used once. A missing row is built, through the pool where there are many, and written.

**How keys are made.** Each file name is a hash of everything the product depends on:

- the inputs of the build: the molecule's modes and thresholds, the charge, the field shape, the cross-section model and the parameters that product reads. Parameters it does not read leave its key alone, so populations that differ only in such parameters share it;
- every grid: the photon and deposit energies, the $G_0$ nodes, the loss-grid ceiling and bins, the convergence tolerances;
- the **physics salt** (`physics_salt`): the version numbers of the product families that share machinery, the digests of the bundled data files the tables read (the Kurucz atlas, the Octopus anchor library and its recurrent-fluorescence levels, the carbon K-edge data), the calibrated threshold shifts and the ladder-step fits they extend on, and the old-star constants. The optional Malloci et al. spectra enter only for a cross-section model that reads them;
- the version of the product itself (`BASIS_VERSION` and its siblings), raised whenever the code that builds it changes what it holds.

The floats are hashed to about ten significant digits (and arrays to $10^{-12}$ of their largest entry), far below any change that matters and far above the last bits that different machines' maths libraries leave different. A cache built on one machine is therefore read, not rebuilt, on another with the same package data and code version: copy or share the directory. Several processes may use one directory at once.

**Atomic writes.** Every file is written under a temporary name (`*.tmp.npz` or `*.tmp.npy`, with the process id) and then renamed, so a reader never sees half a file and two processes building the same product cannot corrupt it; the last rename wins, with an identical result. A killed run leaves its `*.tmp.*` file behind, and nothing removes it; delete such files by hand.

**When a key changes.** A change to any input, to the salt or to a version gives a new name, and the product is rebuilt once and stored beside the old one. Old files are never read again and never deleted; to recover the disk, remove the directory. The salt is one value for every product: a version bump of the bases also rebuilds the hot-gas and cosmic-ray tables, and makes every stamped table warn as stale ({ref}`see the RAMSES tables <pah-photophysics-numerics-ramses>`). That is the price of a single rule.

**Memory.** A process keeps recently used results in seven memos (escape tables, responses, sequential responses, hot passages, single-event yields, rates and loss models), each bounded by its bytes at 256 MiB, with the least recently used entries leaving first (`MEMO_BYTES`). The bound is per memo, so up to 1.75 GiB in all, and again in each pool worker. A population also keeps the per-shape arrays of the four most recent Draine shapes with old-star light (`DRAINE_SHAPES_KEPT`), the window matrices of three shapes, and the chains of 64 recent cells. A shape that returns is rebuilt with identical values, from the disk cache.

## Parallelism

The number of processes defaults to `default_workers`: `$CALIMA_WORKERS` if set, otherwise the smaller of 8 and the number of cores *this process may use*. That respects a CPU-affinity mask such as `taskset`, or a batch scheduler's allocation, instead of counting every core of the machine. The ceiling of 8 is set by memory: each worker holds one cascade at a time, 1 to 3.4 GB for the deposit response of a $\mathrm{C_{24}}$ to $\mathrm{C_{216}}$ molecule. A larger machine raises it through the variable.

Basis builds run in a process pool when there is enough work. A batch runs in the calling process while it takes under about two seconds (a pool's start and its empty memos cost one to three), and the rest goes to the pool. Each worker builds and writes its result atomically, and the parent reads it from the disk cache.

For many cells, `Population.map_cells(envs, what, workers=None, start_method=None)` runs the charge matrix, the emission weights and the band fluxes of every environment in contiguous chunks on a pool, and returns one dictionary per cell. Give the population a `cache_dir` first, so that the workers read the bases instead of each building them, and order the cells by field shape so that a worker's chunk reuses its memos. With the `fork` start method the workers inherit the population and its memos. With `spawn` or `forkserver` (the default on macOS) each worker builds a fresh population from the constructor's arguments and rebuilds the memos it needs, since a population indexes its molecules by object identity and cannot be pickled. Inside a worker the bases build serially. The results equal the serial calls exactly, under either start method; the parent population's own memos do not learn the pooled cells.

## Cost

::::{table} Time for one molecule ($\mathrm{C_{24}H_{12}}$) in one cell, on a laptop, in one process
:name: tbl-num-cost

| Cell | Cold cache | Warm cache | Warm, rows not stored |
|---|---|---|---|
| PDR ($G_0 = 10^3$, Kurucz $40\,\mathrm{kK}$) | 13 s | 0.8 s | 7.4 s |
| Hot gas ($10^5\,\mathrm{K}$, `hot_gas = True`) | 136 s | 1.8 s | 88 s |
::::

The times are for the band fluxes plus the state and deposit spectra on 2801 frequency points. *Cold* means an empty cache directory and empty memos; *warm* means a new process on a filled cache directory. A later cell on a shape that is already built costs what the warm column does, and what remains is the band fluxes and the chain solves.

- **Cold cost** is dominated by the multiphoton steady states, a banded linear system of about 1800 states for each $G_0$ node and member: about two thirds of a cold PDR build in the profile. In a hot cell the deposit responses dominate, about 60 % of the cold time.
- **Warm cost** would be dominated by the line spectra, which a new process must otherwise rebuild. Stored rows cut the warm state and deposit spectra by two orders of magnitude ({numref}`fig-num-cost`) and leave the band fluxes as the floor.
- **Hot gas** (opt-in) costs about 3.6 times as much for a cold build and 5 to 10 times as much per warm cell as the same cell without it.
- **The test suite** shares one cache directory between its tests, which cuts its pahchem part to about a third of its core-hours: about 25 core-hours against about 85.
- **Other machines.** These are laptop numbers. A heavily loaded shared server can be several times slower per core (8 to 20 times has been measured, in memory-bound NumPy kernels and not in the BLAS library), so time a run on your own hardware before planning a scan.

::::{figure} ../../_static/pah_photophysics/09-numerics/cost.png
:name: fig-num-cost
:width: 100%
:alt: Warm time of the band fluxes, state spectra and deposit spectra with spectra rows stored and recomputed, and cold against warm totals.

Cost of one cell for $\mathrm{C_{24}H_{12}}$ on a laptop, one process. (a) Warm cache: time of the three per-cell products, with the spectra rows stored on disk (blue) and recomputed in every process (grey, hatched), in a PDR cell and a hot-gas cell. (b) The totals of the three, on a cold and on a warm cache, with the rows stored.
::::

(pah-photophysics-numerics-ramses)=
## The RAMSES tables

RAMSES-CALIMA reads PAH tables of the carbon-loss rate and the charge and hydrogenation state per bin. `export_pah_tables.export_v2` builds them from the population, in the format `pahchem-nd v2`, so that the grain-size bins use the same physics as everything above.

- **Bins.** A bin is a set of PAHdb molecules: the complete molecules with $N_{\rm C}$ in $[N_{\min}, N_{\max})$ at equal weight (`group_tables.nc_range_weights`), solved with the population's default (charge-averaged) chain.
- **Field.** One Draine-shape field per table, scaled by $G_0$, with no old-star light, to 13.6 eV. The cosmic-ray ultraviolet field is added at the $\zeta > 0$ nodes, at its reference molecular fraction $x(\mathrm{H_2}) = 0.5$.
- **Axes.** $\log_{10} G_0$ ($-1$ to $6$, steps of 0.5), $\log_{10} n_{\rm H}$ ($-1$ to $6$, 0.5), $\log_{10} T$ (1 to 4, 0.5), $\log_{10} x_e = n_e/n_{\rm H}$ ($-5$ to $-1$, 1) and $\log_{10}\zeta$, where the node $-99$ means $\zeta = 0$ and the others run from $-18$ to $-15$ at 0.5. A reader takes $-99$ as below the lowest finite node. The atomic hydrogen density is $n_{\rm H}$ and there are no ions.
- **Columns.** The bin's weighted mean per molecule of: $\log_{10}$ of the carbon rate (carbon atoms lost per second, divided by 2); $\log_{10}$ of the fold rate (cage-forming events that lose no carbon; floor $-100$, and none below $N_{\rm C} = 66$); the cation and anion fractions; the dehydrogenated fraction ($N_{\rm H} < N_{\rm H,0}$) and the bare fraction ($N_{\rm H} = 0$), every hydrogenation state's charge included; and the $\mathrm{H_2}$ released per PAH per second.
- **File.** A text file whose header lines (starting with `#`) name the bin and its molecules, the physics, the units and a **stamp**, `stamp=physics:<salt>,params:<hash>,code:<commit>`. They are followed by the dimension, the axis lengths and values, and one line per cell with all columns, in C order (last axis fastest). Values are written with 17 significant digits, so they round-trip exactly, and the file is written atomically. `solvers.table_io.read_pah_nd_table_v2` reads it and warns if the stamp's physics salt differs from the running code's. A stamp states what built the table; it is not a lock.

The earlier export (`pahchem-nd v1`, which runs on the comparison model, with no cosmic rays, sequential products or old-star field) is kept but warns that it is stale; its tables should not be used for new runs. RAMSES reads `v2` only once its reader is updated. The full export of all bins is a separate, long run: 63 000 cells per bin, with many more builds at the $\zeta > 0$ nodes than at $\zeta = 0$.

(pah-photophysics-numerics-baseline)=
## The comparison model

`BaselineModel` (`pycalima.pahchem.baseline`) solves one PAH family as a single $(Z, N_{\rm H})$ network by GTH, with the same rate laws and a fixed set of inputs. It is a *comparison* model, for sensitivity analyses and for checking the population, and not a production one: it has no cosmic rays, no sequential products and no old-star light. It takes the population's ladder thresholds (`LADDER_THRESHOLDS`: the electron affinity and ionisation potentials of $\mathrm{C_{24}H_{12}}$, $\mathrm{C_{54}H_{18}}$ and $\mathrm{C_{96}H_{24}}$ at $N_{\rm H,0}$), a test pins them to the population's, and it agrees with the population's carbon loss and populations within 2 % on a set of gate cells. It is not used for production tables.

## Limits

- **Old-star light at $G_0 = 0$.** Rates scale as $G_0$ times the basis, so a cell that has old-star light but $G_0 = 0$ cannot be represented. A Draine field with old stars is also one field shape per $G_0$ (the old-star light per unit $G_0$ sets the shape), so a scan over many $G_0$ values at fixed old-star light rebuilds the bases at each. Two-part bases (an ultraviolet part times $G_0$ plus an old-star part times the optical field) would remove both limits. They are not implemented: the multiphoton tables would need a two-dimensional node set, about fourteen times today's build, and would pay off only in scans of more than about fourteen $G_0$ values on the same old-star field.
- **Threshold shifts of the dehydrogenated states.** The charge-averaged chain uses the intact molecule's thresholds for every $N_{\rm H}$. `Params.fdeh_thresholds = "per_k"` gives $N_{\rm H,0}-1$, $-2$ and $-3$ their own shifted thresholds. It is opt-in. In the one cell tested against the joint chain, which carries the thresholds by construction, it moves $f(N_{\rm H,0})$ 1.5 times as far as the joint chain does, so it overshoots where the default undershoots. It is no better a stand-in for the joint chain than the default; use the joint chain where that effect matters ({doc}`hydrogenation`).
- **Hot gas is opt-in.** Between 100 and 3000 K, collisions of thermal electrons and ions change $\mathrm{C_{24}}$ loss events by $\le 1.3$ % and $\langle Z\rangle$ by $\le 3\times10^{-6}$, and cost the factors above. Where they matter, at $3\times10^4$ to $10^5\,\mathrm{K}$, the carbon-loss rate of $\mathrm{C_{54}H_{18}}$ is about 600 times that of the published ion-collision estimate, and the discrepancy is unresolved ({doc}`energetic-particles`).
- **Memory in long scans.** The bound on stored Draine shapes covers only the shapes with old-star light. The cut Draine shapes and the summed shapes of the $\zeta > 0$ cells are all kept, so an export over $G_0$ and $\zeta$ holds every one.

Other open items are collected in {doc}`open-questions`.

## Validation

- **Interpolation.** The 0.92 % maximum midpoint error of the $G_0$ interpolation over 160 loss tables ({numref}`fig-num-g0-interp`).
- **Solvers.** The charge and hydrogenation solves are compared with dense solves in 40 to 60 digits (the charge fractions to $10^{-6}$ where they exceed $10^{-10}$, the hydrogenation chain to $10^{-10}$ in $\ln f$ wherever it exceeds $10^{-300}$). The joint network's balance is $\le 1.2\times10^{-15}$ per state, and Anderson acceleration agrees with plain iteration to $5\times10^{-9}$.
- **Caches.** Two processes on one directory give identical arrays; every stored product round-trips exactly; a stored spectra row equals the one built without storage; the keys change with every constant a product reads; and the physics salt is the same with and without the optional datasets.
- **Parallelism.** `map_cells` equals the serial calls exactly under `fork` and `spawn`.
- **RAMSES tables.** A two-bin export round-trips through its reader exactly, and each cell equals a fresh population's value to $10^{-12}$, with the carbon column equal to the population's carbon rate over two.
- **Comparison model.** `BaselineModel` matches the population within 2 %.

## References

```{bibliography}
:filter: docname in docnames
:style: plain
:keyprefix: num-
:labelprefix: num-
```
