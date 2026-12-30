(physics)=
# Physics

CALIMA models the microphysics and size-distribution evolution of interstellar
dust grains and polycyclic aromatic hydrocarbons (PAHs), mirroring the Fortran
implementation coupled to RAMSES-RTZ. The physics documentation is organised
into **three pillars**:

1. **{doc}`Grain-size distribution (GSD) physics <gsd/index>`**
   (`pycalima.gsd`): the two-moment, multi-composition grain-size distribution
   framework (materials & optics, charging & electrostatic disruption,
   multi-chain growth & GEMS composition, sputtering & sublimation, grain–grain
   collisions, effective water ice & thermal spikes, and the PAH–grain seam).
2. **{doc}`PAH photophysics <pah-photophysics/index>`** (`pycalima.pahchem`):
   molecule-resolved PAH vibrational cascades, UV–X-ray photoabsorption
   (Octopus TD-DFT), photoionisation, charge balance, hydrogenation & H/H₂
   loss, carbon-skeleton destruction, energetic-particle processing, and IR
   emission.
3. **{doc}`Shared grain microphysics <microphysics/index>`**
   (`pycalima.models`): the offline microphysical models shared across CALIMA
   and RAMSES lookup-table exports (radiation fields & dust temperatures,
   WDB06 charging & photoelectric heating, THEMIS CM20 charging, `a-C(:H)`
   carbon optics, and grain hydrogen evolution).

:::{note}
Across all CALIMA physics pages, **clickable paper citations** render in blue
(linked to each page's `## References` list), equations are numbered and linked
as `Eq. (N)`, figures and tables are numbered (`Figure N`, `Table N`), and
three callout colours flag distinct information: **teal** for background
theory (`calima-extra`), **amber** for CALIMA design choices and calibrations
differing from the literature (`calima-choice`), and **crimson** for inline
open questions and missing data (`calima-open`).
:::

```{mermaid}
%%{init: {"themeVariables": {"fontSize": "17px"}, "flowchart": {"nodeSpacing": 38, "rankSpacing": 50}}}%%
flowchart TB
    micro["Shared grain microphysics<br/>(optics, charging, T_d, radiation, a-C(:H))"]
    pah["PAH photophysics<br/>(vibrational cascade, Z, N_H, IR, loss rates)"]
    gsd["Two-moment GSD evolution<br/>(multi-chain N_i, M_i, collisions, growth, ice)"]
    ramses["RAMSES-CALIMA tables & cell operators<br/>(calima-export / NGSD=1)"]
    micro --> gsd
    pah <-->|"PAH–grain seam<br/>(AnchorKernels, PairRule)"| gsd
    gsd --> ramses
    pah --> ramses
```

## Reading map

:::{table} Overview of the three CALIMA physics pillars.
:name: tbl-phys-pillars

| Pillar | Package | Scope | Entry page |
|---|---|---|---|
| **Grain-size distribution (GSD)** | `pycalima.gsd` | Two-moment $(N_i, M_i)$ multi-chain evolution: optics, charging/disruption, growth/GEMS, sputtering/sublimation, collisions, ice/thermal spikes, PAH seam | {doc}`gsd/index` |
| **PAH photophysics** | `pycalima.pahchem` | Molecule-resolved vibrational cascade, TD-DFT UV–X-ray absorption, photoionisation, charge & hydrogenation balance, destruction, CR/hot gas, IR emission | {doc}`pah-photophysics/index` |
| **Shared grain microphysics** | `pycalima.models` | Offline radiation fields & $T_d$, WDB06 charging & PEH, THEMIS CM20 charging, `a-C(:H)` carbon optics, tracked grain hydrogen | {doc}`microphysics/index` |

:::

See {doc}`/cli/calima-export` for the lookup-table export stages that connect
these physics modules to RAMSES-CALIMA, and {doc}`/guide/solvers` for the
time-integration interfaces.

```{toctree}
:maxdepth: 2

gsd/index
pah-photophysics/index
microphysics/index
```
