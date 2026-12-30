(physics-microphysics)=
# Shared grain microphysics (`pycalima.models`)

This section documents the foundational, single-grain microphysical models in
`pycalima.models` that underpin both the {doc}`two-moment GSD framework </physics/gsd/index>`
and the offline lookup tables exported by {doc}`/cli/calima-export` for
RAMSES-CALIMA.

:::{note}
Across all microphysics pages, **clickable paper citations** render in blue
(linked to each page's `## References` list), equations are numbered and linked
as `Eq. (N)`, and three callout colours flag distinct information: **teal** for
background theory (`calima-extra`), **amber** for CALIMA design choices and
calibrations (`calima-choice`), and **crimson** for inline open questions and
missing data (`calima-open`).
:::

## Reading map

:::{table} Shared grain microphysics pages in CALIMA.
:name: tbl-mp-overview

| Page | Primary modules | What it covers |
|---|---|---|
| {doc}`radiation` | `models.dust_radiation`, `models.tools.radiation_fields` | Interstellar radiation fields (Draine 1978, Mathis 1983, Habing $G_0$), Mie optical efficiencies, equilibrium dust temperature $T_d$, and IR Planck/Rosseland opacities. |
| {doc}`charging-heating` | `models.dust_charge` | Weingartner, Draine & Barr (2006) grain charging, electron/ion sticking, photoelectric heating, recombination cooling, and multigroup RT tables. |
| {doc}`charging-cm20` | `models.dust_charge`, `models.dust_radiation.themis_optics` | Charging and photoelectric heating of THEMIS CM20 `a-C(:H)` grains and verification against DustEM. |
| {doc}`carbon-optics` | `models.dust_radiation.jones2012_optics`, `carbon_heat_capacity` | Size- and band-gap-dependent `a-C(:H)` optical properties, harmonic heat capacities, and hydrogen content. |
| {doc}`grain-hydrogen` | `gsd.hydrogen`, `models.dust_radiation` | Tracked hydrogen evolution, UV photoprocessing, and H-atom re-hydrogenation of amorphous carbon grains. |

:::

```{toctree}
:maxdepth: 2

radiation
charging-heating
charging-cm20
carbon-optics
grain-hydrogen
```
