(api-models-dust-charge)=
# `pycalima.models.dust_charge`

Grain charging and photoelectric heating: equilibrium charge distributions,
Coulomb enhancement of gas-grain collision rates, and dust-assisted ion
recombination.

:::{note}
The subpackage's two export stages, `dust_charging_rtgroups` and
`dust_charging_isrf` (built from the tables of the first), scale per dust bin.
See {doc}`/cli/calima-export` for what they cost.
:::

The WDB06 tables (`wdb06_yields`, `rt_group_charging`, `charging_isrf_tables`)
take three materials: `graphite`, `silicate` and `cm20`, THEMIS amorphous
carbon charged as DustEM v4.3 charges it (Kimura 2016 band yield, DustEM's
aromatic correction and size-dependent band gap; WDB06's channels above
20 eV). The `rt_group_charging` tables are format 5: format 3 plus the sticking of the electrons
with their impact energy (`stick_n`, `stick_e`, for every hot-gas temperature;
`electron_sticking="smooth"`, the default, or `"step"`), and for `cm20` also the electron sticking
coefficient (format 4 before). With `electron_sticking="wd01"` they are format 3 (`cm20`: 4), as
before. See
{doc}`/physics/microphysics/charging-cm20` for the model and its check against DustEM.

## Modules

```{eval-rst}
.. autosummary::
   :toctree: generated
   :template: autosummary/module.rst

   pycalima.models.dust_charge.dust_charging
   pycalima.models.dust_charge.dust_photoelectric_heating
   pycalima.models.dust_charge.Coulomb_enhancement
   pycalima.models.dust_charge.IM19_charging
   pycalima.models.dust_charge.shared_physics
   pycalima.models.dust_charge.wdb06_yields
   pycalima.models.dust_charge.wdb06_atomic
   pycalima.models.dust_charge.rt_group_charging
   pycalima.models.dust_charge.charging_isrf_tables
   pycalima.models.dust_charge.coulomb_focusing
   pycalima.models.dust_charge.disruption
```

`disruption` is the electrostatic disruption law shared by PAHs and grains: the
highest charge a particle holds (the thermodynamic, fracture and ion
field-emission limits, with a size-dependent tensile strength) and what a step
past it does. pahchem's ladder (`pahchem.impact.coulomb_limit`) and the GSD
grain bins take their top charge from it, so the top has no jump where the
molecules meet the grains.

