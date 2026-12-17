"""Grain materials of the GSD operators: one record per material, with sources.

Each record holds what every operator reads for that material, so that they
agree on the bulk density: the optical-property set, the mechanical constants
of shattering (``ShatterMaterial``, its density replaced by the record's), the
sputtering and sublimation inputs and the charging constants. Constants taken
from another material, for want of measured values, are listed in ``proxies``.
An unknown name raises; nothing falls back to another material.

- ``themis_ac``: THEMIS amorphous carbon (Jones et al. 2013, 2017): the
  CM20 optics, rho = 1.6 g/cm^3 (DustEM GRAIN_J13; its large-grain population
  has 1.57) and the DustEM CHRG_CM20 charging constants. Shattering,
  sputtering and the vapour pressure are graphite's: no a-C(:H) values exist.
- ``graphite``: Draine graphite with the HY09 Table 2 density, the control
  for comparison with graphite-based models.
- ``silicate``: astronomical silicate, RAMSES's O4MgSiFe for growth.

Each record also carries its growth data (``GrowthData``, decided 2026-11-28): the formula unit and its
stoichiometry, the T_d ramp of the sticking towards the vapour's evaporation coefficient, and the vapour dataset of
the growth law (``exchange.GrowthOptions``). The low-T_d sticking of each element is ``esmerian26_sticking``: the
molecular-dynamics sticking of atoms on amorphous carbon (Esmerian et al. 2026, Table 2), applied to every material.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

from .shattering import GRAPHITE, IRON, SILICATE, ShatterMaterial


#: atomic masses [amu] of the growth elements: RTZ's (amr/constants.f90), except carbon at 12.011, the unit mass of
#: pyCALIMA's carbon sublimation data and of the carbon grids' ``Composition.per_gram`` (RTZ: 12.0107)
ELEMENT_AMU = {"C": 12.011, "O": 15.9994, "Mg": 24.305, "Si": 28.0855, "Fe": 55.845}

#: Effective UV-passivated carbon sticking below T_lo (7-D Bayesian calibration of accretion_tests_20261129:
#: 0.0022 +0.0009/-0.0006; represents net refractory carbon incorporation in diffuse/translucent/dense ISM).
EFFECTIVE_CARBON_STICKING = 0.0022

#: Esmerian et al. (2026, arXiv:2607.14237) Table 2: the Bernstein coefficients beta_0..beta_4 of their Eq. 8 for the
#: sticking of atoms on amorphous carbon (ReaxFF molecular dynamics, neutral atoms), x = log10(T_g / 3 K) / log10(1e4 / 3)
#: (Eq. 10), valid for T_g in [3, 1e4] K. C and O are the estimated total chemisorption ("est. tot. chem."), Al, Si and Fe
#: the chemisorption ("chem."). They are upper limits for a-C:H (the paper) and no silicate surface was simulated.
ESMERIAN26 = {
    "C": (0.399147, 0.490532, 8.60753e-11, 0.112538, 0.837005),
    "O": (0.495774, 1.000000, 0.231138, 2.05038e-12, 0.761758),
    "Al": (0.686203, 0.589352, 0.687057, 0.976380, 0.989953),
    "Si": (0.579043, 0.670899, 0.508266, 0.961495, 0.924595),
    "Fe": (0.590406, 0.519715, 1.000000, 1.000000, 0.959414),
}
ESMERIAN26_T = (3.0, 1e4)

#: elements without a fit of their own take another element's (assumption, decided 2026-11-28: Esmerian+26 has no
#: force field for Mg)
ESMERIAN26_PROXY = {"Mg": "Si"}


def esmerian26_sticking(element: str, T_gas):
    """Sticking of an atom of ``element`` on amorphous carbon at the gas temperature [K] (Esmerian+26, Table 2, held
    at the fit's ends 3 K and 1e4 K). Mg takes Si's fit (assumption). Every ion stage takes its neutral atom's value
    (assumption, decided 2026-11-28 for C+: the paper simulates neutral atoms only)."""
    b = ESMERIAN26[ESMERIAN26_PROXY.get(element, element)]
    lo, hi = ESMERIAN26_T
    T = np.clip(np.asarray(T_gas, float), lo, hi)
    x = np.log10(T / lo) / math.log10(hi / lo)
    return sum(bk * math.comb(4, k) * x ** k * (1.0 - x) ** (4 - k) for k, bk in enumerate(b))


@dataclass(frozen=True)
class GrowthData:
    """What the growth law reads for one material (``exchange``).

    - ``formula``: the formula unit, ((element, nu), ...), in the order of RAMSES's composition string.
    - ``T_lo``, ``T_hi`` [K]: the sticking is the low-T_d value (the ``GrowthOptions.sticking`` choice) up to T_lo
      and the vapour's evaporation coefficient (``SublimationModel.condensation_alpha``) from T_hi, log-linear in T_d
      between: condensation and evaporation then balance at the vapour's saturation (detailed balance).
    - ``vapour``: the ``sublimation_kinetics`` dataset of the growth law's sublimation ('fiducial': laboratory)."""

    formula: tuple
    T_lo: float
    T_hi: float
    vapour: str = "fiducial"
    units_per_formula: float = 1.0
    sources: dict = field(default_factory=dict)

    @property
    def elements(self) -> tuple:
        return tuple(e for e, _ in self.formula)

    @property
    def nu(self) -> dict:
        return {e: int(n) if isinstance(n, (int, np.integer)) else float(n) for e, n in self.formula}

    @property
    def unit_mass_amu(self) -> float:
        """Mass of the formula unit [amu]."""
        return float(sum(n * ELEMENT_AMU[e] for e, n in self.formula))

    def atoms_per_gram(self) -> dict:
        """Atoms of each element per gram of grains."""
        m = self.unit_mass_amu * _AMU
        return {e: n / m for e, n in self.formula}


_AMU = 1.66053906660e-24

_CARBON_GROWTH = GrowthData(
    (("C", 1),), 1000.0, 2250.0,
    sources=dict(formula="C", T_lo="below ~1000 K adatoms are incorporated before they re-evaporate (estimate; "
                 "poptrans data/material_properties.toml, T_alpha_lo)",
                 T_hi="the graphite evaporation experiments, 2250-2760 K (Zavitsanos 1966; poptrans T_alpha_hi)",
                 vapour="graphite, Zavitsanos 1970 C1/C2/C3 (sublimation_models.toml 'fiducial')"))
_SILICATE_GROWTH = GrowthData(
    (("O", 4), ("Mg", 1), ("Si", 1), ("Fe", 1)), 1000.0, 1160.0,
    sources=dict(formula="RAMSES's coupled silicate composition O4MgSiFe (legacy control)",
                 T_lo="as carbon (estimate; poptrans T_alpha_lo)",
                 T_hi="the forsterite condensation experiment at 1160 K (Tachibana+14; poptrans T_alpha_hi)",
                 vapour="forsterite, Nagahara+94 via van Lieshout+14a, alpha 0.1 (sublimation_models.toml "
                 "'fiducial'), a proxy for O4MgSiFe"))
_MG_SILICATE_GROWTH = GrowthData(
    (("O", 16), ("Mg", 6), ("Si", 5)), 1000.0, 1160.0,
    units_per_formula=6.0,
    sources=dict(formula="cosmic olivine-pyroxene Mg6Si5O16 (Mg1.2SiO3.2; decoupled from Fe, accretion_tests_20261129)",
                 T_lo="as forsterite (estimate; poptrans T_alpha_lo)",
                 T_hi="forsterite/enstatite condensation experiment at 1160 K (Tachibana+14)",
                 vapour="enstatite (6 Mg-bearing vapour units per Mg6Si5O16 formula unit; sublimation_models.toml 'fiducial')"))
_FORSTERITE_GROWTH = GrowthData(
    (("O", 4), ("Mg", 2), ("Si", 1)), 1000.0, 1160.0,
    sources=dict(formula="forsterite Mg2SiO4",
                 T_lo="as silicate (estimate; poptrans T_alpha_lo)",
                 T_hi="forsterite condensation experiment at 1160 K (Tachibana+14)",
                 vapour="forsterite (sublimation_models.toml 'fiducial')"))
_ENSTATITE_GROWTH = GrowthData(
    (("O", 3), ("Mg", 1), ("Si", 1)), 1000.0, 1160.0,
    sources=dict(formula="enstatite MgSiO3",
                 T_lo="as silicate (estimate; poptrans T_alpha_lo)",
                 T_hi="enstatite/forsterite condensation ramp at 1160 K (Tachibana+14)",
                 vapour="enstatite (sublimation_models.toml 'fiducial')"))
_IRON_GROWTH = GrowthData(
    (("Fe", 1),), 800.0, 1000.0,
    sources=dict(formula="metallic iron Fe (free-flying Fe nanoparticles, Zhukovska+18)",
                 T_lo="metallic Fe adatom incorporation ramp start (800 K)",
                 T_hi="metallic Fe evaporation ramp end (1000 K; condensation_alpha ~ 0.32)",
                 vapour="iron (sublimation_models.toml 'fiducial')"))
_IRON_OXIDE_GROWTH = GrowthData(
    (("Fe", 1), ("O", 1)), 800.0, 1000.0,
    sources=dict(formula="iron oxide FeO (wustite/magnetite O-budget proxy)",
                 T_lo="iron-bearing oxide incorporation ramp start (800 K)",
                 T_hi="iron vapour proxy ramp end (1000 K)",
                 vapour="iron (sublimation_models.toml 'fiducial')"))
_AC_O_MANTLE_GROWTH = GrowthData(
    (("C", 4), ("O", 1)), 1000.0, 2250.0,
    units_per_formula=4.0,
    sources=dict(formula="O-bearing organic refractory carbon C4O (a-C:H:O O/C=0.25 proxy, Jones & Ysard 2019)",
                 T_lo="as a-C (1000 K)",
                 T_hi="as graphite (2250 K)",
                 vapour="graphite (4 C vapour units per C4O formula unit; sublimation_models.toml 'fiducial')"))


@dataclass(frozen=True)
class GrainMaterial:
    """Constants of one grain material (cgs)."""

    name: str
    key: str                       # gas key element of the material
    rho: float                     # bulk density [g cm^-3]
    optics: str                    # optical-property set
    shatter: ShatterMaterial       # mechanical constants at density rho
    sputtering: str                # composition of dust_sputtering
    charging: str                  # wdb06_yields material: 'ac', 'cm20' (DustEM), 'graphite', 'silicate'
    sublimation: str               # material of sublimation_kinetics
    proxies: tuple = ()            # entries borrowed from another material
    sources: dict = field(default_factory=dict)
    growth: GrowthData | None = None   # what the growth law reads (``GrowthData``)

    def sublimation_model(self, dataset="GD89", **overrides):
        """``sublimation_kinetics`` model of the material at this density.

        Falls back to ``self.growth.vapour`` (typically ``'fiducial'``) if ``dataset`` is ``'GD89'``
        and the material has no legacy GD89 entry in ``sublimation_models.toml`` (e.g. enstatite, iron)."""
        from pycalima.models.dust_radiation.sublimation_kinetics import get_sublimation_model

        try:
            mod = get_sublimation_model(self.sublimation, dataset)
        except KeyError:
            if dataset == "GD89" and self.growth is not None and self.growth.vapour != dataset:
                mod = get_sublimation_model(self.sublimation, self.growth.vapour)
            else:
                raise
        return replace(mod, density_gcm3=self.rho, **overrides)


def _record(name, key, rho, optics, shatter, sputtering, charging, sublimation, proxies=(), sources=None,
            growth=None):
    return GrainMaterial(name, key, rho, optics, replace(shatter, name=name, rho=rho), sputtering,
                         charging, sublimation, tuple(proxies), dict(sources or {}), growth)


MATERIALS = {
    "themis_ac": _record(
        "themis_ac", "C", 1.6, "themis_cm20", GRAPHITE, "a-c", "ac", "amorphous_carbon",
        proxies=("shatter", "sputtering", "sublimation"),
        sources=dict(rho="DustEM GRAIN_J13 (Jones+2013; Ysard+2015 corrigendum)",
                     optics="DustEM Q_CM20/G_CM20, Henke below 40 nm (themis_optics)",
                     charging="'ac': W = 4.75 eV, WD01 thresholds and sticking, Kimura 2016 yield, WDB06 above 20 eV; 'cm20' = DustEM CHRG_CM20",
                     shatter="graphite, HY09 Table 2",
                     sputtering="a-c, Nozawa+2006 / Bocchio+2016 (rho=1.6, U0=4.0 eV)",
                     sublimation="graphite vapour pressure (sublimation_models.toml amorphous_carbon)"),
        growth=_CARBON_GROWTH),
    "graphite": _record(
        "graphite", "C", GRAPHITE.rho, "draine_graphite", GRAPHITE, "graphite", "graphite",
        "graphite", sources=dict(rho="HY09 Table 2", shatter="HY09 Table 2"), growth=_CARBON_GROWTH),
    "silicate": _record(
        "silicate", "Si", SILICATE.rho, "astrosilicate", SILICATE, "silicate", "silicate",
        "silicate", sources=dict(rho="HY09 Table 2", shatter="HY09 Table 2"), growth=_SILICATE_GROWTH),
    "mg_silicate": _record(
        "mg_silicate", "Si", 3.23, "jaeger_mg_silicate", SILICATE, "forsterite", "silicate",
        "enstatite", proxies=("shatter", "sputtering", "charging", "sublimation"),
        sources=dict(rho="cosmic olivine-pyroxene Mg6Si5O16 (74% enstatite + 26% forsterite)",
                     optics="Bruggeman mix of Jaeger+2003 amorphous MgSiO3 (74%) + Mg2SiO4 (26%), MgO+SiO2 FUV & Henke EUV/X-ray (stx3141_supp)",
                     sputtering="forsterite, Nozawa+2006 / Bocchio+2016",
                     sublimation="enstatite (sublimation_models.toml 'fiducial')"),
        growth=_MG_SILICATE_GROWTH),
    "forsterite": _record(
        "forsterite", "Si", 3.27, "jaeger_mg2sio4", SILICATE, "forsterite", "silicate",
        "forsterite", proxies=("shatter", "charging"),
        sources=dict(rho="crystalline/amorphous Mg2SiO4 (3.27 g/cm^3)",
                     optics="Jaeger+2003 amorphous sol-gel Mg2SiO4, MgO+SiO2 FUV & Henke EUV/X-ray (stx3141_supp)",
                     sputtering="forsterite, Nozawa+2006 Table 4 (U0=5.8 eV) / Bocchio+2016",
                     sublimation="forsterite (sublimation_models.toml 'fiducial')"),
        growth=_FORSTERITE_GROWTH),
    "enstatite": _record(
        "enstatite", "Si", 3.19, "jaeger_mgsio3", SILICATE, "enstatite", "silicate",
        "enstatite", proxies=("shatter", "charging"),
        sources=dict(rho="MgSiO3 (3.19 g/cm^3)",
                     optics="Jaeger+2003 amorphous sol-gel MgSiO3, MgO+SiO2 FUV & Henke EUV/X-ray (stx3141_supp)",
                     sputtering="enstatite, Nozawa+2006 Table 4 (U0=6.0 eV) / Bocchio+2016",
                     sublimation="enstatite (sublimation_models.toml 'fiducial')"),
        growth=_ENSTATITE_GROWTH),
    "iron": _record(
        "iron", "Fe", 7.87, "palik_fe", IRON, "iron", "silicate",
        "iron", proxies=("charging",),
        sources=dict(rho="metallic Fe (7.87 g/cm^3, Nozawa+2006 Table 2)",
                     optics="Lynch & Hunter (1991) metallic Fe in Palik (0.000124-285.7 um, stx3141_supp) + B&H O(x^4) magnetic-dipole IR",
                     shatter="Tielens+94 Table 1 & Jones, Tielens & Hollenbach 1996 Table 1 (c0=4.1 km/s, s=1.5, P1=5.5e11, v_shat=2.2 km/s)",
                     sputtering="iron, Nozawa+2006 Table 4 / Tielens+1994 (U0=4.31 eV, K=0.23; bulk)",
                     charging="silicate fallback until dedicated metallic-Fe charging",
                     sublimation="iron (sublimation_models.toml 'fiducial')"),
        growth=_IRON_GROWTH),
    "iron_oxide": _record(
        "iron_oxide", "Fe", 5.74, "henning_feo", IRON, "iron", "silicate", "iron",
        proxies=("shatter", "sputtering", "charging", "sublimation"),
        sources=dict(rho="wustite FeO (5.74 g/cm^3; O-budget diagnostic carrier)",
                     optics="Henning+1995 wustite FeO (0.2-500 um, stx3141_supp) + 0.041-0.20 um FUV log-bridge to Henke (labelled)"),
        growth=_IRON_OXIDE_GROWTH),
    "ac_o_mantle": _record(
        "ac_o_mantle", "C", 1.6, "themis_cm20", GRAPHITE, "a-c", "ac", "amorphous_carbon",
        proxies=("optics", "shatter", "sputtering", "charging", "sublimation"),
        sources=dict(rho="O-bearing a-C:H:O mantle proxy (O/C=0.25, Jones & Ysard 2019)"),
        growth=_AC_O_MANTLE_GROWTH),
}
_MATERIAL_ALIASES = {"olivine": "silicate"}


def register_material(material: GrainMaterial, overwrite: bool = False) -> GrainMaterial:
    """Register a custom ``GrainMaterial`` in ``MATERIALS`` so ``get_material`` and ``GrowthOptions.scale`` accept it."""
    if not isinstance(material, GrainMaterial):
        raise TypeError(f"expected GrainMaterial, got {type(material).__name__}")
    if material.growth is not None:
        unknown_el = [e for e in material.growth.elements if e not in ELEMENT_AMU]
        if unknown_el:
            raise ValueError(f"material {material.name!r} has unknown growth elements {unknown_el}; "
                             f"known: {sorted(ELEMENT_AMU)}")
    if material.name in MATERIALS and not overwrite:
        raise ValueError(f"material {material.name!r} already registered; pass overwrite=True to replace")
    MATERIALS[material.name] = material
    return material


def resolve_material_name(name: str) -> str:
    """Resolve material aliases (e.g. 'olivine' -> 'silicate')."""
    return _MATERIAL_ALIASES.get(name, name)


def get_material(name: str) -> GrainMaterial:
    """The record of ``name`` (resolving aliases such as 'olivine' -> 'silicate'); unknown names raise KeyError."""
    key = resolve_material_name(name)
    try:
        return MATERIALS[key]
    except KeyError:
        raise KeyError(f"unknown grain material {name!r}; known: {sorted(MATERIALS)}") from None
