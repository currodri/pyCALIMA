"""The per-cell GSD operator: the two calls RAMSES-CALIMA makes per cooling substep.

RAMSES calls the dust twice per cooling substep (``calima/dust_interface.f90``):

- ``precool`` mirrors ``compute_dust_precool``. At the substep's starting state it gives what the gas needs and what
  the dust update uses, per bin: the charge state at the bin's area node, the photoelectric heating, the
  recombination cooling, the grain area and the Coulomb-explosion rate.
- ``update`` mirrors ``compute_dust_update``. It advances the dust over the substep with the precool charges, in
  this operator splitting:

  1. collisions (``collisions.collide``), with the precool charges in the Coulomb factors and, for carbon, the
     pair rule of its molecules (``pairs``);
  2. Coulomb explosion, a size-dependent sink applied per moment (``sinks.sink_per_moment``); the exploded grains go
     to a^-alpha fragments (``sinks.deposit_power_law``), themselves sunk again within the substep where they land on
     grains that explode (``_explode``), or to the gas;
  3. erosion by thermal sputtering (``sputtering.sputter``) and by ion field emission (``_emission_speed``), one
     remap;
  4. the exchange with the gas (accretion and sublimation, ``exchange.chain_exchange``), last, as the stiffest
     coupling. Its growth law and every option of it are ``Options.growth`` (``exchange.GrowthOptions``; default
     'reactants', decided 2026-11-28). A composition with a material record (``Composition.grain``) exchanges every
     element of its formula, each ion stage of each element with its own Coulomb factor; ``update`` returns the
     per-stage gas changes.

The explosion and the field emission follow one disruption law (``Composition.disruption``,
``pycalima.models.dust_charge.disruption``; the user's choice of 2026-12-09): the highest charge Z_top(a) a grain holds,
and whether a step past it destroys the grain (thermodynamic or fracture limit: the explosion's sink) or sheds an ion
and returns it to Z_top (emission limit: an erosion). ``Options.processes`` with 'emission' needs 'explosion', as
RAMSES's gsd_field_emission needs gsd_coulomb_explosion (its precool computes the samples with the explosion only;
merged audit CODE C4). The PAHs' ladder ends at the same law's top
(``pahchem.impact.coulomb_limit``), so the top has no jump at the molecule-grain seam.

Carbon's molecular bins (``Composition.molecular_bins``) skip the grain explosion, the field emission and accretion.
Their own physics comes from the PAH operator (J1).

Precool also gives the exchange, per bin, the Coulomb factor D_z of every ion charge z present in the gas at the area
nodes (``Precool.focus``) and the ice-free fraction of the grain surface (``Precool.f_bare``; until the effective ice
model, the Hollenbach+09 coverage of ``exchange.bare_fraction_h09``, computed in ``bare_fraction``, the hook that model
replaces).

These two calls are the whole interface. Their inputs and outputs are plain per-cell quantities, and nothing outside
this module calls the operators below for a cell.

On a grid without the overflow bin (every RAMSES layout), what the collisions or the exchange grow past the grid's
top goes into its top bin right after that process, as RAMSES's gsd_top_deposit (``Options.top_deposit``; merged
audit CODE C1): the mass exact, the number raised to the top bin's mass over the top edge where its mean mass would
pass it (labelled: the true grains are heavier). ``Options.top_deposit = False`` keeps it apart in
``Composition.overflow_M`` instead (the mirror before C1; the number is dropped).

A composition's grid may end in the overflow bin (``grid.MassGrid.with_overflow``, 1-10 um, decided 2026-11-23).
While it holds at most ``Options.overflow_gate`` of the composition's mass it is carried passively: the operators
run on the grid below it, and what grows past that grid's top is added to it. Above the gate it is an ordinary bin
(what grows past it goes to ``Composition.overflow_M``). ``update`` reports its share, with a warning above
``Options.overflow_warn`` (``strict``: an error).
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace

import itertools
import math
import warnings

import numpy as np

from .exchange import GrowthOptions, StepRejected
from .grid import MassGrid

_STATE_SEQ = itertools.count(1)


def _state_token(st) -> int:
    """Monotonic process-unique cache token for a charge state (immune to CPython id() reuse)."""
    if st is None:
        return 0
    tok = getattr(st, "_gsd_cache_token", None)
    if tok is None:
        tok = next(_STATE_SEQ)
        try:
            setattr(st, "_gsd_cache_token", tok)
        except AttributeError:
            return id(st)
    return tok

C_CGS = 2.99792458e10                # [cm/s], the photon rates' default speed of light (``CellInputs.c_red``)
SMALL_NP = 1e-50                     # [cm^-3]: a photon group at or below this is empty (RAMSES's dinfo%smallNp; F22)
X_TRACE = 1e-6                       # dUU's trace floor in units of the element mass (RAMSES dust_commons x_trace)
EROSION_CACHE = 64                   # cell conditions (T, n_H, ions) of ``Composition.erosion`` kept per composition

#: the processes ``update`` knows; ``Options.processes`` switches them
PROCESSES = frozenset({"shattering", "coagulation", "explosion", "emission", "sputtering", "accretion"})


@dataclass
class Composition:
    """One composition's grains in a cell, and what acts on them.

    - ``N`` [cm^-3] and ``M`` [g cm^-3]: per bin of ``grid``.
    - ``key``: the gas element the grains are made of and return to ('C', 'Si'); ``per_gram``: its atoms per gram of
      grains.
    - ``material``: the shattering material (a ``shattering.MATERIALS`` entry, or a ``materials.GrainMaterial``'s
      ``shatter``).
    - ``sputtering``: the ``sputtering.erosion_rate`` material ('graphite', 'a-c', 'graphite_t94', 'silicate',
      'olivine', 'forsterite', 'enstatite', 'iron', or a custom dict), a callable (T, n_H) -> da/dt(a), or None.
    - ``sublimation``: the ``sublimation_kinetics`` model of accretion and sublimation, or None.
    - ``charging``: a ``charging.AreaNodeCharging``, or None for neutral grains.
    - ``optics``: an ``optics.PseudoBinOptics`` on ``grid``, or None. With it, precool computes the dust temperature
      per bin (which the exchange uses) and the group absorption. ``hydrogen`` is then the ``hydrogen.BinHydrogen`` of
      its covalent bins (``optics.gap_bins``, in order): precool also finds their equilibrium band gap, at which the
      optics and the charging (with the same ``gap_bins``) are taken.
    - ``pair_rule``: carbon's ``pairs.PairRule`` (what molecules do in collisions), or None: every pair as grains.
    - ``molecular_bins``: how many of the lowest bins are molecules (carbon's PAH bins, N_C up to 400; 4 on
      ``CarbonLayout``). Two grain processes skip them:

      - the grain Coulomb explosion, since a molecule's charge and fission follow pahchem's routing in the PAH
        operator (R1);
      - accretion, since molecular growth is off (decided 2026-11-23).

      Fragments of exploding grains still land in them, and collisions treat them by the pair rule.
    - ``a_frag_min``: the smallest fragment radius [cm]; default the grid's lowest edge.
    - ``disruption``: the disruption law (a ``disruption.DisruptionLaw``) that sets the grains' top charge and what a
      step past it does (module doc; ``ChargeState.disruption_rates``). None (default): ``disruption.for_material`` of
      the charging's material (``charging.charging_material``: silicate, or carbon for graphite and the a-C family),
      unless ``s_max`` is given.
    - ``s_max``: None, or the rule before the law (2026-12-09), so that old scripts run unchanged: the 'continuum' law
      of tensile strength ``s_max`` [erg cm^-3] (``ChargeState.explosion_rate``; 1e10 for flawed grains, labelled), no
      explosion above the 3e8 V/cm field, no field emission, today's window and no cap, bit for bit.
    - ``charge_cap``: 'law' (default) truncates every P(Z) at the law's top (``ChargeState.capped``: drag, collisions,
      focusing, heating, cooling and recombination see the grains that exist; the user's choice of 2026-12-09); None,
      the solve's P(Z). With ``s_max`` there is no cap.
    - ``explosion_refine``: the disruption rate, near a step in size (a charge threshold at the smallest grains), is
      also solved at the charge-table radii of the bins near that threshold, so the sink integrates it over their
      profile from more than the area nodes (``precool``). Off: the area nodes only (before 2026-11-28; a bin then
      explodes or not by where its node falls, and the result changed by 3-5 % from 64 to 128 bins).
    - ``overflow_M``: collects the mass that leaves the top of the grid where it is not deposited in the top bin
      (``Options.top_deposit`` False, or an active overflow bin).
    - ``collisional_heating``: the gas-grain collisional heating of the grains, a callable (inputs, area, T_d) ->
      [erg s^-1 cm^-3] for a grain area per volume ``area`` [cm^2 cm^-3] (``Precool.area``) at dust temperature T_d,
      in the dust temperature's balance (``precool(..., grain_energy=True)``; RAMSES's BH80 law, labelled: the mirror
      has no gas-grain law of its own). None: no collisional heating.
    - ``grain``: the material record (``materials.get_material``) whose growth data the exchange reads: the formula
      (every element of it is exchanged with the gas and returned to it), the sticking ramp and the vapour. The growth
      laws 'reactants' and 'lebourlot12' need it. None: the key element alone, with the 'gd89' law of
      ``sublimation``. With a formula, ``per_gram`` must be its key element's atoms per gram.
    - ``focus``: the P(Z) of the growth's Coulomb factors D_z (RAMSES ``gsd_growth_focus``): 'exact', the exact P(Z)
      (``ChargeState.exact_distribution``); 'model', the charge solve's own model of it
      (``ChargeState.model_distribution``; the same for a discrete P(Z)).
    - ``isrf_table``: optional ``isrf_table.AreaNodeISRF`` compact table used in ``precool`` (CODE B8) when no
      photo-active local RT photons are present and all eligibility checks pass (no disruption, ``z_max <= 3``,
      no ``gap_bins``, radii within table bounds)."""

    grid: MassGrid
    N: np.ndarray
    M: np.ndarray
    key: str
    per_gram: float
    material: object
    method: object = None
    sputtering: str | Callable | None = None
    sublimation: object = None
    charging: object = None
    optics: object = None
    hydrogen: list | None = None
    pair_rule: object = None
    molecular_bins: int = 0
    a_frag_min: float | None = None
    s_max: float | None = None
    disruption: object = None
    charge_cap: str | None = "law"
    explosion_refine: bool = True
    overflow_M: float = 0.0
    cage_N: float = 0.0
    cage_M: float = 0.0
    grain: object = None
    collisional_heating: Callable | None = None
    focus: str = "exact"
    isrf_table: object = None
    collector: str = "remove"
    pah_operator: object = None
    ice_model: object = None
    ac_processing: object = None
    _erosion: dict = field(default_factory=dict, repr=False)
    _collision_model: object = field(default=None, repr=False)
    _collision_key: tuple = field(default=None, repr=False)
    _cross_models: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        if self.pah_operator is not None:
            if self.pah_operator.n_pah_bins != self.molecular_bins:
                raise ValueError(f"pah_operator.n_pah_bins ({self.pah_operator.n_pah_bins}) != "
                                 f"molecular_bins ({self.molecular_bins})")
            if self.pah_operator.grid.n_bins != self.grid.n_bins:
                raise ValueError(f"pah_operator.grid.n_bins ({self.pah_operator.grid.n_bins}) != "
                                 f"grid.n_bins ({self.grid.n_bins})")

    def atoms_per_gram(self) -> dict:
        """Atoms of each element per gram of these grains: the formula's (the key at ``per_gram``), or the key alone."""
        if self.grain is None or self.grain.growth is None:
            return {self.key: self.per_gram}
        apg = self.grain.growth.atoms_per_gram()
        if self.key not in apg or not np.isclose(apg[self.key], self.per_gram, rtol=1e-12, atol=0.0):
            raise ValueError(f"per_gram ({self.per_gram:.6e}) is not the {self.key} atoms per gram of "
                             f"{self.grain.name!r}'s formula ({apg.get(self.key, 0.0):.6e})")
        apg[self.key] = self.per_gram
        return apg

    def law(self):
        """(the disruption law, legacy): ``disruption`` (or the charging material's default law), legacy False; or,
        with ``s_max``, the 'continuum' law of today's rule, legacy True (``Composition.s_max``)."""
        from pycalima.models.dust_charge import disruption

        if self.s_max is not None:
            if self.disruption is not None:
                raise ValueError("give Composition.disruption or s_max, not both")
            return disruption.continuum(S_max=self.s_max), True
        if self.disruption is not None:
            return self.disruption, False
        if self.grain is not None and getattr(self.grain, "name", None):
            try:
                return disruption.for_material(self.grain.name), False
            except ValueError:
                pass
        if self.charging is None:
            return disruption.for_material("silicate"), False
        mat = getattr(self.charging, "material", None)
        if mat is not None:
            try:
                return disruption.for_material(mat), False
            except ValueError:
                pass
        return disruption.for_material(self.charging.wdb06_material), False

    def capped(self) -> bool:
        """True if the composition's P(Z) is truncated at its law's top (``charge_cap``)."""
        if self.charge_cap not in ("law", None):
            raise ValueError(f"charge_cap must be 'law' or None, not {self.charge_cap!r}")
        return self.charge_cap == "law" and not self.law()[1]

    @property
    def exchanges(self) -> bool:
        """True if the composition takes part in the exchange (accretion and sublimation)."""
        return self.sublimation is not None or self.grain is not None

    def erosion(self, T, n_H, elements=None) -> Callable:
        """The thermal sputtering da/dt(a) [cm/s] at (T, n_H), cached per cell condition. With a material name, by the
        projectiles of ``elements`` (the cell's element densities [cm^-3] by symbol, ``sputtering.cell_ions``: RAMSES's
        set_sputtering_law sums its table over the cell's elements; merged audit CODE C5), or without them the solar H,
        He, C, O gas of ``sputtering.SOLAR_IONS`` at n_H (labelled). A callable ``sputtering`` takes (T, n_H) only."""
        from .sputtering import SOLAR_IONS, cell_ions, erosion_rate

        from pycalima.models.dust_gas_collisions import dust_sputtering as _ds

        if callable(self.sputtering):
            return self._cached_erosion((float(T), float(n_H)), lambda: self.sputtering(T, n_H))
        ions = SOLAR_IONS if elements is None else cell_ions(elements, n_H)
        return self._cached_erosion(
            (float(T), float(n_H), ions),
            lambda: erosion_rate(
                self.sputtering, T, n_H, rho=self.grid.rho, ions=ions,
                size_correction=_ds._get_composition_sputtering_setup(self.sputtering, 1.0)["bocchio_fitparams"] is not None,
            ),
        )

    def _cached_erosion(self, key, make):
        """The erosion of ``key`` from the cache, else ``make()``: at most ``EROSION_CACHE`` conditions, the oldest
        dropped first (merged audit CODE B10)."""
        if key not in self._erosion:
            while len(self._erosion) >= EROSION_CACHE:
                self._erosion.pop(next(iter(self._erosion)))
            self._erosion[key] = make()
        return self._erosion[key]


@dataclass
class CellInputs:
    """A cell's conditions over the substep.

    - ``T`` [K], ``n_H`` [cm^-3], ``n_e`` [cm^-3].
    - ``gas``: the number densities of the compositions' key elements in the gas [cm^-3]; ``update`` returns their new
      values.
    - ``T_d``: the dust temperature [K].
    - ``v_turb`` [cm/s] and ``L`` [cm]: the turbulence and its driving scale.
    - ``photons`` (``charging.PhotonGroups``), ``G0_bg`` [Habing] and ``ions`` [(n, z, m)]: for the charge. Give every
      ion of the cell (RAMSES's NGSD=1 charge takes all of RTZ's singly charged ions, as one effective H+:
      ``charging.effective_ions``); None: H+ at n_e (labelled).
    - ``neutral``: the neutral fraction of each key element in the gas (1 if absent). Its ionised part accretes with
      the grains' Coulomb factor from precool. ``stages`` supersedes it.
    - ``n_HI``: the atomic hydrogen [cm^-3] that re-hydrogenates the covalent bins (None: n_H, all atomic, labelled).
    - ``stages``: per element, the fractions of its free (atomic) gas in the ion stages z = 0, 1, ... (RTZ's), each
      accreting with its own Coulomb factor; elements absent are neutral (or follow ``neutral``).
    - ``n_CO`` [cm^-3]: the cell's CO (RAMSES with -DCO): its carbon and oxygen are in ``gas`` but do not grow grains
      (``exchange.available_gas``). None: no CO given (``GrowthOptions.co`` then decides).
    - ``G0``: the local FUV field [Habing] of the ice coverage (RAMSES's local_G0); None: ``G0_bg``.
    - ``rho_gas`` [g cm^-3], ``mu_gas`` (mean mass per particle [m_H]) and ``x_ion`` (n_e/n_H): the local gas of the
      collision velocities (``velocities.RelativeVelocity``: the stopping time, the thermal speed and the viscosity
      with the ions; RAMSES's local_rho, local_mu and n_e/n_H). None: 1.4 n_H m_H, 1.4 and the neutral viscosity.
    - ``c_red`` [cm/s]: the speed of light of the photon rates, flux = c_red N_g (the charging's photoemission and the
      optics' absorption; RAMSES-RT's reduced c, its local_c). None: c.
    - ``T_cmb`` [K]: the CMB temperature, 2.725/aexp (RAMSES's DustChemistryInfo%T_cmb, set by RTZ). The grains absorb
      its power, their emission at T_cmb per gram (``optics.cmb_power``: Kirchhoff, T^(4+beta) below the lowest node),
      in the dust temperature (review P1, 2026-12-09). None: no CMB.
    - ``photo_active``: per photon group, whether it can drive a photoprocess (``photo_active``, F22). None: every
      group; ``precool`` and ``update`` set it from their compositions.
    - ``elements``: the gas-phase densities [cm^-3] of the cell's elements by symbol (all stages; RAMSES's nElement,
      the ten RTZ elements of ``sputtering.ELEMENTS``), the thermal sputtering's projectiles (RAMSES sums its table
      over them; merged audit CODE C5). None: the solar H, He, C, O gas of ``sputtering.SOLAR_IONS`` at n_H
      (labelled: up to 17 % off at 1 nm in hot metal-poor gas).

    A cell without photons (``photon_free``: no RT photons in the photo-active groups and no UV background) has no
    photoprocess (F22)."""

    T: float
    n_H: float
    n_e: float
    gas: dict
    T_d: float = 20.0
    v_turb: float = 0.0
    L: float = 0.0
    photons: object = None
    G0_bg: float = 0.0
    ions: list | None = None
    neutral: dict | None = None
    n_HI: float | None = None
    stages: dict | None = None
    n_CO: float | None = None
    G0: float | None = None
    rho_gas: float | None = None
    mu_gas: float | None = None
    x_ion: float | None = None
    c_red: float | None = None
    T_cmb: float | None = 2.725
    photo_active: object = None
    elements: dict | None = None
    G0_cr: float | None = None
    zeta_cr: float | None = None
    cr_uv_source: str | None = "heays17"
    x_h2: float | None = None
    o_sticking: bool = True
    B: float | None = None
    V_AD: float = 0.0
    mhd_gyro: bool = True

    @property
    def photon_free(self) -> bool:
        """F22 (the user's decision of 2026-12-10; on the photo-active groups, the user's choice of 2026-12-11): no
        RT photons in the groups that can drive a photoprocess (``photons`` None, or every N_g at or below
        ``SMALL_NP`` where ``photo_active``; the others, such as the IR group the dust's own emission fills, do not
        count) and no UV background (``G0_bg`` <= 0). Such a cell has no photoprocess (``precool``): its charge is
        collisional only (the solve with no photons: no photoemission, Gamma = 0), the explosion samples take no
        photons, the covalent bins' band gaps no UV (no photo-dehydrogenation) and the bare fraction no
        photodesorption (``bare_fraction``). The dust temperature keeps the CMB and every group's absorbed power."""
        if self.photons is None:
            no_rt = True
        else:
            N = np.asarray(self.photons.N, float)
            act = np.ones(N.size, bool) if self.photo_active is None else np.asarray(self.photo_active, bool)
            no_rt = bool(np.all((N <= SMALL_NP) | ~act))
        return no_rt and float(self.G0_bg) <= 0.0

    @property
    def c_photons(self) -> float:
        """The speed of light of the photon rates: ``c_red``, else c."""
        return C_CGS if self.c_red is None else float(self.c_red)

    def stage_fractions(self, element) -> np.ndarray:
        """The fractions of ``element``'s free gas per ion stage: ``stages`` (normalised), else (x_n, 1 - x_n) from
        ``neutral``, else all neutral."""
        from .exchange import stage_fractions

        if self.stages is not None and element in self.stages:
            return stage_fractions(self.stages, element)
        if self.neutral is not None and element in self.neutral:
            x_n = float(self.neutral[element])
            return np.array([x_n, 1.0 - x_n]) if x_n < 1.0 else np.array([1.0])
        return np.array([1.0])


@dataclass
class Options:
    """Switches and numerical parameters of the operator."""

    processes: frozenset = PROCESSES
    errmax: float = 1e-3                 # collide's error control
    n_speed: int = 4                     # GrainCollisions' shattering channels
    table_ppd: float | None = 24         # GrainCollisions' pair table
    threads: int | None = 1
    alpha_frag: float = 3.3              # fragments' dN/da ~ a^-alpha (shattering and explosion)
    explosion_route: str = "fragments"   # 'fragments' (decided 2026-11-23), 'binary' (CODE D15), or 'gas'
    explosion_cascade: bool = True       # fragments landing on exploding grains explode within the substep (_explode)
    top_deposit: bool = True             # past a grid's top into its top bin (no overflow bin; RAMSES; CODE C1)
    overflow_gate: float = 1e-6          # the overflow bin is passive at or below this share of the mass
    overflow_warn: float = 0.01          # warn above this share
    strict: bool = False                 # raise instead of warning
    growth: GrowthOptions = field(default_factory=GrowthOptions)   # the growth law and its options
    cross_shattering: bool = False       # CODE D19: cross-chain shattering across unlike compositions (opt-in)
    exact_charges: bool = False          # CODE A2: exact discrete P(Z) collision sums for sigma < 3 (opt-in)


@dataclass
class Precool:
    """What precool gives the gas and the update, per composition (lists in the order of the compositions):

    - heating and cooling [erg s^-1 cm^-3] per bin;
    - the charge state on the area nodes (``charging.ChargeState``, or None for neutral grains);
    - the bins' weights w = int a^2 dN / a*^2 [cm^-3];
    - the grain area per unit volume [cm^2 cm^-3] per bin;
    - the disruption law's rates (``DisruptionSamples``), or with ``Composition.s_max`` the Coulomb-explosion rate per
      grain [s^-1] as samples (a, k); None for neutral grains;
    - with optics: the dust temperature per bin [K], the group absorption kappa_g = sum_i M_i kappa_g,i [cm^-1] per
      group and, with covalent bins, their band gaps [eV] (None otherwise);
    - for the exchange: the Coulomb factors (a*, D) with D[i, z] that of ion charge z at bin i's area node a*_i, for
      every charge present in the gas of the composition's elements (column 0: the neutrals' 1), or None for neutral
      grains or neutral gas; and the ice-free fraction of the surface per bin (``bare_fraction``);
    - with ``precool(..., recombination=True)``: the grain-assisted recombination per bin, w_i alpha_i(a*_i)
      [cm^-3 s^-1 per ion of the gas: bins x ``rt_group_charging.RECOMB_IONS``], or None for neutral grains."""

    heating: list
    cooling: list
    states: list
    weights: list
    area: list
    explosion: list
    t_dust: list = field(default_factory=list)
    absorption: list = field(default_factory=list)
    e_gap: list = field(default_factory=list)
    focus: list = field(default_factory=list)
    f_bare: list = field(default_factory=list)
    recombination: list = field(default_factory=list)
    keys: list = field(default_factory=list)
    pah_states: list = field(default_factory=list)

    @property
    def total_heating(self):
        return float(sum(np.sum(h) for h in self.heating))

    @property
    def total_cooling(self):
        return float(sum(np.sum(c) for c in self.cooling))


@dataclass
class UpdateResult:
    """The update's bookkeeping:

    - ``gas``: the key elements' gas densities after the substep;
    - ``duu``: the update's share of RTZ's dUU, as RAMSES computes it (gsd_dust_update): the largest of the key
      elements' relative changes in the gas, and of each composition's grain mass (the bins above
      ``molecular_bins`` plus ``overflow_M``; gsd_chain_duu, not bin by bin) and each molecular bin (the ODE's PAH
      bins) against its start plus ``X_TRACE`` times the mass the composition's scarcest element could make
      (trace_reference_masses, with the element totals at the start). Left out of the grain and gas terms, as
      RAMSES does: the start mass of the spikes an erosion or a sublimation carries below the chain's lower edge
      (gsd_jump_m, gsd_jump_el: a spike's crossing is a jump no shorter substep removes, and counting it rejected
      the substeps without end; merged audit CODE B1, which aligned the mirror and added the exchange's jump);
    - ``conservation``: the relative change of each element (dust + gas + overflow), which is round-off;
    - ``overflow_share``: each composition's overflow-bin share of its mass (0 without one);
    - ``d_stages``: per element, the change of each ion stage's density [cm^-3] over the substep (the exchange draws
      its uptake by flux share, everything returned to the gas adopts the existing fractions);
    - ``keys``: each composition's key element in the exchange (None where it did not run)."""

    gas: dict
    duu: float
    conservation: dict
    overflow_share: list
    d_stages: dict = field(default_factory=dict)
    keys: list = field(default_factory=list)
    folded_M: list = field(default_factory=list)


def photo_active(compositions, L1) -> np.ndarray:
    """F22's photo-active groups (the UV groups, the user's choice of 2026-12-11): per group of upper bounds L1 [eV],
    whether it exceeds the photo-threshold of the compositions, the smallest of the photodesorption band's lower edge
    (``charging.PD_BAND_LO``) and their charging models' thresholds, the photoemission threshold of a neutral grain
    over their radii (``charging.AreaNodeCharging.photo_threshold``, computed once per model; a model without one
    makes every group active). Photodetachment from Z < 0 is left out (``charging.photo_threshold``: its effect and
    the warm-gas caveat). RAMSES computes it once at start-up over its chains (dust_charging's rtgroups_gsd_photo,
    gsd_photo_active)."""
    from .charging import PD_BAND_LO

    e = PD_BAND_LO
    for c in compositions:
        if c.charging is not None:
            e = min(e, float(getattr(c.charging, "photo_threshold", -np.inf)))
    return np.asarray(L1, float) > e


def _with_photo_mask(compositions, inputs):
    """``inputs`` with ``photo_active`` set from the compositions where it is None and the cell has photons."""
    import dataclasses

    if inputs.photo_active is not None or inputs.photons is None:
        return inputs
    return dataclasses.replace(inputs, photo_active=photo_active(compositions, inputs.photons.L1))


def _effective_x_h2(inputs) -> float:
    """Molecular hydrogen fraction x(H2) = n(H2)/n_H in [0, 0.5] for CR-UV fluorescence (0 in atomic gas)."""
    if inputs.x_h2 is None:
        return 0.0
    return float(np.clip(inputs.x_h2, 0.0, 0.5))


def _cr_uv_active(inputs) -> bool:
    """True when local CR-induced UV group fluxes are active in ``inputs``."""
    return (inputs.zeta_cr is not None and float(inputs.zeta_cr) > 0.0
            and inputs.cr_uv_source not in (None, "none") and _effective_x_h2(inputs) > 0.0)


def resolve_cr_uv_g0(inputs) -> float:
    """Final effective CR-induced FUV floor G0_cr_eff [Habing] for grain ice photodesorption (UNRESOLVED U61).

    - Explicit float ``inputs.G0_cr``: interpreted as reference value at ``H09_ZETA_CR_REF = 1e-16 s^-1``, scaled by
      ``inputs.zeta_cr / 1e-16`` when ``zeta_cr`` is given (backwards-compatible).
    - ``inputs.G0_cr is None`` and ``inputs.zeta_cr is None``: legacy ``H09_G0_CR_REF = 1e-4`` Habing floor.
    - ``inputs.G0_cr is None`` and ``inputs.zeta_cr`` given: derived from ``pahchem.cr_uv.habing_g0`` using
      ``inputs.cr_uv_source`` and ``inputs.x_h2`` (0 when ``cr_uv_source`` is None/\"none\" or ``x_h2 <= 0``).

    Callers MUST pass ``zeta_cr=None`` alongside the returned value so zeta is never applied twice."""
    from .exchange import H09_G0_CR_REF, H09_ZETA_CR_REF

    if inputs.G0_cr is not None:
        base = max(float(inputs.G0_cr), 0.0)
        if inputs.zeta_cr is not None:
            return base * (max(float(inputs.zeta_cr), 0.0) / H09_ZETA_CR_REF)
        return base
    if inputs.zeta_cr is None:
        return H09_G0_CR_REF
    if not _cr_uv_active(inputs):
        return 0.0
    from pycalima.pahchem import cr_uv

    return cr_uv.habing_g0(float(inputs.zeta_cr), x_h2=_effective_x_h2(inputs), source=str(inputs.cr_uv_source))


def _cr_uv_photon_groups(L0, L1, inputs):
    """Standalone ``PhotonGroups`` holding only local CR-UV flux ``N_cr = F_cr / c_photons``, or None if inactive."""
    if not _cr_uv_active(inputs):
        return None
    from .charging import PhotonGroups
    from pycalima.pahchem import cr_uv

    L0 = np.asarray(L0, float)
    L1 = np.asarray(L1, float)
    F_cr, e_cr = cr_uv.group_fluxes(L0, L1, np.ones(L0.size, dtype=bool), zeta_h=float(inputs.zeta_cr),
                                    x_h2=_effective_x_h2(inputs), source=str(inputs.cr_uv_source))
    return PhotonGroups(L0, L1, F_cr / float(inputs.c_photons), e_cr)


def _with_cr_uv_photons(photons, L0, L1, inputs, *, zero_external: bool = False):
    """Merge local CR-induced UV group fluxes into ``photons`` as ``N_cr = F_cr / c_photons`` so a reduced speed of
    light never rescales a local CR-UV source. Validates group bounds against ``(L0, L1)`` whenever ``photons`` is
    provided."""
    from .charging import PhotonGroups

    L0 = np.asarray(L0, float)
    L1 = np.asarray(L1, float)
    if photons is not None:
        pL0 = np.asarray(photons.L0, float)
        pL1 = np.asarray(photons.L1, float)
        if pL0.shape != L0.shape or not (np.allclose(pL0, L0, rtol=1e-6, atol=0.0)
                                         and np.allclose(pL1, L1, rtol=1e-6, atol=0.0)):
            raise ValueError(f"photon groups [{pL0}, {pL1}] do not match model groups [{L0}, {L1}]")
    if photons is None or zero_external:
        N_ext = np.zeros(L0.size, float)
        e_ext = np.sqrt(L0 * L1) if photons is None else np.asarray(photons.egy, float)
    else:
        N_ext = np.asarray(photons.N, float)
        e_ext = np.asarray(photons.egy, float)
    if not _cr_uv_active(inputs):
        return PhotonGroups(L0, L1, N_ext, e_ext)
    ph_cr = _cr_uv_photon_groups(L0, L1, inputs)
    N_cr, e_cr = np.asarray(ph_cr.N, float), np.asarray(ph_cr.egy, float)
    N_tot = N_ext + N_cr
    e_tot = np.where(N_tot > 0.0, (N_ext * e_ext + N_cr * e_cr) / np.where(N_tot > 0.0, N_tot, 1.0), e_ext)
    return PhotonGroups(L0, L1, N_tot, e_tot)


def _ice_cr_photons(inputs, compositions=()):
    """CR-UV ``PhotonGroups`` for ice thermal spikes (even when ``inputs.photons`` is None or ``dark=True``)."""
    if not _cr_uv_active(inputs):
        return None
    if inputs.photons is not None:
        return _cr_uv_photon_groups(inputs.photons.L0, inputs.photons.L1, inputs)
    for c in compositions:
        if c.charging is not None:
            return _cr_uv_photon_groups(c.charging.L0, c.charging.L1, inputs)
        if c.optics is not None:
            return _cr_uv_photon_groups(c.optics.L0, c.optics.L1, inputs)
    from .pah_kernels import standard_groups

    return _cr_uv_photon_groups(*standard_groups(), inputs)


def precool(compositions, inputs: CellInputs, recombination: bool = False, grain_energy: bool = False,
            growth=None) -> Precool:
    """The dust at the substep's start, for the gas and the update (module doc).

    For a composition with a charging model, there is one charge solve per bin at its area node
    (``charging.AreaNodeCharging``). The heating is Gamma_i = w_i Gamma(a*_i) and the cooling
    Lambda_i = w_i (Lambda + Lambda_auto)(a*_i). Without a charging model the grains are neutral: no heating or
    cooling. The grain area pi int a^2 dN per bin is always given. The explosion rate is computed at each area node
    with the composition's disruption law (``Composition.law``), and with ``Composition.explosion_refine`` also at the
    table radii of the bins near the threshold (``_disruption_samples``; ``_explosion_samples`` with ``s_max``); with
    ``Composition.charge_cap`` the charge state is then capped at the law's top (``ChargeState.capped``) before the
    heating, cooling, recombination and Coulomb factors are taken from it. For the exchange it gives the Coulomb
    factors of the ion charges in the gas at the area nodes and the bare fraction per bin. With ``recombination``, the
    grain-assisted recombination w_i alpha_i per bin (``AreaNodeCharging.solve(recomb="cell")``: RAMSES's
    dust_ion_recombination). With ``grain_energy``, the dust temperature of a composition with optics balances, per
    gram, the absorbed power plus the energy the captured electrons bring and the photo-electrons take, (Lambda -
    Gamma)_i at its area node, plus ``Composition.collisional_heating`` (RAMSES's update_T_dust, per gram of the bin:
    ``optics.PseudoBinOptics.dust_temperature(heating=...)``); without it the temperature is radiative.

    ``growth`` (an ``exchange.GrowthOptions``: give ``Options.growth`` when the update runs 'growth'; RAMSES's
    gsd_growth): an ion that hits a grain sticks or recombines, never both (review P3, 2026-12-09), so the grain
    recombination of an ion whose element a composition's grains take up is scaled, on its grain bins, by the release
    fraction 1 - alpha s (``exchange.growth_stick`` at each bin's T_d and bare fraction; the molecular bins and the
    other ions unscaled). The law 'gd89' (mirror-only) and compositions without growth data are left unscaled.

    A cell without photons (``CellInputs.photon_free``, F22; on the photo-active groups, ``photo_active``, set here
    from the compositions where ``inputs`` has none) has no photoprocess: the charge and the explosion samples take
    no photons (in any group), the band gaps no UV and the bare fraction no photodesorption.

    A bin with number and no mass (M <= 0) is taken as empty here: no closure spike at its lower edge, no explosion
    samples (RAMSES's precool zeroes its Nb, and the cooling step the number of a bin with no mass; merged audit CODE
    B4).

    A composition whose ``AreaNodeCharging`` has another ``method`` than its own is refused (merged audit CODE B10):
    the charge is solved at the charging's area nodes."""
    from .charging import PhotonGroups
    from .closures import area_node, resolve

    inputs = _with_photo_mask(compositions, inputs)
    out = Precool([], [], [], [], [], [])
    staged = []
    for c in compositions:
        if c.charging is not None and hasattr(c.charging, "method") \
                and resolve(c.method) != resolve(c.charging.method):
            raise ValueError(f"{c.key} grains: the charging's method differs from the composition's: the charge "
                             "would be solved at other area nodes than the explosion's and the heating's weights")
        if np.any((np.asarray(c.N, float) > 0.0) & (np.asarray(c.M, float) <= 0.0)):
            c = replace(c, N=np.where(np.asarray(c.M, float) > 0.0, c.N, 0.0))
        a_star, w = area_node(c.grid, c.N, c.M, c.method)
        st, expl, focus, rec, pah_st = None, None, None, None, None
        parts = _optics_parts(c, inputs) if c.optics is not None else None
        t_d, kap, gap = (None, None, None) if parts is None else (parts["t_d"], parts["kappa"], parts["gap"])
        heat, cool = np.zeros(c.grid.n_bins), np.zeros(c.grid.n_bins)
        if c.charging is not None or c.isrf_table is not None:
            bypass_isrf = (_cr_uv_active(inputs) and c.charging is not None
                           and (float(inputs.G0_bg) <= 0.0 or resolve_cr_uv_g0(inputs) > 1e-3 * float(inputs.G0_bg)))
            isrf_res = None if bypass_isrf else _try_isrf_precool(c, a_star, w, inputs, recombination, gap)
            if isrf_res is not None:
                st, expl, heat, cool, rec, focus = isrf_res
            elif c.charging is not None:
                ph = _with_cr_uv_photons(inputs.photons, c.charging.L0, c.charging.L1, inputs,
                                         zero_external=inputs.photon_free)
                gaps = None
                if gap is not None and c.charging.gap_bins.size:
                    if not np.array_equal(c.charging.gap_bins, c.optics.gap_bins):
                        raise ValueError("the charging's covalent bins differ from the optics'")
                    gaps = gap
                st, w = c.charging.solve(c.N, c.M, ph, inputs.T, inputs.n_e, inputs.ions, inputs.G0_bg,
                                         c_red=inputs.c_photons, gaps=gaps, recomb="cell" if recombination else None)
                if c.law()[1]:
                    expl = _explosion_samples(c, st, ph, inputs, gaps)
                else:
                    expl = _disruption_samples(c, st, ph, inputs, gaps)
                    if c.capped():
                        st = st.capped(expl.top(st.a)[0])
                heat = w * st.Gamma
                if recombination:
                    rec = w[:, None] * st.alpha
                cool = w * st.Lambda
                focus = _coulomb_factors(c, st, inputs)
        if c.pah_operator is not None and c.molecular_bins > 0:
            from .pah_cell import SeamChargeState

            mb = int(c.molecular_bins)
            pah_st = c.pah_operator.solve(
                c.N, c.M, inputs.photons, inputs.T, inputs.n_e, n_HI=inputs.n_HI, ions=inputs.ions,
                G0_bg=inputs.G0_bg, c_red=inputs.c_photons, photon_free=inputs.photon_free,
                zeta_cr=0.0 if inputs.zeta_cr is None else float(inputs.zeta_cr),
                cr_uv_source=inputs.cr_uv_source, cr_uv_x_h2=_effective_x_h2(inputs),
            )
            N_mol = np.asarray(c.N, float)[:mb]
            heat[:mb] = N_mol * pah_st.heating
            cool[:mb] = N_mol * pah_st.cooling
            if recombination:
                if rec is None:
                    rec = np.zeros((c.grid.n_bins, pah_st.alpha.shape[1]))
                rec[:mb] = N_mol[:, None] * pah_st.alpha
            if st is not None:
                st = SeamChargeState(st, pah_st, float(c.grid.a_edges[mb]))
        if grain_energy and parts is not None:
            t_d = _balanced_temperature(c, inputs, parts, w, a_star, heat, cool)
        t_bins = np.full(c.grid.n_bins, float(inputs.T_d)) if t_d is None else np.asarray(t_d, float)
        area_grain = 4.0 * np.pi * w * a_star ** 2
        if c.molecular_bins > 0:
            area_grain[:int(c.molecular_bins)] = 0.0
        staged.append((c, a_star, w, st, expl, focus, rec, pah_st, t_d, kap, gap, heat, cool, t_bins, area_grain))

    # Shared multi-chain oxygen-budget closure when >= 2 compositions use EffectiveIceModel(close_o_budget=True)
    icy_idx = [i for i, row in enumerate(staged)
               if row[0].ice_model is not None and getattr(row[0].ice_model, "close_o_budget", False)]
    f_bare_map = {}
    if len(icy_idx) >= 2:
        from .ice import equilibrium_ice_multi

        if not inputs.o_sticking:
            raise ValueError("Composition.ice_model requires inputs.o_sticking=True (HM79 sticking)")
        n_O = max(float(inputs.gas.get("O", 0.0)) - float(inputs.n_CO or 0.0), 0.0)
        G0 = inputs.G0_bg if inputs.G0 is None else inputs.G0
        g0_cr_eff = resolve_cr_uv_g0(inputs)
        ph_cr_ice = _ice_cr_photons(inputs, [staged[i][0] for i in icy_idx])
        ice_states = equilibrium_ice_multi(
            [(staged[i][1], staged[i][14], staged[i][13], staged[i][0].ice_model) for i in icy_idx],
            n_O, float(inputs.T), float(G0), photons=inputs.photons, G0_bg=float(inputs.G0_bg),
            c_red=float(inputs.c_photons), dark=inputs.photon_free, G0_cr=g0_cr_eff, zeta_cr=None,
            photons_cr=ph_cr_ice,
        )
        for i, ist in zip(icy_idx, ice_states):
            f_bare_map[i] = ist.f_bare

    for i, (c, a_star, w, st, expl, focus, rec, pah_st, t_d, kap, gap, heat, cool, t_bins, area_grain) in enumerate(staged):
        f_bare = f_bare_map[i] if i in f_bare_map else bare_fraction(c, inputs, t_bins, a_bins=a_star, area_bins=area_grain)
        law_key = None
        law_pre = None
        if recombination and growth is not None and growth.law != "gd89" \
                and c.grain is not None and c.grain.growth is not None:
            if all(e in inputs.gas for e in c.grain.growth.elements) \
                    and not (growth.co == "cell" and inputs.n_CO is None):
                law_pre = _precool_cell_law(c, inputs, growth, t_bins, f_bare, a_star, focus)
                law_key = law_pre.key
        if rec is not None and growth is not None:
            rec = rec * release_fraction(c, inputs, growth, t_bins, f_bare, law=law_pre)
        for lst, v in ((out.heating, heat), (out.cooling, cool), (out.states, st), (out.weights, w),
                       (out.area, np.pi * w * a_star ** 2), (out.explosion, expl), (out.t_dust, t_d),
                       (out.absorption, kap), (out.e_gap, gap), (out.focus, focus), (out.f_bare, f_bare),
                       (out.recombination, rec), (out.keys, law_key), (out.pah_states, pah_st)):
            lst.append(v)
    return out


def _precool_cell_law(c, inputs, growth, t_d, f_bare, a_star, focus):
    """Build the grain-bin CellLaw during precool so precool's CODE A4 partner release and
    update's exchange share the exact same key element and fluxes."""
    from .closures import pieces, radius_moments
    from .exchange import CellLaw, available_gas

    mb, nb = c.molecular_bins, c.grid.n_bins
    gg = MassGrid(c.grid.m_edges[mb:], c.grid.rho)
    Ng, Mg = np.asarray(c.N, float)[mb:], np.asarray(c.M, float)[mb:]
    area = radius_moments(pieces(gg, Ng, Mg, c.method), 2)
    a_nodes = np.asarray(a_star, float)[mb:]
    D = None if focus is None else np.asarray(focus[1], float)[mb:nb]
    elems = c.grain.growth.elements
    avail = available_gas({e: inputs.gas[e] for e in elems}, growth, inputs.n_H, inputs.n_CO)
    stages = {e: inputs.stage_fractions(e) for e in elems}
    return CellLaw(c.grain, gg, growth, float(inputs.T), np.asarray(t_d, float)[mb:], avail, stages,
                   area, a_nodes, D=D, f_bare=np.asarray(f_bare, float)[mb:])


def release_fraction(c, inputs, growth, t_d, f_bare, law=None):
    """Per bin and ``rt_group_charging.RECOMB_IONS`` ion, the fraction of the ion's grain collisions that do not stick
    (CODE A4, ``precool``'s ``growth``).

    For the key element k, sticking is alpha_{k,b} s_b (release = 1 - alpha_{k,b} s_b).
    For a non-key partner element e, stoichiometric incorporation scales its sticking by
    lambda_e = (nu_e / nu_k) * (F_k / F_e) <= 1 using the cell-total area-weighted arrival fluxes
    F_e (``CellLaw.element_fluxes``), so f_{stick,e,b} = alpha_{e,b} s_b lambda_e and
    sticking + release = capture holds identically per element and ion stage (CODE C6 (2)).
    Under 'gd89' or without growth data, returns 1 throughout."""
    from ..models.dust_charge.rt_group_charging import RECOMB_IONS
    from .closures import area_node
    from .exchange import growth_stick

    rel = np.ones((c.grid.n_bins, len(RECOMB_IONS)))
    if growth.law == "gd89" or c.grain is None or c.grain.growth is None:
        return rel
    mb = c.molecular_bins
    if law is None and all(e in inputs.gas for e in c.grain.growth.elements) \
            and not (growth.co == "cell" and inputs.n_CO is None):
        a_star, _ = area_node(c.grid, c.N, c.M, c.method)
        law = _precool_cell_law(c, inputs, growth, t_d, f_bare, a_star, None)
    if law is not None:
        F = law.element_fluxes()
        k = law.key
        Fk = F[k]
        nu_k = law.nu[k]
        stick = {}
        for e in law.elements:
            if e == k:
                lam = 1.0
            elif Fk > 0.0 and F[e] > 0.0:
                lam = min(1.0, (law.nu[e] / nu_k) * (Fk / F[e]))
            else:
                lam = 0.0
            stick[e] = np.clip(law.alpha[e] * law.s_ice * lam, 0.0, 1.0)
    else:
        stick = growth_stick(c.grain, growth, float(inputs.T), np.asarray(t_d, float)[mb:],
                             np.asarray(f_bare, float)[mb:])
    for j, (name, _m, _ip) in enumerate(RECOMB_IONS):
        if name in stick:
            rel[mb:, j] = 1.0 - stick[name]
    return rel


def _coulomb_factors(c, st, inputs):
    """(a*, D) of the composition's charge state: D[i, z] = <J~(Z, z)> over the P(Z) at bin i's area node that
    ``c.focus`` names (``ChargeState.ion_focusing``), for every ion charge z present in the gas of the composition's
    elements; None if the gas is neutral. A P(Z) on more than ``charging.NPZ_CAP`` = 1024 charges takes staging's
    Gaussian WD99 factors at the solve's <Z>, sigma, as RAMSES (GSD_NPZ)."""
    from .charging import NPZ_CAP

    if c.focus not in ("exact", "model"):
        raise ValueError(f"focus must be 'exact' or 'model', not {c.focus!r}")
    z_max = max(int(np.flatnonzero(inputs.stage_fractions(e) > 0.0).max()) for e in c.atoms_per_gram())
    if z_max == 0:
        return None
    D = np.ones((np.size(st.a), z_max + 1))
    for z in range(1, z_max + 1):
        D[:, z] = st.ion_focusing(float(z), model=c.focus == "model", cap=NPZ_CAP)
    return np.asarray(st.a, float), D


def bare_fraction(c, inputs, t_d, a_bins=None, area_bins=None):
    """The ice-free fraction of each bin's grain surface [0-1], for the exchange's ice factor.

    When ``Composition.ice_model`` is set (``ice.EffectiveIceModel``), evaluates the per-bin equilibrium
    ice model (ICE-I2) with optional single-photon thermal-spike desorption (CODE D9) and closed-form O
    budget closure. Otherwise falls back to RAMSES's ``exchange.bare_fraction_h09`` (bit-identical legacy)."""
    from .exchange import bare_fraction_h09

    n_O = max(float(inputs.gas.get("O", 0.0)) - float(inputs.n_CO or 0.0), 0.0)
    G0 = inputs.G0_bg if inputs.G0 is None else inputs.G0
    g0_cr_eff = resolve_cr_uv_g0(inputs)
    if c.ice_model is not None:
        if not inputs.o_sticking:
            raise ValueError("Composition.ice_model requires inputs.o_sticking=True (HM79 sticking)")
        a = c.grid.a_centres if a_bins is None else np.asarray(a_bins, float)
        ph_cr_ice = _ice_cr_photons(inputs, (c,))
        return np.asarray(c.ice_model.bare_fraction(
            a, np.asarray(t_d, float), n_O, float(inputs.T), float(G0), area_bins=area_bins,
            photons=inputs.photons, G0_bg=float(inputs.G0_bg), c_red=float(inputs.c_photons),
            dark=inputs.photon_free, G0_cr=g0_cr_eff, zeta_cr=None, photons_cr=ph_cr_ice,
        ), float)
    return np.asarray(bare_fraction_h09(n_O, float(inputs.T), float(G0), np.asarray(t_d, float),
                                        dark=inputs.photon_free, G0_cr=g0_cr_eff,
                                        zeta_cr=None, o_sticking=inputs.o_sticking), float)


K_EXPLODE_MIN = 1e-20     # [s^-1]: an explosion rate below this (once per 3 Gyr) is negligible (``_explosion_samples``)


def _explosion_samples(c, st, photons, inputs, gaps=None):
    """The Coulomb-explosion rate per grain as samples (radii [cm], rates [s^-1]) for the sink (``_explode``): at the
    area nodes, and with ``Composition.explosion_refine`` also at the charge-table radii (``AreaNodeCharging.node_radii``)
    of the grain bins where it varies too steeply for one node per bin.

    The rate falls steeply with size (a charge threshold at the smallest grains). Refined are the bins whose area node
    explodes (k > ``K_EXPLODE_MIN``), the first bin above them (the threshold can lie between two nodes), and the
    lowest grain bin when its lower edge explodes (one solve there). A cell where nothing explodes pays one solve."""
    k_star = st.explosion_rate(S_max=c.s_max)
    if not c.explosion_refine:
        return st.a, k_star
    gap_of = {} if gaps is None else dict(zip(c.charging.gap_bins.tolist(), np.asarray(gaps, float), strict=True))
    grain = np.arange(c.grid.n_bins) >= c.molecular_bins
    filled = np.asarray(c.N, float) > 0.0
    hot = grain & filled & (np.asarray(k_star, float) > K_EXPLODE_MIN)
    refine = hot.copy()
    refine[1:] |= hot[:-1]
    a_s, k_s = [np.asarray(st.a, float)], [np.asarray(k_star, float)]
    i0 = int(c.molecular_bins)
    if i0 < c.grid.n_bins and filled[i0] and not refine[i0]:
        a_lo = np.array([float(c.grid.a_edges[i0])])
        edge = c.charging.solve_radii(i0, a_lo, photons, inputs.T, inputs.n_e, inputs.ions, inputs.G0_bg,
                                      c_red=inputs.c_photons, gap=gap_of.get(i0))
        k_lo = np.asarray(edge.explosion_rate(S_max=c.s_max), float)
        a_s.append(a_lo); k_s.append(k_lo)
        refine[i0] = bool(k_lo[0] > K_EXPLODE_MIN)
    for i in np.flatnonzero(refine & grain & filled):
        sub = c.charging.solve_radii(i, c.charging.node_radii[i], photons, inputs.T, inputs.n_e, inputs.ions,
                                     inputs.G0_bg, c_red=inputs.c_photons, gap=gap_of.get(int(i)))
        a_s.append(np.asarray(sub.a, float))
        k_s.append(np.asarray(sub.explosion_rate(S_max=c.s_max), float))
    a, k = np.concatenate(a_s), np.concatenate(k_s)
    a, idx = np.unique(a, return_index=True)
    return a, k[idx]


@dataclass
class DisruptionSamples:
    """The disruption law's rates on a composition's radii, for the explosion's sink and the field emission's erosion
    (``_disruption_samples``).

    - ``law``, ``rho``: the law and the grains' bulk density (N = ``disruption.atoms(a, rho, law.m_atom)``);
    - ``a`` [cm, increasing], ``z_top``, ``channel``, ``k`` [s^-1]: the samples and ``ChargeState.disruption_rates``
      there;
    - ``n_first``, ``k_n``: per sample, the first charge and the rates k_n of the steps (``ChargeState.disruption_steps``)
      for every top the radii between its neighbours reach;
    - ``a_min`` [cm]: the lowest grain radius (the molecular bins' top edge); below it no rate.

    ``rate(a, channels)`` is k(a) = k_{Z_top(a)+1}(a): at fixed n log-linear in a between the bracketing samples (constant
    beyond the first and last, labelled), so the steps of Z_top inside a bin are exact at every radius rather than
    smoothed over its samples (CALIMA_GSD_dev studies/explosion_radii_20261208); zero where the channel at a is not in
    ``channels``."""

    law: object
    rho: float
    a: np.ndarray
    z_top: np.ndarray
    channel: np.ndarray
    k: np.ndarray
    n_first: np.ndarray
    k_n: list
    a_min: float

    def __post_init__(self):
        sizes = np.array([v.size for v in self.k_n], dtype=np.int64)
        self._off = np.concatenate([[0], np.cumsum(sizes)[:-1]]) if sizes.size else np.zeros(0, np.int64)
        self._size = sizes
        flat = np.concatenate(self.k_n) if sizes.sum() else np.zeros(1)
        self._lnk = np.log(np.maximum(flat, 1e-300))
        self._la = np.log(self.a)

    def top(self, a):
        """(Z_top, channel) of the law at radii ``a``."""
        from pycalima.models.dust_charge import disruption

        a = np.asarray(a, float)
        return self.law.top(a, disruption.atoms(a, self.rho, self.law.m_atom))

    def has(self, channels) -> bool:
        """True if some sample of a channel in ``channels`` has a rate."""
        return bool(np.any(np.isin(self.channel, channels) & (self.k > 0.0))
                    or any(np.isin(self.channel[j], channels) and v.size and v.max() > 0.0
                           for j, v in enumerate(self.k_n)))

    def _ln_at(self, j, n):
        """ln k_n at samples j (1e-300 where the sample has no rate for n)."""
        idx = n - self.n_first[j]
        ok = (idx >= 0) & (idx < self._size[j])
        return np.where(ok, self._lnk[np.where(ok, self._off[j] + idx, 0)], np.log(1e-300))

    def rate(self, a, channels):
        """k(a) [s^-1] at radii ``a`` (class doc), zero where the channel is not in ``channels`` or a < a_min."""
        a = np.asarray(a, float)
        z, ch = self.top(a)
        n = z.astype(np.int64) + 1
        if self.a.size == 1:
            j0 = j1 = np.zeros(a.shape, np.int64)
            w = np.zeros(a.shape)
        else:
            j0 = np.clip(np.searchsorted(self.a, a, side="right") - 1, 0, self.a.size - 2)
            j1 = j0 + 1
            with np.errstate(divide="ignore"):
                w = np.clip((np.log(a) - self._la[j0]) / (self._la[j1] - self._la[j0]), 0.0, 1.0)
        k = np.exp((1.0 - w) * self._ln_at(j0, n) + w * self._ln_at(j1, n))
        return np.where(np.isin(ch, channels) & (a >= self.a_min), k, 0.0)


class _ISRFChargeState:
    """Lightweight ChargeState-compatible wrapper for compact ``AreaNodeISRF`` precool lookups (CODE B8)."""

    def __init__(self, a, Zmean, Zsigma, Gamma, Lambda, alpha=None):
        self.a = np.asarray(a, float)
        self.Zmean = np.asarray(Zmean, float)
        self.Zsigma = np.asarray(Zsigma, float)
        self.Gamma = np.asarray(Gamma, float)
        self.Lambda = np.asarray(Lambda, float)
        self.alpha = None if alpha is None else np.asarray(alpha, float)
        self.discrete = np.zeros(self.a.size, dtype=bool)
        self.z_top = None
        self._capped = frozenset()

    def _interp(self, y, a):
        return np.interp(np.log(np.asarray(a, float)), np.log(self.a), y)

    def mean_charge(self, a):
        return self._interp(self.Zmean, a)

    def charge_width(self, a):
        return self._interp(self.Zsigma, a)

    def potential_volts(self, a):
        from pycalima.models.dust_charge import rt_group_charging as rg

        a = np.asarray(a, float)
        return self.mean_charge(a) * rg.E2_EV_CM / a

    def charge_points(self, a):
        mu = self.mean_charge(a)
        sg = self.charge_width(a)
        off = np.sqrt(3.0) * np.array([-1.0, 0.0, 1.0])
        return mu[..., None] + sg[..., None] * off, np.array([1.0, 4.0, 1.0]) / 6.0

    def exact_distribution(self, k):
        raise NotImplementedError("_ISRFChargeState does not hold discrete P(Z); use AreaNodeCharging.solve")

    def model_distribution(self, k):
        raise NotImplementedError("_ISRFChargeState does not hold discrete P(Z); use AreaNodeCharging.solve")

    def ion_focusing(self, z_ion=1.0, model=False, cap=None):
        raise NotImplementedError("_ISRFChargeState serves D_z via precool.focus; use AreaNodeCharging.solve")

    def capped(self, z_top):
        raise NotImplementedError("_ISRFChargeState cannot be capped; precool falls back when disruption is active")


def _try_isrf_precool(c, a_star, w, inputs, recombination, gap):
    """CODE B8: try serving ``precool`` from ``c.isrf_table`` when no photo-active local RT photons are present.

    Returns ``(state, expl, heat, cool, rec, focus)`` if every eligibility check passes, else ``None`` to fall back
    to the full ``AreaNodeCharging.solve``."""
    from .charging import M_H, effective_ions

    tbl = c.isrf_table
    if tbl is None:
        return None
    if inputs.G0_bg <= 0.0:
        return None
    if inputs.photons is not None:
        Np = np.asarray(inputs.photons.N, float)
        act = np.ones(Np.size, bool) if inputs.photo_active is None else np.asarray(inputs.photo_active, bool)
        if not bool(np.all((Np <= SMALL_NP) | ~act)):
            return None
    if gap is not None:
        return None
    if c.charging is not None and getattr(c.charging, "recomb_gate", False):
        return None
    if recombination and not tbl.has_alpha:
        return None
    a_arr = np.asarray(a_star, float)
    if a_arr.min() < float(tbl.radii[0]) * (1.0 - 1e-12) or a_arr.max() > float(tbl.radii[-1]) * (1.0 + 1e-12):
        return None
    z_max = max((int(np.flatnonzero(f > 0.0).max()) if np.any(f > 0.0) else 0
                 for f in (inputs.stage_fractions(e) for e in c.atoms_per_gram())), default=0)
    if z_max > 3:
        return None
    if inputs.ions is not None:
        eff = effective_ions(inputs.ions)
        if len(eff) > 1:
            return None
        n_eff = float(eff[0][0])
        if n_eff <= 0.0:
            return None
    else:
        n_eff = float(inputs.n_e)
    nb = a_arr.size
    Zmean = np.empty(nb)
    Zsigma = np.empty(nb)
    Gamma = np.empty(nb)
    Lambda = np.empty(nb)
    D_tab = np.ones((nb, z_max + 1)) if z_max > 0 else None
    alpha = [] if recombination else None
    for i in range(nb):
        res = tbl.lookup(float(a_arr[i]), float(inputs.T), float(inputs.n_e), float(inputs.G0_bg), n_eff=n_eff)
        Zmean[i] = res["Zmean"]
        Zsigma[i] = res["Zsigma"]
        Gamma[i] = res["Gamma"]
        Lambda[i] = res["Lambda"]
        if D_tab is not None:
            # tbl.lookup D is ordered by D_CHARGES = (-1, 1, 2, 3), so z = 1..3 are indices 1..3
            D_tab[i, 1:z_max + 1] = res["D"][1:z_max + 1]
        if recombination:
            alpha.append(res["alpha"])
    # Strict disruption eligibility check: if any grain bin can reach Z_top, fall back to full solve
    law, legacy = c.law()
    rho = float(c.grid.rho)
    mb = int(c.molecular_bins)
    if mb < nb:
        z_lo = law.top(c.grid.a_edges[mb:-1], _atoms(law, c.grid.a_edges[mb:-1], rho))[0]
        if np.any(np.maximum(Zmean[mb:], 0.0) + 15.0 * np.maximum(Zsigma[mb:], 0.5) + 5.0 >= z_lo):
            return None
    alpha_arr = np.asarray(alpha, float) if recombination else None
    st = _ISRFChargeState(a_arr, Zmean, Zsigma, Gamma, Lambda, alpha=alpha_arr)
    if legacy:
        expl = (a_arr, np.zeros(nb))
    else:
        a_min = float(c.grid.a_edges[mb]) if mb < nb else float(c.grid.a_edges[-1])
        z_s, ch_s = law.top(a_arr, _atoms(law, a_arr, rho))
        expl = DisruptionSamples(law, rho, a_arr, z_s, ch_s, np.zeros(nb), np.zeros(nb, np.int64),
                                 [np.zeros(0) for _ in range(nb)], a_min)
    heat = w * Gamma
    cool = w * Lambda
    rec = w[:, None] * alpha_arr if recombination else None
    focus = None if D_tab is None else (a_arr, D_tab)
    return st, expl, heat, cool, rec, focus


def _disruption_samples(c, st, photons, inputs, gaps=None):
    """The disruption law's rates as ``DisruptionSamples``: at the area nodes, and with ``Composition.explosion_refine``
    also at the charge-table radii (``AreaNodeCharging.node_radii``) of the grain bins where they vary too steeply for
    one node per bin; per sample also the rates of every step of Z_top towards its neighbours (``rate``).

    OPT L1+ fast skip-gate: if no grain bin can reach its lower-edge ``Z_top`` within ``15 sigma + 5`` of
    ``max(Zstar, Zmean)``, skips ``disruption_rates``, ``solve_radii`` and ``disruption_steps`` completely and
    returns a zero-rate ``DisruptionSamples``.

    Refined are the filled grain bins whose area node has a rate (k > ``K_EXPLODE_MIN``, either channel), the bin
    above any such node, filled or not, whose filled bins are then refined (the threshold can lie between two nodes;
    the explosion_radii study: with the steps this takes 1e7 K from 48 % N / 20 % M to 3.3 % / 1.0 %), and the lowest
    grain bin when its lower edge has a rate (one solve there)."""
    law, _ = c.law()
    rho = float(c.grid.rho)
    nb = c.grid.n_bins
    mb = int(c.molecular_bins)
    a_min = float(c.grid.a_edges[mb]) if mb < nb else float(c.grid.a_edges[-1])
    z_star = np.array([r.get("Zstar", r["Zmean"]) for r in st.results], dtype=float)
    z_sig = np.maximum(np.asarray(st.Zsigma, float), 0.5)
    z_hi_est = np.maximum(z_star, np.asarray(st.Zmean, float)) + 15.0 * z_sig + 5.0
    if mb < nb:
        z_lo_edges = law.top(c.grid.a_edges[mb:-1], _atoms(law, c.grid.a_edges[mb:-1], rho))[0]
        if not bool(np.any(z_hi_est[mb:] >= z_lo_edges)):
            a_s = np.asarray(st.a, float)
            z_s, ch_s = law.top(a_s, _atoms(law, a_s, rho))
            return DisruptionSamples(law, rho, a_s, z_s, ch_s, np.zeros(a_s.size),
                                     np.zeros(a_s.size, np.int64), [np.zeros(0) for _ in range(a_s.size)], a_min)
    node = st.disruption_rates(law, rho)
    k_star = node["k"]
    grain = np.arange(nb) >= mb
    filled = np.asarray(c.N, float) > 0.0
    states = [(st, np.asarray(st.a, float))]
    if c.explosion_refine:
        gap_of = {} if gaps is None else dict(zip(c.charging.gap_bins.tolist(), np.asarray(gaps, float),
                                                  strict=True))
        lit = grain & (k_star > K_EXPLODE_MIN)
        refine = lit & filled
        refine[1:] |= lit[:-1]
        i0 = mb
        if i0 < nb and filled[i0] and not refine[i0] and z_hi_est[i0] >= z_lo_edges[0]:
            a_lo = np.array([float(c.grid.a_edges[i0])])
            edge = c.charging.solve_radii(i0, a_lo, photons, inputs.T, inputs.n_e, inputs.ions, inputs.G0_bg,
                                          c_red=inputs.c_photons, gap=gap_of.get(i0))
            states.append((edge, a_lo))
            refine[i0] = bool(edge.disruption_rates(law, rho)["k"][0] > K_EXPLODE_MIN)
        for i in np.flatnonzero(refine & grain & filled):
            sub = c.charging.solve_radii(i, c.charging.node_radii[i], photons, inputs.T, inputs.n_e, inputs.ions,
                                         inputs.G0_bg, c_red=inputs.c_photons, gap=gap_of.get(int(i)))
            states.append((sub, np.asarray(sub.a, float)))
    # the samples, sorted and unique (the first state holding a radius gives it), and their neighbours' tops
    a_all = np.concatenate([r for _, r in states])
    src = np.concatenate([np.full(r.size, q) for q, (_, r) in enumerate(states)])
    pos = np.concatenate([np.arange(r.size) for _, r in states])
    a_s, idx = np.unique(a_all, return_index=True)
    src, pos = src[idx], pos[idx]
    z_s, ch_s = law.top(a_s, _atoms(law, a_s, rho))
    ends = np.array([min(a_min, a_s[0]), max(float(c.grid.a_edges[-1]), a_s[-1])])
    z_end = law.top(ends, _atoms(law, ends, rho))[0]
    left = np.concatenate([[z_end[0]], z_s[:-1]]) + 1
    right = np.concatenate([z_s[1:], [z_end[1]]]) + 1
    k_s = np.zeros(a_s.size)
    n_first = np.zeros(a_s.size, np.int64)
    k_n = [None] * a_s.size
    for q, (state, _) in enumerate(states):
        mine = np.flatnonzero(src == q)
        if mine.size == 0:
            continue
        full = state.disruption_rates(law, rho) if q > 0 else node
        lo_n = np.zeros(np.size(state.a), np.int64)
        hi_n = np.full(np.size(state.a), -1, np.int64)            # empty: radii of this state not kept
        lo_n[pos[mine]], hi_n[pos[mine]] = left[mine], right[mine]
        steps = state.disruption_steps(lo_n, hi_n)
        for j in mine:
            k_s[j] = full["k"][pos[j]]
            n_first[j], k_n[j] = steps[pos[j]]
    return DisruptionSamples(law, rho, a_s, z_s, ch_s, k_s, n_first, k_n, a_min)


def _atoms(law, a, rho):
    from pycalima.models.dust_charge import disruption

    return disruption.atoms(a, rho, law.m_atom)


def update(compositions, inputs: CellInputs, pre: Precool | None, dt: float, opt: Options | None = None):
    """Advance every composition over dt [s] (module doc). The compositions' N, M and overflow_M are updated in
    place; returns an ``UpdateResult``.

    Everything a process returns to the gas goes to every element of the composition's formula, stoichiometrically,
    and into each element's ion stages in the existing fractions. If the exchange would take an element other than its
    key below zero (``exchange.StepRejected``), the compositions are restored and the exception propagates: the
    caller retries with a shorter dt, as RTZ halves its substep."""
    from .collisions import collide
    from .sputtering import sputter

    opt = opt or Options()
    inputs = _with_photo_mask(compositions, inputs)         # (F22: the bare fraction's, without a precool)
    unknown = set(opt.processes) - PROCESSES
    if unknown:
        raise ValueError(f"unknown processes {sorted(unknown)}; known: {sorted(PROCESSES)}")
    if "emission" in opt.processes and "explosion" not in opt.processes:
        raise ValueError("'emission' needs 'explosion': RAMSES computes the disruption law's samples, along which the "
                         "field emission erodes, with the Coulomb explosion only, and refuses gsd_field_emission "
                         "without gsd_coulomb_explosion (merged audit CODE C4)")
    gas = dict(inputs.gas)
    for c in compositions:
        missing = sorted(set(c.atoms_per_gram()) - set(gas))
        if missing:
            raise ValueError(f"the cell's gas lacks {missing}, which composition {c.key!r} exchanges")
    before = _element_totals(compositions, gas)
    snapshot = [(c.N, c.M, c.overflow_M, c.cage_N, c.cage_M) for c in compositions]
    duu, shares, keys, folded_m_list, d_st = 0.0, [], [], [], {}
    jump_el = {}                                            # the spikes' jumps per element (RAMSES gsd_jump_el)
    try:
        # Pass 1a: collisions (coupled lockstep collide_multi when cross_shattering=True, else per-chain collide)
        nc = len(compositions)
        work = []
        for k, c in enumerate(compositions):
            passive = c.grid.overflow and not _overflow_active(c, opt.overflow_gate)
            if passive:
                g, N, M = MassGrid(c.grid.m_edges[:-1], c.grid.rho), c.N[:-1].copy(), c.M[:-1].copy()
            else:
                g, N, M = c.grid, c.N.copy(), c.M.copy()
            mb = c.molecular_bins
            mol0, grain0 = c.M[:mb].copy(), float(np.sum(c.M[mb:])) + c.overflow_M
            deposit = opt.top_deposit and not c.grid.overflow
            state = None if pre is None else pre.states[k]
            work.append([g, N, M, mb, mol0, grain0, 0.0, 0.0, deposit, 0.0, state, passive, None, 0.0, 0.0])

        if opt.processes & {"shattering", "coagulation"}:
            if opt.cross_shattering and nc > 1 and "shattering" in opt.processes:
                from .collisions import collide_multi
                from .shattering import CrossShattering

                self_models = [_collisions(c, inputs, opt, work[k][10]) for k, c in enumerate(compositions)]
                cross_models = {}
                for k, ct in enumerate(compositions):
                    st_t = work[k][10]
                    ch_t = _charge_provider(st_t, opt.exact_charges)
                    rv_t = self_models[k].velocity
                    for j, cp in enumerate(compositions):
                        if j == k:
                            continue
                        st_p = work[j][10]
                        ch_p = _charge_provider(st_p, opt.exact_charges)
                        ckey = (ct._collision_key, id(cp.material), _state_token(st_p), cp.molecular_bins, opt.exact_charges)
                        cached = ct._cross_models.get(j)
                        if cached is None or cached[0] != ckey:
                            cm = CrossShattering(
                                ct.material, cp.material, rv_t, charges_target=ch_t, charges_proj=ch_p,
                                law="KT10", alpha_f=opt.alpha_frag,
                                a_frag_min=float(ct.grid.a_edges[0] if ct.a_frag_min is None else ct.a_frag_min),
                                collector=ct.collector, n_speed=opt.n_speed, table_ppd=opt.table_ppd,
                                molecular_bins=ct.molecular_bins, proj_molecular_bins=cp.molecular_bins,
                            )
                            ct._cross_models[j] = (ckey, cm)
                        cross_models[(k, j)] = ct._cross_models[j][1]
                c_res = collide_multi(
                    [work[k][0] for k in range(nc)], [work[k][1] for k in range(nc)],
                    [work[k][2] for k in range(nc)], self_models, cross_models, dt,
                    errmax=opt.errmax, methods=[c.method for c in compositions],
                )
                for k, (c, r) in enumerate(zip(compositions, c_res)):
                    g, deposit = work[k][0], work[k][8]
                    N, M = r["N"], r["M"]
                    if deposit:
                        N, M = _top_deposit(g, N, M, r["overflow_N"], r["overflow_M"])
                    else:
                        work[k][6] += r["overflow_N"]
                        work[k][7] += r["overflow_M"]
                    work[k][1], work[k][2] = N, M
                    _to_gas(gas, d_st, c, r["sink_M"], inputs)
            else:
                for k, c in enumerate(compositions):
                    g, N, M, deposit, state = work[k][0], work[k][1], work[k][2], work[k][8], work[k][10]
                    r = collide(g, N, M, _collisions(c, inputs, opt, state), dt, errmax=opt.errmax, method=c.method)
                    N, M = r["N"], r["M"]
                    if deposit:
                        N, M = _top_deposit(g, N, M, r["overflow_N"], r["overflow_M"])
                    else:
                        work[k][6] += r["overflow_N"]
                        work[k][7] += r["overflow_M"]
                    work[k][1], work[k][2] = N, M
                    _to_gas(gas, d_st, c, r["sink_M"], inputs)

        # Pass 1b: explosion, sputtering/emission, and PAH evolution (CODE D17) per chain
        for k, c in enumerate(compositions):
            g, N, M, mb, mol0, grain0, over_N, over_M, deposit, jump, state, passive, _, _fN, _fM = work[k]
            N_mol0 = np.asarray(c.N, float)[:mb].copy() if mb else None
            M_mol0 = np.asarray(c.M, float)[:mb].copy() if mb else None
            expl = None if pre is None else pre.explosion[k]
            law_on = isinstance(expl, DisruptionSamples)
            if law_on:
                if "explosion" in opt.processes and expl.has(_CATASTROPHIC):
                    N, M, to_gas = _explode(c, g, N, M, expl, dt, opt)
                    _to_gas(gas, d_st, c, to_gas, inputs)
            elif "explosion" in opt.processes and expl is not None and np.any(expl[1] > 0.0):
                N, M, to_gas = _explode(c, g, N, M, expl, dt, opt)
                _to_gas(gas, d_st, c, to_gas, inputs)
            adots = []
            if "sputtering" in opt.processes and c.sputtering is not None:
                adots.append(c.erosion(inputs.T, inputs.n_H, inputs.elements))
            emitting = law_on and "emission" in opt.processes and expl.has(_EMISSION)
            if emitting:
                adots.append(_emission_speed(expl))
            pah_runs = (c.pah_operator is not None and mb > 0 and dt > 0.0 and pre is not None
                        and k < len(pre.pah_states) and pre.pah_states[k] is not None)
            if adots:                                       # one remap for both erosions
                adot_raw = adots[0] if len(adots) == 1 else (lambda a, f=adots[0], h=adots[1]: f(a) + h(a))
                if pah_runs:
                    # PAH sputtering & field emission are handled inside pah_operator.advance (avoid double counting)
                    a_mol_edge = float(g.a_edges[mb])
                    adot = lambda a, f=adot_raw, am=a_mol_edge: np.where(np.asarray(a, float) > am, f(a), 0.0)
                else:
                    adot = adot_raw
                if emitting:
                    N, M, dM, jp = sputter(g, N, M, adot, dt, table_points=EMISSION_TABLE_POINTS, method=c.method,
                                           walk=True, with_jump=True, jump_skip=mb)
                else:
                    N, M, dM, jp = sputter(g, N, M, adot, dt, method=c.method, with_jump=True, jump_skip=mb)
                jump += jp
                _to_gas(gas, d_st, c, dM, inputs)
            if pah_runs:
                # CODE D17: extract net Pass 1a/1b fragment source without double counting
                dN_src = N[:mb] - N_mol0
                dM_src = M[:mb] - M_mol0
                N_base = np.where(dN_src < 0.0, N[:mb], N_mol0)
                M_base = np.where(dM_src < 0.0, M[:mb], M_mol0)
                sN = np.maximum(dN_src, 0.0) / float(dt)
                sM = np.maximum(dM_src, 0.0) / float(dt)
                N_pah, M_pah, dM_pah, _jp_pah, fN_pah, fM_pah = c.pah_operator.advance(
                    N_base, M_base, pre.pah_states[k], dt, source_N=sN, source_M=sM, method=c.method,
                    return_folded=True,
                )
                N = np.concatenate([N_pah, N[mb:]])
                M = np.concatenate([M_pah, M[mb:]])
                work[k][13] += fN_pah
                work[k][14] += fM_pah
                _to_gas(gas, d_st, c, dM_pah, inputs)
            work[k][1], work[k][2], work[k][9] = N, M, jump

        # Pass 2: simultaneous multi-chain exchange (REV-P6) with single CO subtraction (CODE D12)
        if "accretion" in opt.processes:
            ex_idx = [k for k, c in enumerate(compositions) if c.exchanges]
            if ex_idx:
                from .exchange import available_gas, multi_chain_exchange

                avail_all = available_gas(gas, opt.growth, inputs.n_H, inputs.n_CO)
                ex_chains = []
                stages_all = {}
                exchanged_els = set()
                for k in ex_idx:
                    c = compositions[k]
                    g, N, M, _mb, _mol0, _g0, _oN, _oM, _dep, _jp, state, _pas, _key, _fN, _fM = work[k]
                    gas_unchanged = all(
                        np.isclose(gas[e], inputs.gas[e], rtol=1e-12, atol=0.0)
                        for e in c.atoms_per_gram()
                    )
                    pop, key, per_gram, shares_k = _prepare_exchange(
                        c, g, N, M, inputs, pre, k, state, opt.growth, avail_all,
                        use_pre_key=gas_unchanged,
                    )
                    for e in per_gram:
                        exchanged_els.add(e)
                        if e not in stages_all:
                            stages_all[e] = inputs.stage_fractions(e)
                    ex_chains.append((pop, key, per_gram, shares_k))
                res_list, gas_new, d_st_ex = multi_chain_exchange(ex_chains, avail_all, stages_all, inputs.T, dt)
                for e in exchanged_els:                     # the free gas changed; what is in CO did not
                    gas[e] = (gas[e] - avail_all[e]) + gas_new[e]
                for e, dst_e in d_st_ex.items():
                    d_st[e] = d_st.get(e, 0.0) + dst_e
                for k, (pop, *_), res in zip(ex_idx, ex_chains, res_list):
                    w_k = work[k]
                    g, N, M, mb = w_k[0], w_k[1], w_k[2], w_k[3]
                    deposit = w_k[8]
                    N = np.concatenate([N[:mb], pop.N])
                    M = np.concatenate([M[:mb], pop.M])
                    if deposit:
                        N, M = _top_deposit(g, N, M, pop.overflow_N, pop.overflow_M)
                    else:
                        w_k[6] += pop.overflow_N
                        w_k[7] += pop.overflow_M
                    w_k[1], w_k[2] = N, M
                    w_k[9] += res.jump
                    w_k[12] = res.key

        # Pass 3: commit updated states and compute bookkeeping (duu, overflow shares)
        for k, c in enumerate(compositions):
            g, N, M, mb, mol0, grain0, over_N, over_M, _dep, jump, _st, passive, key, fold_N, fold_M = work[k]
            keys.append(key)
            folded_m_list.append(float(fold_M))
            if passive:                                     # the passive overflow bin takes what grew past g
                c.N, c.M = np.append(N, c.N[-1] + over_N), np.append(M, c.M[-1] + over_M)
            else:
                c.N, c.M = N, M
                c.overflow_M += over_M
            c.cage_N += float(fold_N)
            c.cage_M += float(fold_M)
            floor = X_TRACE * min(before[e] / pg for e, pg in c.atoms_per_gram().items()) + 1e-60
            grain1 = float(np.sum(c.M[mb:])) + c.overflow_M
            # without the spikes' jumps, as RAMSES (gsd_chain_duu, the elements' term below; merged audit CODE B1)
            duu = max(duu, abs(grain1 - grain0 + jump) / (grain0 + floor))
            for e, pg in c.atoms_per_gram().items():
                jump_el[e] = jump_el.get(e, 0.0) + jump * pg
            if mb:
                pah_st_k = None if pre is None or k >= len(pre.pah_states) else pre.pah_states[k]
                if pah_st_k is not None:
                    non_stiff = (pah_st_k.k_cat + pah_st_k.k_fold) * float(dt) <= 1.0
                    if np.any(non_stiff):
                        duu = max(duu, float(np.max(np.abs(c.M[:mb][non_stiff] - mol0[non_stiff])
                                                    / (mol0[non_stiff] + floor))))
                else:
                    duu = max(duu, float(np.max(np.abs(c.M[:mb] - mol0) / (mol0 + floor))))
            share = float(c.M[-1] / c.M.sum()) if c.grid.overflow and c.M.sum() > 0 else 0.0
            shares.append(share)
            if share > opt.overflow_warn:
                msg = f"composition {k} ({c.key}): the overflow bin holds {100 * share:.2f} % of the mass"
                if opt.strict:
                    raise RuntimeError(msg)
                warnings.warn(msg, stacklevel=2)
    except StepRejected:
        for c, (N0, M0_, o0, cN0, cM0) in zip(compositions, snapshot):
            c.N, c.M, c.overflow_M, c.cage_N, c.cage_M = N0, M0_, o0, cN0, cM0
        raise
    for e, v in gas.items():
        duu = max(duu, abs(v - jump_el.get(e, 0.0) - inputs.gas.get(e, 0.0)) / max(inputs.gas.get(e, 0.0), 1e-300))
    after = _element_totals(compositions, gas)
    cons = {e: (after[e] - before[e]) / before[e] if before[e] > 0 else 0.0 for e in before}
    return UpdateResult(gas, duu, cons, shares, d_st, keys, folded_m_list)


def _top_deposit(g, N, M, oN, oM):
    """What grew past the top of grid g (oN [cm^-3], oM [g cm^-3]) into its top bin, as RAMSES's gsd_top_deposit:
    N_top, M_top += oN, oM, then N_top raised to M_top over the top edge if the bin's mean mass would pass it (the
    mass exact, the number labelled); nothing without mass (merged audit CODE C1)."""
    if not oM > 0.0:
        return N, M
    N, M = np.array(N, float), np.array(M, float)
    N[-1] += oN
    M[-1] += oM
    N[-1] = max(N[-1], M[-1] / g.m_edges[-1])
    return N, M


def _to_gas(gas, d_st, c, dM, inputs):
    """Mass dM [g cm^-3] returned to the gas: every element of the composition's formula, into its ion stages in the
    existing fractions (as RAMSES returns sputtered mass; labelled)."""
    for e, pg in c.atoms_per_gram().items():
        n = dM * pg
        gas[e] += n
        d_st[e] = d_st.get(e, 0.0) + n * inputs.stage_fractions(e)


def _prepare_exchange(c, g, N, M, inputs, pre, k, state, gopt, avail_all, use_pre_key: bool = True):
    """Build ``(pop, key, per_gram, shares)`` for one composition's grain-bin exchange."""
    from .closures import area_node, pieces, radius_moments
    from .exchange import CellLaw, Population, gd89_shares

    mb, nb = c.molecular_bins, g.n_bins
    gg = MassGrid(g.m_edges[mb:], g.rho)
    Ng, Mg = N[mb:], M[mb:]
    t_d = None if pre is None or k >= len(pre.t_dust) or pre.t_dust[k] is None else pre.t_dust[k][mb:nb]
    T_d = np.full(gg.n_bins, float(inputs.T_d)) if t_d is None else np.asarray(t_d, float).copy()
    per_gram = c.atoms_per_gram()
    avail = {e: avail_all[e] for e in per_gram}
    stages = {e: inputs.stage_fractions(e) for e in per_gram}
    if pre is not None and k < len(pre.focus):
        focus = pre.focus[k]
    else:
        focus = None if state is None else _coulomb_factors(c, state, inputs)
    a_nodes, D = (None, None) if focus is None else (focus[0][mb:nb], focus[1][mb:nb])
    if gopt.law == "gd89":
        if c.ac_processing is not None:
            raise ValueError("Composition.ac_processing requires growth law 'reactants' or 'lebourlot12'")
        model = c.sublimation if c.sublimation is not None else c.grain.sublimation_model("GD89")
        if not np.isclose(model.density_gcm3, g.rho, rtol=1e-6):
            raise ValueError(f"the sublimation model's density ({model.density_gcm3} g/cm3) differs from the "
                             f"grid's ({g.rho} g/cm3)")
        key = model.key_species
        x_n = float(stages[key][0])
        ion = None
        if D is not None and x_n < 1.0:
            la, lf = np.log(a_nodes), np.log(np.maximum(D[:, 1], 1e-300))
            ion = lambda a: np.exp(np.interp(np.log(np.maximum(np.asarray(a, float), 1e-30)), la, lf))  # noqa: E731
        pop = Population(model, gg, Ng.copy(), Mg.copy(), T_d, nucleation=False, method=c.method,
                         neutral_fraction=x_n, ion_focusing=ion,
                         per_gram=per_gram[key])
        area = radius_moments(pieces(gg, Ng, Mg, c.method), 2)
        alpha = model.condensation_alpha(T_d)
        shares = {e: gd89_shares(stages[e], area, alpha, None if D is None else D[:, 1]) for e in per_gram}
    else:
        if c.grain is None or c.grain.growth is None:
            raise ValueError(f"the growth law {gopt.law!r} needs the composition's material record "
                             "(Composition.grain = materials.get_material(...))")
        area = radius_moments(pieces(gg, Ng, Mg, c.method), 2)
        if a_nodes is None:
            a_nodes = area_node(gg, Ng, Mg, c.method)[0]
        if pre is not None and k < len(pre.f_bare) and pre.f_bare[k] is not None:
            f_bare = pre.f_bare[k][mb:nb]
        else:
            f_bare = bare_fraction(c, inputs, T_d, a_bins=a_nodes, area_bins=4.0 * np.pi * area)
        key_override = None
        if use_pre_key and pre is not None and k < len(pre.keys) and pre.keys[k] is not None:
            key_override = pre.keys[k]
        E_extra = None
        allow_eff = False
        if c.ac_processing is not None:
            if "C" not in c.grain.growth.nu:
                raise ValueError(f"Composition.ac_processing only applies to carbon-bearing grains, not {c.grain.name!r}")
            n_hi = inputs.n_H if inputs.n_HI is None else inputs.n_HI
            G0_ac = inputs.G0_bg if inputs.G0 is None else inputs.G0
            dark_ac = (inputs.photons is None and float(G0_ac) <= 0.0) or (inputs.photons is not None and inputs.photon_free)
            photons_cr_ac = (_cr_uv_photon_groups(np.array([6.8]), np.array([13.6]), inputs)
                             if _cr_uv_active(inputs) else None)
            E_extra = c.ac_processing.make_callable(
                a_nodes, f_bare, n_HI=float(n_hi), T_gas=float(inputs.T), photons=inputs.photons,
                G0_bg=float(G0_ac if inputs.photons is None else inputs.G0_bg),
                c_red=float(inputs.c_photons), dark=dark_ac, photons_cr=photons_cr_ac,
            )
            allow_eff = bool(getattr(c.ac_processing, "allow_effective", False))
        law = CellLaw(c.grain, gg, gopt, inputs.T, T_d, avail, stages, area, a_nodes, D=D, f_bare=f_bare,
                      key=key_override, E_extra=E_extra, allow_effective_with_extra_loss=allow_eff)
        pop = Population(law.vapour, gg, Ng.copy(), Mg.copy(), T_d, nucleation=False, method=c.method, law=law)
        key = law.key
        shares = {e: law.shares(e) for e in per_gram}
    return pop, key, per_gram, shares


def _exchange(c, g, N, M, inputs, pre, k, state, dt, gopt, gas):
    """Single-composition exchange helper (kept for backwards compatibility)."""
    from .exchange import available_gas, chain_exchange

    per_gram = c.atoms_per_gram()
    avail = available_gas({e: gas[e] for e in per_gram}, gopt, inputs.n_H, inputs.n_CO)
    stages = {e: inputs.stage_fractions(e) for e in per_gram}
    pop, key, per_gram, shares = _prepare_exchange(c, g, N, M, inputs, pre, k, state, gopt, avail)
    return pop, chain_exchange(pop, key, per_gram, shares, avail, stages, inputs.T, dt), avail


def _overflow_active(c, gate):
    """True if the composition's overflow bin holds more than ``gate`` of its mass."""
    tot = float(np.sum(c.M))
    return tot > 0.0 and c.M[-1] > gate * tot


def _charge_provider(state, exact_charges: bool):
    """Return the charge-point callable for collisions: exact discrete P(Z) when ``exact_charges`` is True and
    available (``ChargeState.collision_charges``), else 3-point Gauss-Hermite (``charge_points``)."""
    if state is None:
        return None
    if exact_charges and hasattr(state, "collision_charges"):
        return state.collision_charges
    return state.charge_points


def _collisions(c, inputs, opt, state):
    """The composition's collision model for the cell's conditions. It is kept while they do not change: its pair
    table is built once per condition, as RAMSES's tables are. A new precool charge state makes a new one."""
    from .shattering import GrainCollisions
    from .velocities import RelativeVelocity

    rel = None if c.pair_rule is None else c.pair_rule.release
    key = (inputs.T, inputs.n_H, inputs.v_turb, inputs.L, inputs.rho_gas, inputs.mu_gas, inputs.x_ion,
           inputs.B, inputs.V_AD, inputs.mhd_gyro, _state_token(state), opt.processes, opt.n_speed, opt.table_ppd,
           opt.alpha_frag, opt.exact_charges, c.collector, rel)
    if c._collision_key != key:
        rv = RelativeVelocity(T=inputs.T, n_H=inputs.n_H, mu=1.4, v_turb=inputs.v_turb, L=inputs.L,
                              charges=_charge_provider(state, opt.exact_charges), rho_gas=inputs.rho_gas,
                              mu_particle=inputs.mu_gas, x_ion=inputs.x_ion,
                              B=inputs.B, V_AD=inputs.V_AD, mhd_gyro=inputs.mhd_gyro)
        c._collision_model = GrainCollisions(
            c.material, rv, law="KT10", alpha_f=opt.alpha_frag, coagulation="coagulation" in opt.processes,
            v_shat=None if "shattering" in opt.processes else 1e30,
            a_frag_min=float(c.grid.a_edges[0] if c.a_frag_min is None else c.a_frag_min),
            collector=c.collector, n_speed=opt.n_speed, table_ppd=opt.table_ppd, threads=opt.threads,
            pair_rule=c.pair_rule)
        c._collision_key = key
    return c._collision_model


def _balanced_temperature(c, inputs, parts, w, a_star, heat, cool):
    """T_d per bin with the grains' energy terms (``precool(grain_energy=True)``): per gram of bin i, (Lambda_i -
    Gamma_i)/M_i and the collisional heating of its area pi w_i a*_i^2, besides the absorbed power."""
    M = np.asarray(c.M, float)
    area = np.pi * w * a_star ** 2
    extra = np.where(M > 0, (np.asarray(cool) - np.asarray(heat)) / np.where(M > 0, M, 1.0), 0.0)

    def heating(i, T):
        h = extra[i]
        if c.collisional_heating is not None and M[i] > 0:
            h += float(c.collisional_heating(inputs, float(area[i]), float(T))) / M[i]
        return h

    return c.optics.dust_temperature(parts["s"], parts["power"], parts["gap"], heating=heating, T_cmb=inputs.T_cmb)


def _optics(c, inputs):
    """(T_d per bin [K], the group absorption kappa_g [cm^-1] per group, the covalent bins' band gaps [eV] or None)
    of a composition with optics (``_optics_parts``)."""
    p = _optics_parts(c, inputs)
    return p["t_d"], p["kappa"], p["gap"]


def _optics_parts(c, inputs):
    """A composition's optics in the cell: the in-bin states s, the absorbed power per gram, T_d per bin [K], the group
    absorption kappa_g [cm^-1] per group, the covalent bins' band gaps [eV] or None.

    Each covalent bin's band gap is the equilibrium of its hydrogen (``hydrogen.equilibrium_gap``): k_UV is Y_CH
    times the 6.8-13.6 eV photons it absorbs per C atom at each band-gap node, and k_H comes from n(H I) and T. Then
    the absorbed power at those gaps gives the temperature that radiates it."""
    from .hydrogen import Y_CH, equilibrium_gap, k_h
    from .optics import state_s

    po = c.optics
    s = state_s(c.grid, c.N, c.M)
    gap = None
    ph_opt = inputs.photons
    if _cr_uv_active(inputs):
        ph_opt = _with_cr_uv_photons(inputs.photons, po.L0, po.L1, inputs, zero_external=False)
    if po.gap is not None:
        if c.hydrogen is None or len(c.hydrogen) != po.gap_bins.size:
            raise ValueError("a composition with covalent bins needs their BinHydrogen (Composition.hydrogen)")
        # (F22: a cell without external photons has no external UV, but local CR-UV still acts when active)
        ph_uv = (_with_cr_uv_photons(inputs.photons, po.L0, po.L1, inputs, zero_external=inputs.photon_free)
                 if _cr_uv_active(inputs) else (None if inputs.photon_free else inputs.photons))
        uv = po.uv_photons(s, ph_uv, inputs.G0_bg, inputs.c_photons) * _M_CARBON   # photons per C per s
        kh = k_h(inputs.n_H if inputs.n_HI is None else inputs.n_HI, inputs.T)
        gap = np.array([equilibrium_gap(bh, Y_CH * np.interp(bh.e_grid, po.gap_nodes, uv[j]), kh)[1]
                        for j, bh in enumerate(c.hydrogen)])
    kg, power, _ = po.absorption(s, ph_opt, inputs.G0_bg, gap, inputs.c_photons)
    return dict(s=s, power=power, gap=gap, t_d=po.dust_temperature(s, power, gap, T_cmb=inputs.T_cmb), kappa=c.M @ kg)


_M_CARBON = 12.011 * 1.66053906660e-24


#: the disruption law's channels (``disruption``): the catastrophic ones (the explosion's sink) and the emission
_CATASTROPHIC = ("th", "f")
_EMISSION = ("em",)
#: the explosion cascade (``_explode``): stop once the fresh fragments landing in bins where they explode (k dt > 1)
#: carry less than this share of the substep's exploded mass, or after CASCADE_MAX generations
CASCADE_TOL = 1e-8
CASCADE_MAX = 100
#: the remap's velocity table with the field emission (``sputtering.sputter``'s table_points; 2000 without it): its
#: rate is a sawtooth in a, one tooth per step of Z_top (0.1 % wide in a at Z_top ~ 500), which 2000 points over the
#: table's 5.6 decades alias by up to 7 % in a bin's mass (graphite, 1e7 K); 20000 keep it within 0.14 % of 2e5 points.
#: The characteristics are walked cell by cell (``sputter(walk=True)``, as RAMSES's gsd_advance): the rate spans hundreds
#: of decades (a sample without a rate gives 1e-300, a subnormal velocity), where the tabled advance's cumulative
#: crossing times overflow and lose the fast cells' times against the slow ones' (CALIMA_GSD_dev
#: studies/disruption_law_b_20261209, RAMSES L2 op 33: whole bins emptied)
EMISSION_TABLE_POINTS = 20000


def _explode(c, g, N, M, expl, dt, opt):
    """Coulomb explosion over dt, a sink per moment (``sinks.sink_per_moment``). With the disruption law
    (``DisruptionSamples``) the rate is k(a) = k_{Z_top(a)+1}(a) where the channel at a is catastrophic ('th', 'f'),
    zero where it is emission ('em', ``_emission_speed``) (``DisruptionSamples.rate``); with ``Composition.s_max`` the
    rate between the samples is taken log-linear in a, and constant beyond the first and last (labelled). It is zero on
    the molecular bins (``Composition.molecular_bins``). Returns (N, M, mass to the gas).

    With ``Options.explosion_route`` 'fragments', each bin's exploded mass becomes a^-alpha fragments from
    ``a_frag_min`` up to the radius of half the exploded grains' mean mass (labelled); fragments below the grid go to
    the gas. With 'gas', all of it goes to the gas.

    With ``Options.explosion_cascade`` the fragments that land in bins where they explode (their own mass-weighted
    k dt > 1) are sunk again with the same rates over the same dt, and their fragments in turn, until those carry less
    than ``CASCADE_TOL`` of the substep's exploded mass (CALIMA_GSD_dev studies/code_review_20261209 P4: otherwise the
    cascade moves one generation per substep, and its transient depends on dt). Where no fragment lands on an
    exploding grain the result is the single pass's, bit for bit."""
    from .sinks import sink_per_moment

    if opt.explosion_route not in ("fragments", "binary", "gas"):
        raise ValueError("explosion_route must be 'fragments', 'binary' or 'gas'")
    if isinstance(expl, DisruptionSamples):
        def k_of_a(a):
            return expl.rate(a, _CATASTROPHIC)
    else:
        la, lk = np.log(expl[0]), np.log(np.maximum(expl[1], 1e-300))

        def k_of_a(a):
            return np.exp(np.interp(np.log(a), la, lk))
    active = np.arange(g.n_bins) >= c.molecular_bins
    N, M, dN, dM = sink_per_moment(g, N, M, k_of_a, dt, c.method, active=active)
    # At k dt ~ 1e-16 or less the surviving number fraction rounds to 1 while the mass fraction does not: mass removed
    # without number, a round-off artefact. It stays in its bin (exact conservation, no 0/0 below).
    lone = (dM > 0.0) & (dN <= 0.0)
    M, dM = np.where(lone, M + dM, M), np.where(lone, 0.0, dM)
    if opt.explosion_route == "gas":
        return N, M, float(dM.sum())
    a_lo = float(g.a_edges[0] if c.a_frag_min is None else c.a_frag_min)
    make_frags = (lambda dn, dm: _binary_fragments(g, dn, dm, a_lo)) if opt.explosion_route == "binary" else (
        lambda dn, dm: _fragments(g, dn, dm, a_lo, opt.alpha_frag))
    parts, to_gas = make_frags(dN, dM)
    if opt.explosion_cascade:
        total = float(dM.sum())
        for _ in range(CASCADE_MAX):
            if not parts:
                break
            fN, fM = np.sum([p[0] for p in parts], axis=0), np.sum([p[1] for p in parts], axis=0)
            sN, sM, xN, xM = sink_per_moment(g, fN, fM, k_of_a, dt, c.method, active=active)
            hot = active & (fM > 0.0) & (sM < math.exp(-1.0) * fM)
            if float(fM[hot].sum()) <= CASCADE_TOL * total:
                break
            # the fragments of the other bins and the survivors of the hot ones stay; the rest explode again
            N, M = N + np.where(hot, sN, fN), M + np.where(hot, sM, fM)
            xN, xM = np.where(hot, xN, 0.0), np.where(hot, xM, 0.0)
            lone = (xM > 0.0) & (xN <= 0.0)
            M, xM = np.where(lone, M + xM, M), np.where(lone, 0.0, xM)
            parts, gas_part = make_frags(xN, xM)
            to_gas += gas_part
    for fN, fM in parts:
        N, M = N + fN, M + fM
    return N, M, to_gas


def _binary_fragments(g, dN, dM, a_lo):
    """CODE D15: symmetric binary fission of exploded grains into two equal-mass daughters (m_f = 0.5 m_bar,
    a_f = a / 2^(1/3)), conserving exact mass and doubling number; daughters below a_lo or the grid go to gas."""
    fN = np.zeros(g.n_bins)
    fM = np.zeros(g.n_bins)
    to_gas = 0.0
    m_lo = max(float(g.m_edges[0]), float(g.mass(a_lo)))
    for i in np.flatnonzero(dM > 0.0):
        if dN[i] <= 0.0:
            to_gas += float(dM[i])
            continue
        m_bar = min(max(float(dM[i] / dN[i]), float(g.m_edges[i])), float(g.m_edges[i + 1]))
        m_f = 0.5 * m_bar
        if m_f < m_lo or m_f > float(g.m_edges[-1]):
            to_gas += float(dM[i])
            continue
        j = int(np.clip(np.searchsorted(g.m_edges, m_f, side="right") - 1, 0, g.n_bins - 1))
        fN[j] += 2.0 * float(dN[i])
        fM[j] += float(dM[i])
    parts = [(fN, fM)] if np.any(fM > 0.0) else []
    return parts, to_gas


def _fragments(g, dN, dM, a_lo, alpha):
    """The fragments of the grains exploded in each bin (dN, dM): a list of the bins' (dN, dM) shares of each bin's
    a^-alpha fragments (``sinks.deposit_power_law``) from a_lo to the radius of half the exploded grains' mean mass, and
    the mass below and above the grid (to the gas)."""
    from .sinks import deposit_power_law

    parts, to_gas = [], 0.0
    for i in np.flatnonzero(dM > 0.0):
        m_bar = min(max(dM[i] / dN[i], g.m_edges[i]), g.m_edges[i + 1])     # the exploded grains' mean mass
        a_hi = float(g.radius(0.5 * m_bar))
        if a_hi <= a_lo:
            to_gas += float(dM[i])
            continue
        fN, fM, below, above = deposit_power_law(g, float(dM[i]), a_lo, a_hi, alpha)
        parts.append((fN, fM))
        to_gas += below + above
    return parts, to_gas


def _emission_speed(expl):
    """da/dt(a) [cm s^-1] of ion field emission (``DisruptionSamples``): -nu_em m_atom R(a) / (4 pi a^2 rho) with
    R(a) = k_{Z_top(a)+1}(a) where the channel at a is 'em' (``disruption.DisruptionLaw.emission_speed``). The
    chain is reflecting at Z_top there, so R is the rate of steps past the top, each shedding nu_em atoms as ions;
    grains keep their number and shrink, an erosion like sputtering's (CALIMA_GSD_dev
    studies/disruption_law_20261208 sec. 2)."""
    def adot(a):
        return expl.law.emission_speed(a, expl.rate(a, _EMISSION), expl.rho)
    return adot


def _element_totals(compositions, gas):
    tot = {e: float(v) for e, v in gas.items()}
    for c in compositions:
        for e, pg in c.atoms_per_gram().items():
            tot[e] = tot.get(e, 0.0) + (float(np.sum(c.M)) + c.overflow_M + c.cage_M) * pg
    return tot
