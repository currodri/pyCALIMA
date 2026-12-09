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
     to a^-alpha fragments (``sinks.deposit_power_law``) or to the gas;
  3. erosion by thermal sputtering (``sputtering.sputter``);
  4. the exchange with the gas (accretion and sublimation, ``exchange.chain_exchange``), last, as the stiffest
     coupling. Its growth law and every option of it are ``Options.growth`` (``exchange.GrowthOptions``; default
     'reactants', decided 2026-11-28). A composition with a material record (``Composition.grain``) exchanges every
     element of its formula, each ion stage of each element with its own Coulomb factor; ``update`` returns the
     per-stage gas changes.

Carbon's molecular bins (``Composition.molecular_bins``) skip the grain explosion and accretion. Their own physics
comes from the PAH operator (J1).

Precool also gives the exchange, per bin, the Coulomb factor D_z of every ion charge z present in the gas at the area
nodes (``Precool.focus``) and the ice-free fraction of the grain surface (``Precool.f_bare``; until the effective ice
model, the Hollenbach+09 coverage of ``exchange.bare_fraction_h09``, computed in ``bare_fraction``, the hook that model
replaces).

These two calls are the whole interface. Their inputs and outputs are plain per-cell quantities, and nothing outside
this module calls the operators below for a cell.

A composition's grid may end in the overflow bin (``grid.MassGrid.with_overflow``, 1-10 um, decided 2026-11-23).
While it holds at most ``Options.overflow_gate`` of the composition's mass it is carried passively: the operators
run on the grid below it, and what grows past that grid's top is added to it. Above the gate it is an ordinary bin.
``update`` reports its share, with a warning above ``Options.overflow_warn`` (``strict``: an error).
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import warnings

import numpy as np

from .exchange import GrowthOptions, StepRejected
from .grid import MassGrid

C_CGS = 2.99792458e10                # [cm/s], the photon rates' default speed of light (``CellInputs.c_red``)
X_TRACE = 1e-6                       # dUU's trace floor in units of the element mass (RAMSES dust_commons x_trace)

#: the processes ``update`` knows; ``Options.processes`` switches them
PROCESSES = frozenset({"shattering", "coagulation", "explosion", "sputtering", "accretion"})


@dataclass
class Composition:
    """One composition's grains in a cell, and what acts on them.

    - ``N`` [cm^-3] and ``M`` [g cm^-3]: per bin of ``grid``.
    - ``key``: the gas element the grains are made of and return to ('C', 'Si'); ``per_gram``: its atoms per gram of
      grains.
    - ``material``: the shattering material (a ``shattering.MATERIALS`` entry, or a ``materials.GrainMaterial``'s
      ``shatter``).
    - ``sputtering``: the ``sputtering.erosion_rate`` material ('graphite', 'silicate'), a callable
      (T, n_H) -> da/dt(a), or None.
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
    - ``s_max``: the tensile strength [erg cm^-3] that sets the Coulomb-explosion charge (``ChargeState.explosion_rate``;
      1e10 for flawed grains, labelled).
    - ``explosion_refine``: the explosion rate, near a step in size (a charge threshold at the smallest grains), is
      also solved at the charge-table radii of the bins near that threshold, so the sink integrates it over their
      profile from more than the area nodes (``precool``). Off: the area nodes only (before 2026-11-28; a bin then
      explodes or not by where its node falls, and the result changed by 3-5 % from 64 to 128 bins).
    - ``overflow_M``: collects the mass that leaves the top of the grid.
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
      (``ChargeState.model_distribution``; the same for a discrete P(Z))."""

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
    s_max: float = 1e10
    explosion_refine: bool = True
    overflow_M: float = 0.0
    grain: object = None
    collisional_heating: Callable | None = None
    focus: str = "exact"
    _erosion: dict = field(default_factory=dict, repr=False)
    _collision_model: object = field(default=None, repr=False)
    _collision_key: tuple = field(default=None, repr=False)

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

    @property
    def exchanges(self) -> bool:
        """True if the composition takes part in the exchange (accretion and sublimation)."""
        return self.sublimation is not None or self.grain is not None

    def erosion(self, T, n_H) -> Callable:
        """The thermal sputtering da/dt(a) [cm/s] at (T, n_H), cached per cell condition."""
        from .sputtering import erosion_rate

        key = (float(T), float(n_H))
        if key not in self._erosion:
            self._erosion[key] = (self.sputtering(T, n_H) if callable(self.sputtering)
                                  else erosion_rate(self.sputtering, T, n_H, rho=self.grid.rho))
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
      in the dust temperature (review P1, 2026-12-09). None: no CMB."""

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
    explosion_route: str = "fragments"   # 'fragments' (decided 2026-11-23) or 'gas'
    overflow_gate: float = 1e-6          # the overflow bin is passive at or below this share of the mass
    overflow_warn: float = 0.01          # warn above this share
    strict: bool = False                 # raise instead of warning
    growth: GrowthOptions = field(default_factory=GrowthOptions)   # the growth law and its options


@dataclass
class Precool:
    """What precool gives the gas and the update, per composition (lists in the order of the compositions):
    - heating and cooling [erg s^-1 cm^-3] per bin;
    - the charge state on the area nodes (``charging.ChargeState``, or None for neutral grains);
    - the bins' weights w = int a^2 dN / a*^2 [cm^-3];
    - the grain area per unit volume [cm^2 cm^-3] per bin;
    - the Coulomb-explosion rate per grain [s^-1] at each bin's area node, as (a*, k), or None for neutral grains;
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
      (trace_reference_masses, with the element totals at the start);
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


def precool(compositions, inputs: CellInputs, recombination: bool = False, grain_energy: bool = False,
            growth=None) -> Precool:
    """The dust at the substep's start, for the gas and the update (module doc).

    For a composition with a charging model, there is one charge solve per bin at its area node
    (``charging.AreaNodeCharging``). The heating is Gamma_i = w_i Gamma(a*_i) and the cooling
    Lambda_i = w_i (Lambda + Lambda_auto)(a*_i). Without a charging model the grains are neutral: no heating or
    cooling. The grain area pi int a^2 dN per bin is always given. The explosion rate is computed at each area node
    with the composition's tensile strength (``Composition.s_max``), and with ``Composition.explosion_refine`` also
    at the table radii of the bins near the threshold (``_explosion_samples``). For the exchange it gives the Coulomb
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
    other ions unscaled). The law 'gd89' (mirror-only) and compositions without growth data are left unscaled."""
    from .charging import PhotonGroups
    from .closures import area_node

    out = Precool([], [], [], [], [], [])
    for c in compositions:
        a_star, w = area_node(c.grid, c.N, c.M, c.method)
        st, expl, focus, rec = None, None, None, None
        parts = _optics_parts(c, inputs) if c.optics is not None else None
        t_d, kap, gap = (None, None, None) if parts is None else (parts["t_d"], parts["kappa"], parts["gap"])
        heat, cool = np.zeros(c.grid.n_bins), np.zeros(c.grid.n_bins)
        if c.charging is not None:
            ph = inputs.photons
            if ph is None:
                L0, L1 = c.charging.L0, c.charging.L1
                ph = PhotonGroups(L0, L1, np.zeros(L0.size), np.sqrt(L0 * L1))
            gaps = None
            if gap is not None and c.charging.gap_bins.size:
                if not np.array_equal(c.charging.gap_bins, c.optics.gap_bins):
                    raise ValueError("the charging's covalent bins differ from the optics'")
                gaps = gap
            st, w = c.charging.solve(c.N, c.M, ph, inputs.T, inputs.n_e, inputs.ions, inputs.G0_bg,
                                     c_red=inputs.c_photons, gaps=gaps, recomb="cell" if recombination else None)
            heat = w * st.Gamma
            if recombination:
                rec = w[:, None] * st.alpha
            cool = w * np.array([r["Lambda"] + r["Lambda_auto"] for r in st.results])
            expl = _explosion_samples(c, st, ph, inputs, gaps)
            focus = _coulomb_factors(c, st, inputs)
        if grain_energy and parts is not None:
            t_d = _balanced_temperature(c, inputs, parts, w, a_star, heat, cool)
        t_bins = np.full(c.grid.n_bins, float(inputs.T_d)) if t_d is None else np.asarray(t_d, float)
        f_bare = bare_fraction(c, inputs, t_bins)
        if rec is not None and growth is not None:
            rec = rec * release_fraction(c, inputs, growth, t_bins, f_bare)
        for lst, v in ((out.heating, heat), (out.cooling, cool), (out.states, st), (out.weights, w),
                       (out.area, np.pi * w * a_star ** 2), (out.explosion, expl), (out.t_dust, t_d),
                       (out.absorption, kap), (out.e_gap, gap), (out.focus, focus), (out.f_bare, f_bare),
                       (out.recombination, rec)):
            lst.append(v)
    return out


def release_fraction(c, inputs, growth, t_d, f_bare):
    """Per bin and ``rt_group_charging.RECOMB_IONS`` ion, the fraction of the ion's grain collisions that do not stick
    (``precool``'s ``growth``): 1 - alpha s on the grain bins for the elements of the composition's formula
    (``exchange.growth_stick``), 1 elsewhere, and 1 throughout under 'gd89' or without growth data."""
    from ..models.dust_charge.rt_group_charging import RECOMB_IONS
    from .exchange import growth_stick

    rel = np.ones((c.grid.n_bins, len(RECOMB_IONS)))
    if growth.law == "gd89" or c.grain is None or c.grain.growth is None:
        return rel
    mb = c.molecular_bins
    stick = growth_stick(c.grain, growth, float(inputs.T), np.asarray(t_d, float)[mb:], np.asarray(f_bare, float)[mb:])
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


def bare_fraction(c, inputs, t_d):
    """The ice-free fraction of each bin's grain surface [0-1], for the exchange's ice factor. Until the effective ice
    model (Phase 2b, I2) replaces this hook it is the Hollenbach+09 coverage of RAMSES's routine
    (``exchange.bare_fraction_h09``) at each bin's T_d, from the gas O not in CO, the gas temperature and the local
    field (``CellInputs.G0``, else ``G0_bg``). Without O in ``gas`` there is no ice (f_bare = 1)."""
    from .exchange import bare_fraction_h09

    n_O = max(float(inputs.gas.get("O", 0.0)) - float(inputs.n_CO or 0.0), 0.0)
    G0 = inputs.G0_bg if inputs.G0 is None else inputs.G0
    return np.asarray(bare_fraction_h09(n_O, float(inputs.T), float(G0), np.asarray(t_d, float)), float)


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
    unknown = set(opt.processes) - PROCESSES
    if unknown:
        raise ValueError(f"unknown processes {sorted(unknown)}; known: {sorted(PROCESSES)}")
    gas = dict(inputs.gas)
    for c in compositions:
        missing = sorted(set(c.atoms_per_gram()) - set(gas))
        if missing:
            raise ValueError(f"the cell's gas lacks {missing}, which composition {c.key!r} exchanges")
    before = _element_totals(compositions, gas)
    snapshot = [(c.N, c.M, c.overflow_M) for c in compositions]
    duu, shares, keys, d_st = 0.0, [], [], {}
    try:
        for k, c in enumerate(compositions):
            passive = c.grid.overflow and not _overflow_active(c, opt.overflow_gate)
            if passive:
                g, N, M = MassGrid(c.grid.m_edges[:-1], c.grid.rho), c.N[:-1].copy(), c.M[:-1].copy()
            else:
                g, N, M = c.grid, c.N.copy(), c.M.copy()
            mb = c.molecular_bins
            mol0, grain0 = c.M[:mb].copy(), float(np.sum(c.M[mb:])) + c.overflow_M
            over_N, over_M = 0.0, 0.0                       # grown past g's top this substep
            state = None if pre is None else pre.states[k]
            if opt.processes & {"shattering", "coagulation"}:
                r = collide(g, N, M, _collisions(c, inputs, opt, state), dt, errmax=opt.errmax, method=c.method)
                N, M = r["N"], r["M"]
                over_N, over_M = over_N + r["overflow_N"], over_M + r["overflow_M"]
                _to_gas(gas, d_st, c, r["sink_M"], inputs)
            expl = None if pre is None else pre.explosion[k]
            if "explosion" in opt.processes and expl is not None and np.any(expl[1] > 0.0):
                N, M, to_gas = _explode(c, g, N, M, expl, dt, opt)
                _to_gas(gas, d_st, c, to_gas, inputs)
            if "sputtering" in opt.processes and c.sputtering is not None:
                N, M, dM = sputter(g, N, M, c.erosion(inputs.T, inputs.n_H), dt, method=c.method)
                _to_gas(gas, d_st, c, dM, inputs)
            key = None
            if "accretion" in opt.processes and c.exchanges:
                pop, res, avail = _exchange(c, g, N, M, inputs, pre, k, state, dt, opt.growth, gas)
                N, M = np.concatenate([N[:mb], pop.N]), np.concatenate([M[:mb], pop.M])
                over_N, over_M = over_N + pop.overflow_N, over_M + pop.overflow_M
                for e, v in res.gas.items():                # the free gas changed; what is in CO did not
                    gas[e] = (gas[e] - avail[e]) + v
                    d_st[e] = d_st.get(e, 0.0) + res.d_stages[e]
                key = res.key
            keys.append(key)
            if passive:                                     # the passive overflow bin takes what grew past g
                c.N, c.M = np.append(N, c.N[-1] + over_N), np.append(M, c.M[-1] + over_M)
            else:
                c.N, c.M = N, M
                c.overflow_M += over_M
            floor = X_TRACE * min(before[e] / pg for e, pg in c.atoms_per_gram().items()) + 1e-60
            grain1 = float(np.sum(c.M[mb:])) + c.overflow_M
            duu = max(duu, abs(grain1 - grain0) / (grain0 + floor))
            if mb:
                duu = max(duu, float(np.max(np.abs(c.M[:mb] - mol0) / (mol0 + floor))))
            share = float(c.M[-1] / c.M.sum()) if c.grid.overflow and c.M.sum() > 0 else 0.0
            shares.append(share)
            if share > opt.overflow_warn:
                msg = f"composition {k} ({c.key}): the overflow bin holds {100 * share:.2f} % of the mass"
                if opt.strict:
                    raise RuntimeError(msg)
                warnings.warn(msg, stacklevel=2)
    except StepRejected:
        for c, (N0, M0_, o0) in zip(compositions, snapshot):
            c.N, c.M, c.overflow_M = N0, M0_, o0
        raise
    for e, v in gas.items():
        duu = max(duu, abs(v - inputs.gas.get(e, 0.0)) / max(inputs.gas.get(e, 0.0), 1e-300))
    after = _element_totals(compositions, gas)
    cons = {e: (after[e] - before[e]) / before[e] if before[e] > 0 else 0.0 for e in before}
    return UpdateResult(gas, duu, cons, shares, d_st, keys)


def _to_gas(gas, d_st, c, dM, inputs):
    """Mass dM [g cm^-3] returned to the gas: every element of the composition's formula, into its ion stages in the
    existing fractions (as RAMSES returns sputtered mass; labelled)."""
    for e, pg in c.atoms_per_gram().items():
        n = dM * pg
        gas[e] += n
        d_st[e] = d_st.get(e, 0.0) + n * inputs.stage_fractions(e)


def _exchange(c, g, N, M, inputs, pre, k, state, dt, gopt, gas):
    """The composition's exchange (accretion and sublimation) on its grain bins (above ``molecular_bins``), with the
    growth law of ``gopt`` (``exchange.GrowthOptions``): (the ``exchange.Population`` after the step, the
    ``exchange.ChainResult``, the gas that was available to growth).

    The gas available to growth excludes the carbon in CO (``exchange.available_gas``). Precool's Coulomb factors and
    bare fractions are taken at its area nodes; for a precool built by hand the state's factors are computed here, and
    the bare fraction from the inputs.

    The 'gd89' law is ``exchange.Population`` as before: the sublimation model's key species and unit, its neutral
    fraction from the key's stages and every ion focused as +1. Its model must have the grains' density (another
    density would scale the uptake by the density ratio while the mass bookkeeping still balances), so another raises;
    ``materials.get_material(...).sublimation_model()`` gives the matching model."""
    from .closures import area_node, pieces, radius_moments
    from .exchange import CellLaw, Population, available_gas, chain_exchange, gd89_shares

    mb, nb = c.molecular_bins, g.n_bins
    gg = MassGrid(g.m_edges[mb:], g.rho)
    Ng, Mg = N[mb:], M[mb:]
    t_d = None if pre is None or k >= len(pre.t_dust) or pre.t_dust[k] is None else pre.t_dust[k][mb:nb]
    T_d = np.full(gg.n_bins, float(inputs.T_d)) if t_d is None else np.asarray(t_d, float).copy()
    per_gram = c.atoms_per_gram()
    avail = available_gas({e: gas[e] for e in per_gram}, gopt, inputs.n_H, inputs.n_CO)
    stages = {e: inputs.stage_fractions(e) for e in per_gram}
    if pre is not None and k < len(pre.focus):
        focus = pre.focus[k]
    else:
        focus = None if state is None else _coulomb_factors(c, state, inputs)
    a_nodes, D = (None, None) if focus is None else (focus[0][mb:nb], focus[1][mb:nb])
    if gopt.law == "gd89":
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
            f_bare = bare_fraction(c, inputs, T_d)
        law = CellLaw(c.grain, gg, gopt, inputs.T, T_d, avail, stages, area, a_nodes, D=D, f_bare=f_bare)
        pop = Population(law.vapour, gg, Ng.copy(), Mg.copy(), T_d, nucleation=False, method=c.method, law=law)
        key = law.key
        shares = {e: law.shares(e) for e in per_gram}
    return pop, chain_exchange(pop, key, per_gram, shares, avail, stages, inputs.T, dt), avail


def _overflow_active(c, gate):
    """True if the composition's overflow bin holds more than ``gate`` of its mass."""
    tot = float(np.sum(c.M))
    return tot > 0.0 and c.M[-1] > gate * tot


def _collisions(c, inputs, opt, state):
    """The composition's collision model for the cell's conditions. It is kept while they do not change: its pair
    table is built once per condition, as RAMSES's tables are. A new precool charge state makes a new one."""
    from .shattering import GrainCollisions
    from .velocities import RelativeVelocity

    key = (inputs.T, inputs.n_H, inputs.v_turb, inputs.L, inputs.rho_gas, inputs.mu_gas, inputs.x_ion, id(state),
           opt.processes, opt.n_speed, opt.table_ppd, opt.alpha_frag)
    if c._collision_key != key:
        rv = RelativeVelocity(T=inputs.T, n_H=inputs.n_H, mu=1.4, v_turb=inputs.v_turb, L=inputs.L,
                              charges=None if state is None else state.charge_points, rho_gas=inputs.rho_gas,
                              mu_particle=inputs.mu_gas, x_ion=inputs.x_ion)
        c._collision_model = GrainCollisions(
            c.material, rv, law="KT10", alpha_f=opt.alpha_frag, coagulation="coagulation" in opt.processes,
            v_shat=None if "shattering" in opt.processes else 1e30,
            a_frag_min=float(c.grid.a_edges[0] if c.a_frag_min is None else c.a_frag_min), collector="remove",
            n_speed=opt.n_speed, table_ppd=opt.table_ppd, threads=opt.threads, pair_rule=c.pair_rule)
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
    if po.gap is not None:
        if c.hydrogen is None or len(c.hydrogen) != po.gap_bins.size:
            raise ValueError("a composition with covalent bins needs their BinHydrogen (Composition.hydrogen)")
        uv = po.uv_photons(s, inputs.photons, inputs.G0_bg, inputs.c_photons) * _M_CARBON   # photons per C per s
        kh = k_h(inputs.n_H if inputs.n_HI is None else inputs.n_HI, inputs.T)
        gap = np.array([equilibrium_gap(bh, Y_CH * np.interp(bh.e_grid, po.gap_nodes, uv[j]), kh)[1]
                        for j, bh in enumerate(c.hydrogen)])
    kg, power, _ = po.absorption(s, inputs.photons, inputs.G0_bg, gap, inputs.c_photons)
    return dict(s=s, power=power, gap=gap, t_d=po.dust_temperature(s, power, gap, T_cmb=inputs.T_cmb), kappa=c.M @ kg)


_M_CARBON = 12.011 * 1.66053906660e-24


def _explode(c, g, N, M, expl, dt, opt):
    """Coulomb explosion over dt, a sink per moment (``sinks.sink_per_moment``). The rate between the area nodes is
    taken log-linear in a, and constant beyond the first and last nodes (labelled). It is zero on the molecular bins
    (``Composition.molecular_bins``). Returns (N, M, mass to the gas).

    With ``Options.explosion_route`` 'fragments', each bin's exploded mass becomes a^-alpha fragments from
    ``a_frag_min`` up to the radius of half the exploded grains' mean mass (labelled); fragments below the grid go to
    the gas. With 'gas', all of it goes to the gas."""
    from .sinks import deposit_power_law, sink_per_moment

    if opt.explosion_route not in ("fragments", "gas"):
        raise ValueError("explosion_route must be 'fragments' or 'gas'")
    la, lk = np.log(expl[0]), np.log(np.maximum(expl[1], 1e-300))
    N, M, dN, dM = sink_per_moment(g, N, M, lambda a: np.exp(np.interp(np.log(a), la, lk)), dt, c.method,
                                   active=np.arange(g.n_bins) >= c.molecular_bins)
    # At k dt ~ 1e-16 or less the surviving number fraction rounds to 1 while the mass fraction does not: mass removed
    # without number, a round-off artefact. It stays in its bin (exact conservation, no 0/0 below).
    lone = (dM > 0.0) & (dN <= 0.0)
    M, dM = np.where(lone, M + dM, M), np.where(lone, 0.0, dM)
    if opt.explosion_route == "gas":
        return N, M, float(dM.sum())
    a_lo = float(g.a_edges[0] if c.a_frag_min is None else c.a_frag_min)
    to_gas = 0.0
    for i in np.flatnonzero(dM > 0.0):
        m_bar = min(max(dM[i] / dN[i], g.m_edges[i]), g.m_edges[i + 1])     # the exploded grains' mean mass
        a_hi = float(g.radius(0.5 * m_bar))
        if a_hi <= a_lo:
            to_gas += float(dM[i])
            continue
        fN, fM, below, above = deposit_power_law(g, float(dM[i]), a_lo, a_hi, opt.alpha_frag)
        N, M = N + fN, M + fM
        to_gas += below + above
    return N, M, to_gas


def _element_totals(compositions, gas):
    tot = {e: float(v) for e, v in gas.items()}
    for c in compositions:
        for e, pg in c.atoms_per_gram().items():
            tot[e] = tot.get(e, 0.0) + (float(np.sum(c.M)) + c.overflow_M) * pg
    return tot
