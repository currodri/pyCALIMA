"""Gas-grain exchange: recondensation, sublimation and nucleation on the GSD.

For a population of one material (a ``sublimation_kinetics`` model), grains
of radius a at dust temperature T_d(a) change size as

    da/dt = alpha(T_d) V_unit n_X v_X(T_gas) / (4 k)            (condensation)
          - V_unit J_bulk(T_d) exp(theta N^-1/3 / T_d) [f_corr(a, T_d)]
                                                               (sublimation)

with X the key species (k per unit), V_unit the volume per evaporating
unit, J_bulk the dataset's bulk evaporation flux and theta the GD89
small-grain (Kelvin) term for N units in the grain. This is the per-grain
form of ``dust_sublimation.saturated_key_density``: da/dt = 0 at
n_X = n_sat(a, T_d).

The GD89 microcanonical factor f_corr is off by default
(``microcanonical=False``). It describes isolated, stochastically heated
grains: at a fixed T_d it vanishes for clusters whose thermal energy is
below the binding energy, which would freeze tens-of-atoms clusters in
place, and the steady-state nucleation rate assumes canonical evaporation
with the same Kelvin term, so canonical rates keep the two consistent.
Switch it on together with a P(T) treatment of the smallest grains.
``kelvin=False`` drops the small-grain term from growth and evaporation (it
still sets the nucleation barrier), as in the growth law of Nozawa & Kozasa
(2013, eq. 2).

New grains form by steady-state nucleation (``steady_state_nucleation_rate``)
and are laid along their growth characteristic (``remap.inject``) from the
injection size, or the bottom of the grid if smaller. With the Kelvin term
that size is n* + 3 n*^(2/3) / mu^(1/2) monomers, where Delta G has fallen
by kT below the barrier (the Zeldovich width): J_s already counts the
clusters that cross the barrier, and at n* itself da/dt = 0, so grains
injected there would stall while nucleation continued. Without it
(``kelvin=False``) grains start at n*, as in NK13's steady model.

``exchange_step`` advances all populations sharing a key species over dt
with the gas density held at its end-of-step value n (backward Euler in the
gas): n is the root of n + X_dust(n) = X_total, which is monotone in n, so
the step is stable for any dt and keeps n >= 0, and the gas is then set to
X_total - X_dust so that every key element is conserved to round-off.

The growth law of the per-cell operator (``cell``; decided 2026-11-28) is
chosen with ``GrowthOptions``, whose every field is a run-time option with the
decided default:

- ``law``: 'reactants' (default), the law of poptrans's growth rewrite: per
  grain da/dt = n_k G_k(a) - E(a), with the formula's key element k chosen per
  cell by the least area-weighted arrival per stoichiometric unit,
  G_k = (V_F / nu_k) alpha_k s_ice v_k sum_z x_k,z D_z(a) / 4 over the ion
  stages z of k (each with its Coulomb factor D_z at the grains' charge), and
  E the laboratory sublimation with the Kelvin term, per formula unit (each
  evaporated unit takes one formula unit V_F of the grain: the user's decision
  of 2026-12-10, review P5); 'lebourlot12', RAMSES's
  classic law (Le Bourlot+12 S(T) x the ice factor, the element totals,
  RAMSES's flux rule for the key, the rate cap); 'gd89', the law above
  (``Population``) for parity.
- ``sticking``: the low-T_d sticking of 'reactants': 'esmerian26' (default,
  per element, ``materials.esmerian26_sticking``), 'unity', 'constant'
  (``alpha``) or 'lebourlot12'. Above ``GrowthData.T_lo`` it ramps to the
  vapour's evaporation coefficient (detailed balance).
- ``ice``: 'bare' (growth on the ice-free surface only, the Hollenbach+09
  coverage, s_ice,0 = 0), 'lebourlot12' (RAMSES's S_ice with its 0.1 floor) or
  'none'; by default the law's own.
- ``co``: carbon in CO is not available to growth: 'auto' (the cell's n_CO if
  given, else the Dubois+24 cut), 'cell', 'dubois' or 'none'.
- ``cap``: the classic law's rate cap.

``CellLaw`` evaluates 'reactants' and 'lebourlot12' for one composition in
one cell: every per-bin quantity once, G_k at the bins' area nodes, and G_k
and E cached on the velocity table, as RAMSES will cache them per substep.
The sublimation is skipped where every bin's T_d lies below
``sublimation_gate`` (a 1 nm grain then needs over 10 Gyr to sublimate).
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
from scipy.optimize import brentq

from pycalima.models.dust_radiation import dust_sublimation as ds

from .grid import MassGrid
from .closures import pieces, resolve
from .pl2m import BinProfile
from .remap import advance, inject, remap, spike_jump, trajectory, velocity_table

_KB = 1.380649e-16
_AMU = 1.66053906660e-24


@dataclass
class Population:
    """Grains of one material on its own mass grid.

    ``model`` is a ``sublimation_kinetics.SublimationModel``; ``T_d`` the dust
    temperature per bin [K]; ``T_cluster`` the temperature of nucleating
    clusters (default: the smallest bin's T_d). ``overflow_N/M`` collect
    grains grown past the top of the grid. ``neutral_fraction`` of the key
    species is neutral: only it nucleates, and if ``ion_focusing(a)`` (the
    ion Coulomb factor, ``charging.ChargeState.ion_focusing_of``) is given
    the ionised rest accretes with that factor (else all of it at the
    geometric rate, as before). ``method`` selects the in-bin closure of the
    remap (``closures``; None: ``closures.DEFAULT_METHOD``).

    ``law`` (a ``CellLaw``) replaces the velocity above by the law's
    n G(a) - E(a), cached on the velocity table; such a population does not
    nucleate. ``per_gram`` overrides the key atoms per gram of grains (the
    grains' formula, when it differs from the model's unit).
    """

    model: object
    grid: MassGrid
    N: np.ndarray
    M: np.ndarray
    T_d: np.ndarray
    T_cluster: Optional[float] = None
    nucleation: bool = True
    neutral_fraction: float = 1.0
    ion_focusing: Optional[object] = None
    overflow_N: float = 0.0
    overflow_M: float = 0.0
    table_points: int = 2000
    microcanonical: bool = False
    kelvin: bool = True
    method: object = None
    law: object = None
    per_gram: Optional[float] = None
    _fcorr: tuple = field(default=None, repr=False)
    _profile: tuple = field(default=None, repr=False)
    _n_root: float = field(default=None, repr=False)

    @classmethod
    def empty(cls, model, a_min_cm, a_max_cm, bins_per_mass_decade, T_d=1000.0, **kw):
        grid = MassGrid.from_radii(a_min_cm, a_max_cm, bins_per_mass_decade, model.density_gcm3)
        nb = grid.n_bins
        return cls(model, grid, np.zeros(nb), np.zeros(nb),
                   np.full(nb, float(T_d)) if np.isscalar(T_d) else np.asarray(T_d, float), **kw)

    @property
    def key_atoms_per_gram(self) -> float:
        if self.per_gram is not None:
            return self.per_gram
        if self.law is not None:
            return self.law.per_gram_key
        return self.model.key_per_unit / (self.model.unit_mass_amu * _AMU)

    def key_atoms(self) -> float:
        """Key-species atoms locked in these grains [cm^-3]."""
        return (self.M.sum() + self.overflow_M) * self.key_atoms_per_gram

    # -- size-space velocity ---------------------------------------------------
    def temperature_of_radius(self, a):
        la = np.log(self.grid.a_centres)
        return np.interp(np.log(np.maximum(a, 1e-30)), la, self.T_d)

    def _correction_table(self):
        """f_corr on a log-a table at T_d(a); computed once per T_d."""
        key = tuple(np.round(self.T_d, 6))
        if self._fcorr is not None and self._fcorr[0] == key:
            return self._fcorr[1], self._fcorr[2]
        a_tab = np.geomspace(self.grid.a_edges[0] * 0.3, self.grid.a_edges[-1], 240)
        T_tab = self.temperature_of_radius(a_tab)
        f_tab = np.array([float(ds.correction_factor(self.model, a, T))
                          for a, T in zip(a_tab, T_tab)])
        self._fcorr = (key, np.log(a_tab), f_tab)
        return np.log(a_tab), f_tab

    def adot(self, n_key, T_gas):
        """Vectorised da/dt(a) [cm s^-1] for key-species density n_key [cm^-3]."""
        if self.law is not None:
            return lambda a: self.law.rate(n_key, a)
        m = self.model
        V = m.unit_volume_cm3
        m_X = m.key_mass_amu * _AMU
        v_X = np.sqrt(8.0 * _KB * T_gas / (np.pi * m_X))
        la_tab, f_tab = self._correction_table() if self.microcanonical else (None, None)

        def rate(a):
            a = np.asarray(a, float)
            T = self.temperature_of_radius(a)
            # neutrals arrive at the geometric rate, ions with the Coulomb
            # factor <J~> of the grains' charge distribution (charging.ChargeState)
            x_n = self.neutral_fraction
            coul = 1.0 if self.ion_focusing is None else x_n + (1.0 - x_n) * self.ion_focusing(a)
            grow = m.condensation_alpha(T) * V * n_key * v_X * coul / (4.0 * m.key_per_unit)
            # the Kelvin term of a cluster of N units, held at N = 1 below one unit (a radius smaller than one
            # monomer holds no smaller cluster; as poptrans, 2026-11-24)
            N_units = np.maximum((4.0 / 3.0) * np.pi * np.maximum(a, 1e-30) ** 3 / V, 1.0)
            kelvin = (np.exp(np.minimum(m.theta * N_units ** (-1.0 / 3.0) / T, 700.0))
                  if self.kelvin else 1.0)
            fcorr = (np.interp(np.log(np.maximum(a, 1e-30)), la_tab, f_tab)
                     if la_tab is not None else 1.0)
            return grow - V * m.flux(T) * kelvin * fcorr

        return rate

    # -- one step at fixed gas ---------------------------------------------------
    def advanced(self, n_key, T_gas, dt, nucleate=True):
        """(N, M, overflow_N, overflow_M, born) after dt at fixed gas n_key (no
        mutation); ``born`` is the number nucleated in the step."""
        lo, hi = self.grid.a_edges[0] * 0.3, self.grid.a_edges[-1] * 3.0
        if self.law is not None:
            table = self.law.table(n_key, lo, hi, self.table_points)
        else:
            rate = self.adot(n_key, T_gas)
            table = velocity_table(rate, lo, hi, self.table_points)
        meth = resolve(self.method)
        # the reconstruction of (N, M) is the same for every gas density the root finder tries
        if (self._profile is None or self._profile[0] is not self.N or self._profile[1] is not self.M
                or self._profile[3] != meth):
            prof = (BinProfile(self.grid, self.N, self.M) if meth.closure == "pl2m"
                    else pieces(self.grid, self.N, self.M, meth))
            self._profile = (self.N, self.M, prof, meth)
        N1, M1, _lost, oN, oM = remap(self.grid, self.N, self.M,
                                      lambda a: advance(table, a, dt),
                                      profile=self._profile[2], method=meth)
        born = 0.0
        if nucleate and self.nucleation and self.law is None and n_key > 0.0:
            T_c = self.T_cluster if self.T_cluster is not None else float(self.T_d[0])
            J, n_star = ds.steady_state_nucleation_rate(
                self.model, self.neutral_fraction * n_key, T_c, T_gas)
            if J > 0.0 and np.isfinite(n_star):
                kpu = self.model.key_per_unit
                V_mon = self.model.unit_volume_cm3 / kpu
                n_inj = max(n_star, 1.0)
                if self.kelvin:
                    # past the barrier top by the Zeldovich width, where
                    # Delta G has fallen by kT: there the drift carries the
                    # grains on (at n* itself adot = 0 and they would stall)
                    mu = 1.5 * self.model.theta * kpu ** (-2.0 / 3.0) / T_c
                    n_inj = n_inj + 3.0 * n_inj ** (2.0 / 3.0) / np.sqrt(mu)
                a_star = (3.0 * n_inj * V_mon / (4.0 * np.pi)) ** (1.0 / 3.0)
                a0 = max(a_star, self.grid.a_edges[0] * (1.0 + 1e-9))
                _, y = trajectory(rate, a0, dt, n_nodes=33, table=table)
                dN, dM = inject(self.grid, J * dt, y[::-1])
                N1 = N1 + dN
                M1 = M1 + dM
                born = float(dN.sum())
        return N1, M1, self.overflow_N + oN, self.overflow_M + oM, born

    def spike_jump(self, N, M, n_key, T_gas, dt):
        """The start mass of the spikes of (N, M) that the step at fixed gas n_key carries below the grid
        (``remap.spike_jump``; RAMSES gsd_remap_bins's lost_spm, merged audit CODE B1)."""
        lo, hi = self.grid.a_edges[0] * 0.3, self.grid.a_edges[-1] * 3.0
        if self.law is not None:
            table = self.law.table(n_key, lo, hi, self.table_points)
        else:
            table = velocity_table(self.adot(n_key, T_gas), lo, hi, self.table_points)
        return spike_jump(self.grid, N, M, lambda a: advance(table, a, dt), method=resolve(self.method))


def exchange_step(populations: List[Population], gas: Dict[str, float], T_gas: float,
                  dt: float, rtol: float = 1e-10, dlnn_max: float = 0.005,
                  max_depth: int = 20) -> Dict[str, float]:
    """Advance the populations and the gas over dt, implicitly in the gas.

    ``gas`` maps key species to number density [cm^-3]; it is updated in place
    and returned. Populations sharing a key species are solved together.

    Nucleation depends steeply on the gas density, so while newly formed
    grains are a non-negligible part (>1e-3) of a population the step is
    halved (up to ``max_depth`` times) until the key density changes by less
    than ``dlnn_max`` in ln per sub-step; the error of the backward-Euler
    gas update is then ~dlnn_max instead of the full depletion. Steps without
    nucleation are taken whole at any length.
    """
    by_key: Dict[str, List[Population]] = {}
    for p in populations:
        by_key.setdefault(p.model.key_species, []).append(p)
    for key, pops in by_key.items():
        _advance_key(pops, gas, key, T_gas, dt, rtol, dlnn_max, max_depth)
    return gas


def _advance_key(pops, gas, key, T_gas, dt, rtol, dlnn_max, depth):
    n0 = gas.get(key, 0.0)
    saved = [(p.N, p.M, p.overflow_N, p.overflow_M) for p in pops]
    born = _implicit_step(pops, gas, key, T_gas, dt, rtol)
    n1 = gas.get(key, 0.0)
    if depth <= 0 or n0 <= 0.0:
        return
    N_tot = sum(p.N.sum() for p in pops)
    if born > 1e-3 * N_tot and abs(np.log(max(n1, 1e-300) / n0)) > dlnn_max:
        for p, st in zip(pops, saved):
            p.N, p.M, p.overflow_N, p.overflow_M = st
        gas[key] = n0
        _advance_key(pops, gas, key, T_gas, 0.5 * dt, rtol, dlnn_max, depth - 1)
        _advance_key(pops, gas, key, T_gas, 0.5 * dt, rtol, dlnn_max, depth - 1)


def _implicit_step(pops, gas, key, T_gas, dt, rtol):
    """One backward-Euler step of the populations of one key species; returns
    the number nucleated."""
    total = gas.get(key, 0.0) + sum(p.key_atoms() for p in pops)
    if total <= 0.0:
        return 0.0
    cache = {}

    def dust_after(n):
        if n not in cache:
            cache[n] = [p.advanced(n, T_gas, dt) for p in pops]
        return cache[n]

    def residual(n):
        res = dust_after(n)
        return n + sum((r[1].sum() + r[3]) * p.key_atoms_per_gram
                       for r, p in zip(res, pops)) - total

    lo, hi = 0.0, total
    if residual(lo) >= 0.0:
        n = lo
    else:
        n = brentq(residual, lo, hi, xtol=rtol * total, rtol=rtol, maxiter=200)
        # The residual R(n) = n + dust(n) - total increases with n. The step needs -tol <= R(n) <= 0, tol = rtol total:
        # - R <= 0: the dust stays within the total, so the gas (total minus the dust) is >= 0 without a clamp, and
        #   the key element is conserved to round-off;
        # - R >= -tol: the gas is within tol of the solution.
        # brentq bounds |n - n*|, not R. Where the dust takes up the gas fast, R ~ (1 + k dt) (n - n*), so its root
        # could miss either side. Before 2026-11-26 the clamp below then created up to rtol x total; after a first fix,
        # the gas could be left ~(1 + k dt) rtol x total too high. Here the root is refined in its bracket by Illinois
        # regula falsi, keeping the R <= 0 side.
        tol = rtol * total
        r = residual(n)
        if not -tol <= r <= 0.0:
            a, ra, b, rb = (lo, residual(lo), n, r) if r > 0.0 else (n, r, hi, residual(hi))
            side = 0
            for _ in range(200):
                m = min(max((a * rb - b * ra) / (rb - ra), a), b)
                rm = residual(m)
                if rm <= 0.0:
                    a, ra = m, rm
                    if rm >= -tol:
                        break
                    if side == -1:
                        rb *= 0.5
                    side = -1
                else:
                    b, rb = m, rm
                    if side == 1:
                        ra *= 0.5
                    side = 1
                if b - a <= 1e-15 * b:
                    break
            n = a
    born = 0.0
    for p in pops:
        p._n_root = n                                   # (chain_exchange's spike jump at the root)
    for p, r in zip(pops, dust_after(n)):
        p.N, p.M, p.overflow_N, p.overflow_M, b = r
        born += b
    gas[key] = max(total - sum(p.key_atoms() for p in pops), 0.0)
    return born


# =====================================================================================================================
# The growth law of the per-cell exchange (decided 2026-11-28)
# =====================================================================================================================

#: the choices of ``GrowthOptions``
LAWS = ("reactants", "lebourlot12", "gd89")
DEFAULT_STICKING = "effective"
STICKING = ("effective", "esmerian26", "unity", "constant", "lebourlot12")
ICE = ("bare", "lebourlot12", "none")
CO = ("auto", "cell", "dubois", "none")
#: each law's ice treatment when ``GrowthOptions.ice`` is None
LAW_ICE = {"reactants": "bare", "lebourlot12": "lebourlot12", "gd89": "none"}

_GYR = 1e9 * 3.15576e7
#: the sublimation gate (decided 2026-11-28): sublimation is skipped where T_d lies below the temperature at which a
#: grain of GATE_RADIUS [cm] sublimates by GATE_RADIUS in GATE_TIME [s]
GATE_RADIUS = 1e-7
GATE_TIME = 10.0 * _GYR


@dataclass(frozen=True)
class GrowthOptions:
    """The growth law of the per-cell exchange and its options (module doc). Every field is a run-time choice with the
    decided default (2026-11-28), to be marginalised over.

    - ``law``: 'reactants', 'lebourlot12' or 'gd89'.
    - ``sticking``: the low-T_d sticking of 'reactants' ('lebourlot12' and 'gd89' carry their own): 'esmerian26'
      (Esmerian+26 per element, ``materials.esmerian26_sticking``), 'unity', 'constant' (``alpha``) or 'lebourlot12'
      (S(T) = 1 / (1 + 1e-4 T^1.5)). Above ``GrowthData.T_lo`` every option ramps to the vapour's evaporation
      coefficient (``sticking``).
    - ``alpha``: the value of sticking='constant'.
    - ``scale``: per-material factors on the low-T_d sticking of 'reactants', ((material name, f), ...): alpha_low
      becomes min(1, f alpha_low) below the ramp, which then runs from it (RAMSES ``gsd_growth_scale`` per chemtype).
      A material not named keeps f = 1 (``scale_of``). Refused under the other laws, and for names not in
      ``materials.MATERIALS``.
    - ``ice``: 'bare' (growth on the ice-free surface, s_ice = s_ice,0 + (1 - s_ice,0) f_bare), 'lebourlot12'
      (RAMSES's S_ice = 0.1 + 0.9 f_bare in [0.1, 1]) or 'none' (s_ice = 1); None: the law's own (``LAW_ICE``).
      'gd89' has no ice: it refuses any value but None (and so any ``s_ice0`` but 0).
    - ``s_ice0``: the sticking on ice relative to bare grains in [0, 1], used by ice 'bare' only (RAMSES
      ``gsd_growth_sice0``); 0 (the decided default): no growth on ice.
    - ``co``: carbon locked in CO does not grow grains (``available_gas``): 'auto' (the cell's n_CO if it gives one, else
      'dubois'), 'cell' (the cell's n_CO, required), 'dubois' (no gas carbon above ``co_density``) or 'none'.
    - ``co_density`` [cm^-3]: the n_H of the Dubois+24 cut.
    - ``cap`` [s^-1]: 'lebourlot12' only, RAMSES's ``max_accretion_rate`` on (dM/dt)/M, i.e. da/dt <= cap a / 3 (RAMSES's
      default 1e-7); None: no cap.

    An option set away from its default where its law or choice ignores it is refused: ``sticking`` under any law but
    'reactants', ``alpha`` with any sticking but 'constant', ``cap`` under any law but 'lebourlot12' (None is accepted
    everywhere) and ``co_density`` with co 'cell' or 'none'."""

    law: str = "reactants"
    sticking: str = DEFAULT_STICKING
    alpha: float = 0.3
    scale: tuple = ()
    ice: Optional[str] = None
    s_ice0: float = 0.0
    co: str = "auto"
    co_density: float = 1e3
    cap: Optional[float] = 1e-7

    def __post_init__(self):
        for name, val, allowed in (("law", self.law, LAWS), ("sticking", self.sticking, STICKING),
                                   ("co", self.co, CO)):
            if val not in allowed:
                raise ValueError(f"GrowthOptions.{name} = {val!r}; allowed: {allowed}")
        if self.ice is not None and self.ice not in ICE:
            raise ValueError(f"GrowthOptions.ice = {self.ice!r}; allowed: {ICE} or None")
        if not 0.0 < self.alpha <= 1.0:
            raise ValueError("GrowthOptions.alpha must lie in (0, 1]")
        from .materials import MATERIALS, resolve_material_name

        resolved = tuple((resolve_material_name(str(n)), float(f)) for n, f in self.scale)
        object.__setattr__(self, "scale", resolved)   # frozen
        names = [n for n, _ in resolved]
        if len(set(names)) != len(names):
            raise ValueError(f"GrowthOptions.scale names a material twice: {names}")
        if any(not (f > 0.0 and np.isfinite(f)) for _, f in resolved):
            raise ValueError("GrowthOptions.scale factors must be finite and > 0")
        if resolved and self.law != "reactants":       # options the law would silently ignore
            raise ValueError(f"GrowthOptions.scale is used by law 'reactants' only, not {self.law!r}")
        unknown = sorted(set(names) - set(MATERIALS))
        if unknown:
            raise ValueError(f"GrowthOptions.scale names unknown materials {unknown}; known: {sorted(MATERIALS)}")
        if self.law == "gd89" and self.ice is not None:
            raise ValueError("GrowthOptions.ice is not used by law 'gd89' (no ice)")
        if not 0.0 <= self.s_ice0 <= 1.0:
            raise ValueError("GrowthOptions.s_ice0 must lie in [0, 1]")
        if self.s_ice0 != 0.0 and self.ice_model != "bare":
            raise ValueError(f"GrowthOptions.s_ice0 is used by ice 'bare' only, not {self.ice_model!r}")
        # the other options a law or choice would silently ignore, set away from their defaults (merged audit CODE B10)
        if self.sticking not in (DEFAULT_STICKING, "esmerian26") and self.law != "reactants":
            raise ValueError(f"GrowthOptions.sticking is used by law 'reactants' only ({self.law!r} has its own)")
        if self.alpha != 0.3 and self.sticking != "constant":
            raise ValueError(f"GrowthOptions.alpha is used by sticking 'constant' only, not {self.sticking!r}")
        if self.cap not in (None, 1e-7) and self.law != "lebourlot12":
            raise ValueError(f"GrowthOptions.cap is used by law 'lebourlot12' only, not {self.law!r}")
        if self.co_density != 1e3 and self.co in ("cell", "none"):
            raise ValueError(f"GrowthOptions.co_density is used by co 'dubois' and 'auto' only, not {self.co!r}")

    def scale_of(self, name: str) -> float:
        """The low-T_d sticking factor of material ``name`` (``scale``; 1 if not named)."""
        return dict(self.scale).get(name, 1.0)

    @property
    def ice_model(self) -> str:
        """The ice treatment in force: ``ice``, or the law's own."""
        return self.ice if self.ice is not None else LAW_ICE[self.law]


def lebourlot12_sticking(T):
    """Le Bourlot+12 S(T) = 1 / (1 + 1e-4 T^1.5), as RAMSES writes it (their App. C.2, T2 = 464 K: an empirical H-atom
    law)."""
    T = np.asarray(T, float)
    return 1.0 / (1.0 + 1e-4 * T ** 1.5)


def low_sticking(opt: GrowthOptions, element: str, T_gas):
    """The sticking of ``element`` at T_d below the ramp, for ``opt.sticking``.

    - ``'effective'`` (CODE D2 default): calibrated effective carbon sticking
      (``materials.EFFECTIVE_CARBON_STICKING = 0.0022``) for C, and
      ``materials.esmerian26_sticking`` for all other elements.
    - ``'esmerian26'``: raw Esmerian+26 MD sticking for every element.
    """
    from .materials import EFFECTIVE_CARBON_STICKING, esmerian26_sticking

    T = np.asarray(T_gas, float)
    if opt.sticking == "effective":
        if element == "C":
            return np.full_like(T, EFFECTIVE_CARBON_STICKING)
        return np.asarray(esmerian26_sticking(element, T_gas), float)
    if opt.sticking == "esmerian26":
        return np.asarray(esmerian26_sticking(element, T_gas), float)
    if opt.sticking == "unity":
        return np.ones_like(T)
    if opt.sticking == "constant":
        return np.full_like(T, opt.alpha)
    return lebourlot12_sticking(T)


def sticking(opt: GrowthOptions, growth, vapour, element: str, T_gas, T_d, scale: float = 1.0):
    """alpha_e(T, T_d) of 'reactants': ``low_sticking`` up to ``growth.T_lo`` (times the material's ``scale``, capped at
    1: ``GrowthOptions.scale``), the vapour's flux-weighted evaporation coefficient
    (``SublimationModel.condensation_alpha``) from ``growth.T_hi``, log-linear in T_d between. At T_d >= T_hi growth
    and sublimation then balance at the vapour's saturation (detailed balance; with the sublimation per formula unit,
    ``CellLaw.E``, for every material whose vapour unit carries one key atom, silicate included)."""
    T_d = np.asarray(T_d, float)
    lo = np.array(np.broadcast_to(low_sticking(opt, element, T_gas), T_d.shape), float)
    if scale != 1.0:
        lo = np.minimum(1.0, scale * lo)
    f = np.clip((T_d - growth.T_lo) / (growth.T_hi - growth.T_lo), 0.0, 1.0)
    if not np.any(f > 0.0):
        return lo
    hi = np.asarray(vapour.condensation_alpha(np.maximum(T_d, 1.0)), float)
    ramp = np.exp(np.log(lo) + f * (np.log(hi) - np.log(lo)))
    return np.where(f >= 1.0, hi, np.where(f > 0.0, ramp, lo))


#: RAMSES's ``Hollenbach2009_icemodel`` (calima/dust_surface_chemistry.f90): O's mean speed per sqrt(T)
#: [cm s^-1 K^-1/2], F0 Y = 1e8 cm^-2 s^-1 x 3e-3, monolayers per unit H2O coverage (the mantle taken half H2O).
#: Thermal desorption of H2O ice (Hollenbach+09 Table 1 / Eq. 6-8): N_s * nu_0 = 1e27 cm^-2 s^-1, E_b/k_B = 4800 K.
#: Cosmic-ray-induced UV floor: F_CR,UV ~ 1e4 photons cm^-2 s^-1 at zeta_CR = 1e-16 s^-1
#: (Prasad & Tarafdar 1983; Shen et al. 2004; Hollenbach et al. 2009) => G0_cr = F_CR,UV / F0 = 1e-4 Habing.
H09_V_O = 3624.65
H09_F0_Y = 3e5
H09_LAYERS = 2.0
H09_T_ICE = 100.0
H09_NS_NU0 = 1.0e27
H09_EB_H2O = 4800.0
H09_G0_CR_REF = 1.0e-4
H09_ZETA_CR_REF = 1.0e-16


def hm79_o_sticking(T_gas, T_d):
    """Hollenbach & McKee (1979, ApJS 41, 555, Eq. 3.7) / Burke & Hollenbach (1983) smooth
    physisorption sticking probability of O atoms onto grain surfaces.

    Rolls off smoothly as T_gas^-2 at high temperature (zero hard cutoff)."""
    T = np.maximum(np.asarray(T_gas, float), 0.0)
    Td = np.maximum(np.asarray(T_d, float), 0.0)
    x = T / 100.0
    return 1.0 / (1.0 + 0.4 * np.sqrt((T + Td) / 100.0) + 0.2 * x + 0.08 * x * x)


def growth_stick(material, opt: GrowthOptions, T_gas, T_d, f_bare) -> dict:
    """Per element of the material's formula, the probability per bin that an ion of it hitting a grain sticks: the
    growth law's alpha_e s ('reactants': ``sticking`` at (T_gas, T_d) times the ice factor of ``f_bare``;
    'lebourlot12': S(T) times it), as ``CellLaw`` takes them (RAMSES ``gsd_growth_stick``). Sticking and
    grain-assisted recombination are exclusive outcomes of one collision, so the grain recombination of such an ion is
    scaled by 1 - alpha s (review P3, 2026-12-09; ``cell.precool(..., growth=...)``). For the key element this is the
    growth's own sticking; the partners, taken stoichiometrically, stick less often than their alpha s (an upper bound:
    labelled). 'gd89' has no per-element sticking and raises."""
    if opt.law not in ("reactants", "lebourlot12"):
        raise ValueError(f"growth_stick takes 'reactants' and 'lebourlot12', not {opt.law!r}")
    g = material.growth
    if g is None:
        raise ValueError(f"material {material.name!r} has no growth data")
    T_d = np.atleast_1d(np.asarray(T_d, float))
    s = ice_factor(np.broadcast_to(np.asarray(f_bare, float), T_d.shape), opt.ice_model, opt.s_ice0)
    if opt.law == "reactants":
        vap = material.sublimation_model(g.vapour)
        sc = opt.scale_of(material.name)
        return {e: sticking(opt, g, vap, e, T_gas, T_d, sc) * s for e in g.elements}
    s_lb = float(lebourlot12_sticking(T_gas))
    return {e: np.full(T_d.shape, s_lb) * s for e in g.elements}


def bare_fraction_h09(n_O, T, G0, T_d, dark=False, G0_cr=H09_G0_CR_REF, zeta_cr=None, o_sticking=True):
    """The ice-free fraction of the grain surface, until the effective ice model replaces it (CODE D5).

    With ``o_sticking=True`` (default), both the gas-temperature and dust-temperature transitions
    are C^inf-smooth with zero hard cutoffs:

    - O physisorption sticking uses Hollenbach & McKee (1979, Eq. 3.7) ``hm79_o_sticking(T, T_d)``,
      rolling off smoothly as T^-2 in warm/hot gas.
    - Desorption sums photodesorption ``(G0 + G0_cr_eff) * F0 * Y`` with H2O thermal desorption
      ``N_s * nu_0 * exp(-E_b / T_d)`` (Hollenbach+09 Table 1: N_s nu_0 = 1e27 cm^-2 s^-1, E_b = 4800 K).
    - Cosmic-ray-induced UV floor ``G0_cr_eff = G0_cr * (zeta_cr / 1e-16)`` applies in ``dark=True``
      (photon-free) cells whenever > 0.

    With ``o_sticking=False``, reproduces RAMSES's legacy ``Hollenbach2009_icemodel`` (unit sticking,
    hard step at T_d = 100 K) for backwards-compatible parity."""
    T_d = np.asarray(T_d, float)
    T_f = float(T)
    G0_cr_eff = float(G0_cr) * (float(zeta_cr) / H09_ZETA_CR_REF) if zeta_cr is not None else float(G0_cr)
    G0_cr_eff = max(G0_cr_eff, 0.0)
    G0_eff = G0_cr_eff if dark else (float(G0) + G0_cr_eff)

    if not o_sticking:
        if G0_eff <= 0.0:
            if n_O > 0.0:
                return np.where(T_d >= H09_T_ICE, 1.0, 0.0)
            return np.ones_like(T_d, dtype=float)
        N = H09_LAYERS * float(n_O) * (H09_V_O * math.sqrt(T_f)) / (G0_eff * H09_F0_Y)
        return np.where(T_d >= H09_T_ICE, 1.0, math.exp(-N))

    if n_O <= 0.0:
        return np.ones_like(T_d, dtype=float)
    s_o = hm79_o_sticking(T_f, T_d)
    r_th = H09_NS_NU0 * np.exp(-np.minimum(H09_EB_H2O / np.maximum(T_d, 1.0), 700.0))
    denom = G0_eff * H09_F0_Y + r_th
    num = H09_LAYERS * s_o * float(n_O) * (H09_V_O * math.sqrt(T_f))
    N = np.where(denom > 0.0, num / np.where(denom > 0.0, denom, 1.0), np.inf)
    return np.exp(-N)


def ice_factor(f_bare, ice: str, s_ice0: float = 0.0):
    """s_ice from the bare fraction: 'bare' s_ice,0 + (1 - s_ice,0) f_bare (``GrowthOptions.s_ice0``), 'lebourlot12'
    RAMSES's 0.1 + 0.9 f_bare clipped to [0.1, 1], 'none' 1."""
    f = np.asarray(f_bare, float)
    if ice == "bare":
        return f.copy() if s_ice0 == 0.0 else s_ice0 + (1.0 - s_ice0) * f
    if ice == "lebourlot12":
        return np.clip(0.1 + 0.9 * f, 0.1, 1.0)
    if ice == "none":
        return np.ones_like(f)
    raise ValueError(f"unknown ice treatment {ice!r}; allowed: {ICE}")


def available_gas(gas: dict, opt: GrowthOptions, n_H: float, n_CO: Optional[float] = None) -> dict:
    """The gas of each element available to growth [cm^-3] (``GrowthOptions.co``).

    - With the cell's CO ('cell', or 'auto' with ``n_CO`` given): C and O each lose n_CO, as RTZ's element densities for
      CALIMA exclude CO (``nElement_dep``).
    - 'dubois' (or 'auto' without ``n_CO``): above n_H = ``co_density`` no gas carbon is available, the rule of Dubois
      et al. (2024, Sect. 3.4: "carbon in the gas phase is fully molecular (CO) above a gas density of n > 1e3 H cm^-3").
    - 'none': all of it."""
    out = {e: float(v) for e, v in gas.items()}
    mode = opt.co
    if mode == "auto":
        mode = "cell" if n_CO is not None else "dubois"
    if mode == "cell":
        if n_CO is None:
            raise ValueError("GrowthOptions.co = 'cell' needs the cell's n_CO")
        for e in ("C", "O"):
            if e in out:
                out[e] = max(out[e] - float(n_CO), 0.0)
    elif mode == "dubois" and n_H > opt.co_density and "C" in out:
        out["C"] = 0.0
    return out


@functools.lru_cache(maxsize=64)
def formula_unit_kelvin(vapour, V_F: float) -> float:
    """theta_F [K], the Kelvin term's constant per formula unit of volume V_F [cm^3]: theta (V_F / V_u)^(2/3) from the
    vapour's theta per unit of volume V_u (theta ~ V^(2/3) sigma: theta_F N_F^-1/3 = (V_F / V_u) theta N_u^-1/3, the
    Kelvin term 2 V_F sigma / (k a))."""
    return float(vapour.theta) * (float(V_F) / float(vapour.unit_volume_cm3)) ** (2.0 / 3.0)


def sublimation_gate(model, a: float = GATE_RADIUS, t: float = GATE_TIME, V: Optional[float] = None,
                     theta: Optional[float] = None) -> float:
    """The T_d [K] at which a grain of radius ``a`` [cm] sublimates at the rate a / t [cm/s] (``model``'s flux with the
    Kelvin term, as ``CellLaw.E``: per unit of volume ``V`` [cm^3] with the constant ``theta`` [K], by default the
    model's own; ``CellLaw`` gives the formula unit's, V_F and ``formula_unit_kelvin``). The rate grows with T_d and
    falls with radius, so below this T_d no grain of radius >= a loses more than a in t: skipping the sublimation there
    is exact to that tolerance."""
    V = model.unit_volume_cm3 if V is None else float(V)
    th = model.theta if theta is None else float(theta)
    c = th * max(4.0 / 3.0 * math.pi * a ** 3 / V, 1.0) ** (-1.0 / 3.0)
    target = math.log(a / t / V)

    def f(T):
        return float(model.log_flux(T)) + min(c / T, 700.0) - target

    return brentq(f, 30.0, 2e4, xtol=1e-12, rtol=1e-15, maxiter=200)


def stage_fractions(stages: Optional[dict], element: str) -> np.ndarray:
    """The fractions of ``element``'s free gas in its ion stages z = 0, 1, ...: ``stages[element]``, normalised; all
    neutral where ``stages`` does not give the element."""
    if stages is None or element not in stages:
        return np.array([1.0])
    x = np.asarray(stages[element], float)
    if x.ndim != 1 or x.size == 0 or np.any(x < 0.0) or not x.sum() > 0.0:
        raise ValueError(f"stage fractions of {element!r} must be non-negative with a positive sum")
    return x / x.sum()


def _vbar(T, m_amu):
    return math.sqrt(8.0 * _KB * T / (math.pi * m_amu * _AMU))


class CellLaw:
    """da/dt(a; n_k) = n_k G_k(a) - E(a) of one composition's grains in one cell over one substep, for the laws
    'reactants' and 'lebourlot12' (module doc).

    Inputs, per bin of ``grid`` (the composition's grain bins): ``T_d`` [K], ``area`` = int a^2 dN [cm^2 cm^-3] of the
    current state, and at the node radii ``a_node`` [cm] (where precool solved the charge) the Coulomb factors
    ``D[:, z]`` of each ion charge z (column 0 is the neutrals' 1; None: neutral grains) and the bare fraction
    ``f_bare`` (None: 1). Per element of the material's formula: ``gas``, the density available to growth [cm^-3]
    (``available_gas``), and ``stages``, its free gas's fractions per ion stage (``stage_fractions``).

    Every per-bin quantity is computed once: the sticking alpha_e and the ice factor s per bin (at the bin's T_d), and
    the node values G_e,b = (V_F / nu_e) alpha_e,b s_b v_e sum_z x_e,z D_z,b / 4 ('lebourlot12': S(T) S_ice,b
    V_F v_e / (4 nu_e), the element totals). Between the nodes G_k is interpolated log-log in a, constant beyond the end
    nodes, as the mirror's ion focusing. E(a) = V_F J(T_d(a)) exp(min(theta_F N_F^-1/3 / T_d, 700)) is the vapour's
    sublimation (the material's ``GrowthData.vapour``) per formula unit (the user's decision of 2026-12-10, review
    P5): each unit the vapour's flux J carries away takes one formula unit V_F = m_F / rho of the grain, N_F =
    max(4/3 pi a^3 / V_F, 1), theta_F = ``formula_unit_kelvin`` (before: per vapour unit V_u, so that silicate, whose
    unit Mg2SiO4 is smaller than its formula unit MgFeSiO4, balanced growth at V_u / V_F = 0.82 of its saturation). It
    has T_d linear in ln a through the bins' geometric centres, and is zero where every bin lies below
    ``sublimation_gate`` (of V_F, theta_F). ``table`` caches G_k and E on the velocity table.

    The key k: 'reactants', the least area-weighted arrival per stoichiometric unit, argmin_e n_e sum_b area_b G_e,b;
    'lebourlot12', RAMSES's ``limit_rate``, argmin_e n_e / (nu_e sqrt(m_e)) over the element totals."""

    def __init__(self, material, grid, opt: GrowthOptions, T_gas: float, T_d, gas: dict, stages: Optional[dict],
                 area, a_node, D=None, f_bare=None, key: Optional[str] = None,
                 E_extra=None, allow_effective_with_extra_loss: bool = False):
        if opt.law not in ("reactants", "lebourlot12"):
            raise ValueError(f"CellLaw evaluates 'reactants' and 'lebourlot12', not {opt.law!r}")
        g = material.growth
        if g is None:
            raise ValueError(f"material {material.name!r} has no growth data")
        if not np.isclose(material.rho, grid.rho, rtol=1e-12):
            raise ValueError(f"the material's density ({material.rho}) differs from the grid's ({grid.rho})")
        missing = [e for e in g.elements if e not in gas]
        if missing:
            raise ValueError(f"the gas lacks the elements {missing} of {material.name!r}")
        if E_extra is not None and "C" in g.nu and not allow_effective_with_extra_loss:
            if (opt.law == "reactants" and opt.sticking == "effective") or opt.law == "lebourlot12":
                raise ValueError(
                    f"E_extra loss cannot be combined with effective carbon sticking (law={opt.law!r}, "
                    f"sticking={opt.sticking!r}) without allow_effective_with_extra_loss=True "
                    "(risk of double-counting carbon suppression)."
                )
        from .materials import ELEMENT_AMU

        nb = grid.n_bins
        self.material, self.growth, self.grid, self.opt = material, g, grid, opt
        self.vapour = material.sublimation_model(g.vapour)
        self.T_gas = float(T_gas)
        self.T_d = np.broadcast_to(np.asarray(T_d, float), (nb,)).copy()
        self.elements, self.nu = g.elements, g.nu
        self.per_gram = g.atoms_per_gram()
        self.V_F = g.unit_mass_amu * _AMU / grid.rho
        self.V_evap = self.V_F / float(g.units_per_formula)
        self.theta_F = formula_unit_kelvin(self.vapour, self.V_evap)
        self.n = {e: float(gas[e]) for e in self.elements}
        self.x = {e: stage_fractions(stages, e) for e in self.elements}
        self.area = np.asarray(area, float)
        self.a_node = np.asarray(a_node, float)
        self._D = None if D is None else np.asarray(D, float)
        self._E_extra = E_extra
        self.s_ice = ice_factor(np.ones(nb) if f_bare is None else np.asarray(f_bare, float), opt.ice_model,
                                opt.s_ice0)
        if opt.law == "reactants":
            sc = opt.scale_of(material.name)
            self.alpha = {e: sticking(opt, g, self.vapour, e, self.T_gas, self.T_d, sc) for e in self.elements}
            self.coul = {e: self._coulomb(e) for e in self.elements}
        else:
            s_lb = float(lebourlot12_sticking(self.T_gas))
            self.alpha = {e: np.full(nb, s_lb) for e in self.elements}
            self.coul = {e: np.ones(nb) for e in self.elements}
        self.v = {e: _vbar(self.T_gas, ELEMENT_AMU[e]) for e in self.elements}
        self.G_node = {e: self.V_F / self.nu[e] * self.alpha[e] * self.s_ice * self.v[e] * self.coul[e] / 4.0
                       for e in self.elements}
        if key is not None:
            if key not in self.nu:
                raise ValueError(f"key override {key!r} is not in formula elements {self.elements}")
            self.key = key
        else:
            self.key = self._key(ELEMENT_AMU)
        self.per_gram_key = self.per_gram[self.key]
        self.T_gate = sublimation_gate(self.vapour, V=self.V_evap, theta=self.theta_F)
        self.gated = bool(np.max(self.T_d) < self.T_gate)
        self._la_node = np.log(self.a_node)
        self._lG = np.log(np.maximum(self.G_node[self.key], 1e-300))
        self._table = None

    def element_fluxes(self) -> dict:
        """Cell-total area-weighted arrival flux F_e [atoms cm^-3 s^-1] per formula element:
        F_e = pi * n_e * v_e * sum_b area_b * alpha_e,b * s_b * coul_e,b (proportional to
        n_e * nu_e * sum_b area_b * G_e,b / V_F, used by CODE A4 partner release)."""
        return {
            e: self.n[e] * self.v[e] * float(np.sum(self.area * self.alpha[e] * self.s_ice * self.coul[e]))
            for e in self.elements
        }

    def _stage_D(self, z):
        if z == 0 or self._D is None:
            return np.ones(self.grid.n_bins)
        if z >= self._D.shape[1]:
            raise ValueError(f"no Coulomb factor for ion charge +{z}")
        return self._D[:, z]

    def _coulomb(self, e):
        out = np.zeros(self.grid.n_bins)
        for z, xz in enumerate(self.x[e]):
            if xz > 0.0:
                out = out + xz * self._stage_D(z)
        return out

    def _key(self, masses):
        r = None
        if self.opt.law == "reactants" and np.any(self.area > 0.0):
            r = [self.n[e] * float(np.sum(self.area * self.G_node[e])) for e in self.elements]
            if not any(v > 0.0 for v in r) and all(self.n[e] > 0.0 for e in self.elements):
                r = None                # nothing can stick (an iced surface): the rule below names the key
        if r is None:               # RAMSES's limit_rate (also with no grains to grow)
            r = [self.n[e] / (self.nu[e] * math.sqrt(masses[e])) for e in self.elements]
        return self.elements[int(np.argmin(r))]

    # -- the law ------------------------------------------------------------------------------------------------------
    def G(self, a):
        """G_k(a) [cm s^-1 per cm^-3 of the key element]; exactly 0 next to a node where nothing sticks (G_k,b = 0,
        e.g. an iced bin), where the log interpolation meets its 1e-300 floor."""
        la = np.log(np.maximum(np.asarray(a, float), 1e-30))
        G = np.exp(np.interp(la, self._la_node, self._lG))
        return np.where(G > 1e-280, G, 0.0)

    def _extra_loss(self, a):
        if self._E_extra is None:
            return 0.0
        if callable(self._E_extra):
            return np.maximum(np.asarray(self._E_extra(a), float), 0.0)
        arr = np.broadcast_to(np.asarray(self._E_extra, float), (self.grid.n_bins,))
        return np.maximum(np.interp(np.log(np.maximum(a, 1e-30)), np.log(self.grid.a_centres), arr), 0.0)

    def E(self, a):
        """The total loss term E(a) + E_extra(a) >= 0 [cm s^-1]."""
        a = np.asarray(a, float)
        extra = self._extra_loss(a)
        if self.gated:
            return np.zeros(a.shape) + extra
        V = self.V_evap
        T = np.interp(np.log(np.maximum(a, 1e-30)), np.log(self.grid.a_centres), self.T_d)
        N_F = np.maximum((4.0 / 3.0) * np.pi * np.maximum(a, 1e-30) ** 3 / V, 1.0)
        subl = V * self.vapour.flux(T) * np.exp(np.minimum(self.theta_F * N_F ** (-1.0 / 3.0) / T, 700.0))
        return subl + extra

    def _growth(self, n, a, G):
        grow = n * G
        if self.opt.law == "lebourlot12" and self.opt.cap is not None:
            grow = np.minimum(grow, self.opt.cap * np.asarray(a, float) / 3.0)
        return grow

    def rate(self, n, a):
        """da/dt(a) [cm s^-1] at the key element's density n [cm^-3]."""
        return self._growth(n, a, self.G(a)) - self.E(a)

    def table(self, n, a_lo, a_hi, n_points):
        """The velocity table (radii, da/dt) at n, as ``remap.velocity_table``; G_k and E cached at its radii."""
        key = (float(a_lo), float(a_hi), int(n_points))
        if self._table is None or self._table[0] != key:
            ta = np.geomspace(a_lo, a_hi, n_points)
            self._table = (key, ta, self.G(ta), self.E(ta))
        _, ta, G, E = self._table
        return ta, self._growth(n, ta, G) - E

    def shares(self, e):
        """Each ion stage's share of what element e deposits: x_z F_z / sum_z x_z F_z with
        F_z = sum_b area_b alpha_e,b s_b D_z,b, the area-weighted flux at the nodes (poptrans's nu_r R F_c / Phi_r);
        'lebourlot12' (no focusing), x_z."""
        x = self.x[e]
        if self.opt.law == "lebourlot12" or self._D is None or not np.any(self.area > 0.0):
            return x.copy()
        wa = self.area * self.alpha[e] * self.s_ice
        F = np.array([float(np.sum(wa * self._stage_D(z))) if xz > 0.0 else 0.0 for z, xz in enumerate(x)])
        f = x * F
        tot = f.sum()
        return f / tot if tot > 0.0 else x.copy()


# =====================================================================================================================
# The multi-element exchange of one chain, with per-stage carriers
# =====================================================================================================================

class StepRejected(RuntimeError):
    """An element of the formula other than the key would go negative: the substep must be retried shorter (RTZ
    halves ddt). ``element`` names it; the populations are left as they were."""

    def __init__(self, element, msg):
        super().__init__(msg)
        self.element = element


@dataclass
class ChainResult:
    """One chain's exchange over a substep: the key element, the grains' mass change dM [g cm^-3] (with what grew past
    the grid; negative: released), and per element its free gas after the step [cm^-3], the change of it and of each
    of its ion stages [cm^-3]; ``jump``: the start mass of the spikes that sublimated below the grid (part of dM's
    release; RAMSES's gsd_jump_m, merged audit CODE B1)."""

    key: str
    dM: float
    gas: dict
    d_gas: dict
    d_stages: dict
    jump: float = 0.0


def gd89_shares(x, area, alpha, D1):
    """Stage shares of an uptake under 'gd89' (today's law: the neutrals at the geometric rate, every ion focused as a
    +1 ion): x_0 F_0 : x_z F_1 with F_j = sum_b area_b alpha_b D_j,b (D_0 = 1; D1 None: no focusing)."""
    x = np.asarray(x, float)
    if D1 is None or x.size == 1 or not np.any(np.asarray(area) > 0.0):
        return x.copy()
    wa = np.asarray(area, float) * np.asarray(alpha, float)
    F0, F1 = float(np.sum(wa)), float(np.sum(wa * np.asarray(D1, float)))
    f = x * np.concatenate([[F0], np.full(x.size - 1, F1)])
    tot = f.sum()
    return f / tot if tot > 0.0 else x.copy()


def _settle(take, have):
    """poptrans's ``GrowthSystem.settle``: a stage asked for more than it holds gives the excess to the other stages of
    the element, in proportion to what they take (to what they hold, if they take nothing). The element's total
    covers the take, so every stage ends >= 0 and the sum is unchanged."""
    take = np.array(take, float)
    have = np.asarray(have, float)
    if not (float(np.sum(have)) > 0.0 and float(np.sum(take)) > 0.0):
        return np.zeros_like(take)
    for _ in range(take.size + 1):
        over = take > have
        if not np.any(over):
            break
        excess = float(np.sum(take[over] - have[over]))
        take[over] = have[over]
        room = np.where(over, 0.0, have - take)
        weight = np.where(over | (room <= 0.0), 0.0, take)
        if not weight.sum() > 0.0:
            weight = room
        wsum = float(weight.sum())
        if not wsum > 0.0:
            break
        take = take + excess * weight / wsum
    return np.minimum(take, have)


def chain_exchange(pop: Population, key: str, per_gram: dict, shares: dict, gas: dict, stages: dict, T_gas: float,
                   dt: float, rtol: float = 1e-10) -> ChainResult:
    """One exchange step of a chain whose formula has the elements of ``per_gram`` (atoms per gram of grains).

    ``pop`` moves with the key element's law (``CellLaw`` or today's GD89 ``Population``); ``gas`` holds each
    element's free gas available to growth [cm^-3] and ``stages`` its fractions per ion stage (``stage_fractions``).

    - The key: backward Euler in its density, the root of n + dust_k(n) = total (``_implicit_step``), so it is
      conserved to round-off and stays >= 0.
    - Every other element changes by -dM_F per_gram_e, dM_F the grains' mass change including what grew past the grid:
      stoichiometric. One that would go negative raises ``StepRejected`` (beyond round-off: 1e-13 of its total).
    - The stages: an uptake is drawn by ``shares[e]`` (the area-weighted flux share), a stage asked for more than it
      holds giving the excess to the others (``_settle``); what is released returns in the existing fractions, as
      RAMSES returns sputtered mass (labelled).

    A chain with no bin holding both number and mass is left as it is (RAMSES gsd_exchange_chain's skip; merged audit
    CODE B4)."""
    if not np.any((np.asarray(pop.N, float) > 0.0) & (np.asarray(pop.M, float) > 0.0)):
        return ChainResult(key, 0.0, {e: float(gas[e]) for e in per_gram}, dict.fromkeys(per_gram, 0.0),
                           {e: np.zeros_like(stage_fractions(stages, e), dtype=float) for e in per_gram})
    saved = (pop.N, pop.M, pop.overflow_N, pop.overflow_M)
    M0 = pop.M.sum() + pop.overflow_M
    sub = {key: float(gas[key])}
    pop._n_root = None
    _implicit_step([pop], sub, key, T_gas, dt, rtol)
    dM = (pop.M.sum() + pop.overflow_M) - M0
    jump = 0.0 if pop._n_root is None else pop.spike_jump(saved[0], saved[1], pop._n_root, T_gas, dt)
    new = {}
    for e, pg in per_gram.items():
        if e == key:
            new[e] = sub[key]
            continue
        n = float(gas[e]) - dM * pg
        if n < 0.0:
            if n < -1e-13 * (float(gas[e]) + (M0 + max(dM, 0.0)) * pg):
                pop.N, pop.M, pop.overflow_N, pop.overflow_M = saved
                raise StepRejected(e, f"the exchange would take {e} below zero ({n:.3e} cm^-3; key {key})")
            n = 0.0
        new[e] = n
    d_gas = {e: new[e] - float(gas[e]) for e in per_gram}
    d_stages = {}
    for e, d in d_gas.items():
        x = stage_fractions(stages, e)
        if d < 0.0:
            s = np.asarray(shares.get(e, x), float)
            d_stages[e] = -_settle(-d * s, float(gas[e]) * x)
        else:
            d_stages[e] = d * x
    return ChainResult(key, float(dM), new, d_gas, d_stages, jump)


def multi_chain_exchange(chains: List[tuple], gas: dict, stages: dict, T_gas: float, dt: float,
                         rtol: float = 1e-10, max_sweeps: int = 30) -> tuple:
    """Simultaneous multi-element exchange across arbitrary chains sharing elements (REV-P6).

    Each entry in ``chains`` is ``(pop, key, per_gram, shares)`` for one exchanging chain.
    Chains are partitioned into connected components by shared formula elements:

    - Single-chain components call ``chain_exchange`` directly (bit-identical, zero overhead).
    - Multi-chain components freeze each chain's key element, group chains by key, and solve
      via ``_implicit_step`` (single key) or damped Newton over the distinct key densities
      (multi-key, up to ``max_sweeps`` iterations, else restore all chains and raise ``StepRejected``).

    Returns ``(results_list, gas_new, d_stages_total)`` where ``results_list`` has one
    ``ChainResult`` per input chain (in the input order), ``gas_new`` maps every exchanged
    element to its post-step free-gas density, and ``d_stages_total`` maps every element to
    its net per-stage density change across all chains.
    """
    n_chains = len(chains)
    gas_out = {e: float(v) for e, v in gas.items()}
    d_stages_tot: Dict[str, np.ndarray] = {}
    results: List[Optional[ChainResult]] = [None] * n_chains

    if n_chains == 0:
        return results, gas_out, d_stages_tot

    # Partition chains into connected components by shared formula elements
    parent = list(range(n_chains))

    def _find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    el_owner: Dict[str, int] = {}
    for idx, (_pop, _key, per_gram, _shares) in enumerate(chains):
        for e in per_gram:
            if e in el_owner:
                ra, rb = _find(el_owner[e]), _find(idx)
                if ra != rb:
                    parent[rb] = ra
            else:
                el_owner[e] = idx

    components: Dict[int, List[int]] = {}
    for idx in range(n_chains):
        components.setdefault(_find(idx), []).append(idx)

    # Snapshot all populations so any StepRejected in any component leaves every chain untouched
    all_saved = [(c[0].N.copy(), c[0].M.copy(), c[0].overflow_N, c[0].overflow_M) for c in chains]
    try:
        for comp_indices in components.values():
            if len(comp_indices) == 1:
                idx = comp_indices[0]
                pop, key, per_gram, shares = chains[idx]
                sub_gas = {e: gas_out[e] for e in per_gram}
                res = chain_exchange(pop, key, per_gram, shares, sub_gas, stages, T_gas, dt, rtol=rtol)
                results[idx] = res
                for e, v in res.gas.items():
                    gas_out[e] = v
                    d_stages_tot[e] = d_stages_tot.get(e, 0.0) + res.d_stages[e]
                continue

            # Multi-chain connected component: block Gauss-Seidel over key-element groups
            comp_elements = sorted({e for idx in comp_indices for e in chains[idx][2]})
            gas0 = {e: float(gas_out[e]) for e in comp_elements}
            saved_c = {idx: (chains[idx][0].N.copy(), chains[idx][0].M.copy(),
                             chains[idx][0].overflow_N, chains[idx][0].overflow_M)
                       for idx in comp_indices}
            M0_c = {idx: float(chains[idx][0].M.sum() + chains[idx][0].overflow_M) for idx in comp_indices}
            active_c = {
                idx: bool(np.any((np.asarray(chains[idx][0].N, float) > 0.0)
                                 & (np.asarray(chains[idx][0].M, float) > 0.0)))
                for idx in comp_indices
            }
            scale_el = {
                e: gas0[e] + sum(M0_c[idx] * chains[idx][2].get(e, 0.0) for idx in comp_indices)
                for e in comp_elements
            }

            by_key: Dict[str, List[int]] = {}
            for idx in comp_indices:
                if active_c[idx]:
                    by_key.setdefault(chains[idx][1], []).append(idx)
            sorted_keys = sorted(by_key)

            dM_c = {idx: 0.0 for idx in comp_indices}
            n_curr = dict(gas0)
            converged = len(sorted_keys) == 0

            if len(sorted_keys) == 1:
                # Single shared key across all active chains: one exact _implicit_step
                k = sorted_keys[0]
                grp = by_key[k]
                grp_pops = [chains[j][0] for j in grp]
                for p in grp_pops:
                    p._n_root = None
                sub_k = {k: max(gas0[k], 0.0)}
                _implicit_step(grp_pops, sub_k, k, T_gas, dt, rtol)
                for j in grp:
                    p = chains[j][0]
                    dM_c[j] = float(p.M.sum() + p.overflow_M) - M0_c[j]
                for e in comp_elements:
                    n_curr[e] = gas0[e] - sum(dM_c[j] * chains[j][2].get(e, 0.0) for j in comp_indices)
                converged = True
            elif len(sorted_keys) >= 2:
                # Multi-key coupled component: damped Newton on the m <= 4 key-element densities.
                # Unlike plain Gauss-Seidel (which diverges when stoichiometric cross-ratio rho > 1,
                # e.g. enstatite key Mg + forsterite key Si), damped Newton converges quadratically
                # regardless of rho and ports to Fortran as a tiny m x m linear solve.
                m_keys = len(sorted_keys)
                scales_k = np.array([max(scale_el[k], 1e-300) for k in sorted_keys], dtype=float)
                gas0_k = np.array([gas0[k] for k in sorted_keys], dtype=float)
                # Warm-start each key independently via one scalar _implicit_step
                n_vec = np.zeros(m_keys, dtype=float)
                for a, k in enumerate(sorted_keys):
                    grp = by_key[k]
                    grp_pops = []
                    for j in grp:
                        p = chains[j][0]
                        p.N, p.M, p.overflow_N, p.overflow_M = (
                            saved_c[j][0].copy(), saved_c[j][1].copy(), saved_c[j][2], saved_c[j][3]
                        )
                        grp_pops.append(p)
                    sub_k = {k: max(gas0[k], 0.0)}
                    _implicit_step(grp_pops, sub_k, k, T_gas, dt, rtol)
                    n_vec[a] = sub_k[k]

                def _eval_res(nv):
                    dm = {idx: 0.0 for idx in comp_indices}
                    states = {}
                    for a, k in enumerate(sorted_keys):
                        nk = float(max(nv[a], 0.0))
                        for j in by_key[k]:
                            p = chains[j][0]
                            p.N, p.M, p.overflow_N, p.overflow_M = (
                                saved_c[j][0], saved_c[j][1], saved_c[j][2], saved_c[j][3]
                            )
                            r = p.advanced(nk, T_gas, dt)
                            states[j] = (r, nk)
                            dm[j] = float(r[1].sum() + r[3]) - M0_c[j]
                    res_k = np.array([
                        float(max(nv[a], 0.0)) + sum(dm[j] * chains[j][2].get(k, 0.0) for j in comp_indices) - gas0_k[a]
                        for a, k in enumerate(sorted_keys)
                    ], dtype=float)
                    return res_k, dm, states

                res_k, dm_cur, st_cur = _eval_res(n_vec)
                norm_cur = float(np.max(np.abs(res_k) / scales_k))
                for _it in range(max_sweeps):
                    if norm_cur <= 10.0 * rtol:
                        converged = True
                        break
                    # Finite-difference m x m Jacobian
                    J = np.zeros((m_keys, m_keys), dtype=float)
                    for b in range(m_keys):
                        h = max(1e-7 * max(n_vec[b], scales_k[b] * 1e-6), 1e-30 * scales_k[b])
                        nv_p = n_vec.copy()
                        nv_p[b] = n_vec[b] + h
                        res_p, _, _ = _eval_res(nv_p)
                        J[:, b] = (res_p - res_k) / h
                    try:
                        step = np.linalg.solve(J, -res_k)
                    except np.linalg.LinAlgError:
                        step = np.linalg.lstsq(J, -res_k, rcond=None)[0]
                    # Backtracking line search keeping n_vec >= 0
                    alpha = 1.0
                    accepted = False
                    for _bt in range(12):
                        nv_try = np.clip(n_vec + alpha * step, 0.0, scales_k)
                        res_try, dm_try, st_try = _eval_res(nv_try)
                        norm_try = float(np.max(np.abs(res_try) / scales_k))
                        if norm_try < norm_cur or norm_try <= 10.0 * rtol:
                            n_vec, res_k, dm_cur, st_cur, norm_cur = nv_try, res_try, dm_try, st_try, norm_try
                            accepted = True
                            break
                        alpha *= 0.5
                    if not accepted:
                        break
                if norm_cur <= 10.0 * rtol:
                    converged = True
                if not converged:
                    worst = sorted_keys[int(np.argmax(np.abs(res_k) / scales_k))]
                    raise StepRejected(worst, f"coupled multi-chain exchange did not converge (res={norm_cur:.2e})")
                # Commit converged states
                for j, (r, nk) in st_cur.items():
                    p = chains[j][0]
                    p.N, p.M, p.overflow_N, p.overflow_M, _ = r
                    p._n_root = nk
                    dM_c[j] = dm_cur[j]
                for e in comp_elements:
                    n_curr[e] = gas0[e] - sum(dM_c[j] * chains[j][2].get(e, 0.0) for j in comp_indices)

            # Verify non-negativity of every shared element after convergence
            for e in comp_elements:
                if n_curr[e] < 0.0:
                    if n_curr[e] < -1e-13 * max(scale_el[e], 1e-300):
                        raise StepRejected(e, f"coupled exchange would take {e} below zero ({n_curr[e]:.3e} cm^-3)")
                    n_curr[e] = 0.0

            # Compute stage updates tracking release R_e and uptake U_e separately (Physics M2)
            # and splitting settled uptake across chains so per-chain d_stages are finite and sum to total
            d_st_per_chain = {j: {} for j in comp_indices}
            for e in comp_elements:
                gas_out[e] = n_curr[e]
                x = stage_fractions(stages, e)
                R_e = 0.0
                U_e = 0.0
                w_sum = np.zeros_like(x, dtype=float)
                take_j_map = {}
                rel_j_map = {}
                for j in comp_indices:
                    dm_e = dM_c[j] * chains[j][2].get(e, 0.0)
                    if dm_e > 0.0:
                        U_e += dm_e
                        take_j_map[j] = dm_e
                        s_j = np.asarray(chains[j][3].get(e, x), float)
                        w_sum = w_sum + dm_e * s_j
                    elif dm_e < 0.0:
                        R_e += -dm_e
                        rel_j_map[j] = -dm_e
                tot_w = float(w_sum.sum())
                s_eff = w_sum / tot_w if tot_w > 0.0 else x
                have_e = gas0[e] * x + R_e * x
                u_settled = _settle(U_e * s_eff, have_e)
                d_stages_tot[e] = d_stages_tot.get(e, 0.0) + (R_e * x - u_settled)
                for j in comp_indices:
                    if e not in chains[j][2]:
                        continue
                    if j in rel_j_map:
                        d_st_per_chain[j][e] = rel_j_map[j] * x
                    elif j in take_j_map and U_e > 0.0:
                        d_st_per_chain[j][e] = -(take_j_map[j] / U_e) * u_settled
                    else:
                        d_st_per_chain[j][e] = np.zeros_like(x, dtype=float)

            for j in comp_indices:
                p, k, per_gram, _shares = chains[j]
                jump = (0.0 if (not active_c[j] or p._n_root is None)
                        else p.spike_jump(saved_c[j][0], saved_c[j][1], p._n_root, T_gas, dt))
                d_gas_j = {e: -dM_c[j] * pg for e, pg in per_gram.items()}
                results[j] = ChainResult(k, float(dM_c[j]), {e: n_curr[e] for e in per_gram},
                                         d_gas_j, d_st_per_chain[j], float(jump))
    except StepRejected:
        for (p, *_), (N0, M0_, oN0, oM0) in zip(chains, all_saved):
            p.N, p.M, p.overflow_N, p.overflow_M = N0, M0_, oN0, oM0
        raise

    return results, gas_out, d_stages_tot
