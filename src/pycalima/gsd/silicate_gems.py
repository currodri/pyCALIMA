"""Charge-balanced variable silicate stoichiometry with GEMS metallic Fe0 inclusions (Topic 10).

Models amorphous silicate mantles of composition ``(Mg_x Fe2+_y) Si O_{2 + x + y}`` plus embedded metallic
iron inclusions ``Fe0_{y_met}`` (GEMS; Jones+13 a-Sil_Fe, Rogantini+20, Westphal+19), avoiding both:

- Jager et al. (2026, Sec. 2.4.3) independent element caps (which allow ``Mg + Fe > 2 Si`` cation excess
  and ``O > 2 Si + Mg + Fe`` hyper-oxidation, violating valence charge balance), and
- FIRE ``Elemental`` (Choban+22/24) unconstrained per-element accretion without mineralogical bounds.

Exact algebraic invariants:

- Cation bound: ``0 <= x_Mg + y_Fe_ox <= 2`` (continuously spanning silica ``SiO2`` at 0, pyroxene at 1,
  and olivine at 2), with proportional scaling of ``x_Mg`` and ``y_Fe_ox`` when ``x0 + y0 > 2``.
- Valence charge balance: ``z_O == 2 + x_Mg + y_Fe_ox`` identically (zero unbonded oxygen).
- GEMS metallic Fe0 inclusions: capped by volume fraction ``f_vol_fe <= f_vol_fe_max`` (configurable,
  default 0.15, matching observed GEMS ~5-15% FeNi/FeS by volume).
- Multi-step element conservation: ``GEMSInventory`` tracks 3 bulk scalars per silicate chain per cell
  (``x_Mg``, ``y_Fe_ox``, ``y_Fe_met``; ``z_O`` follows from charge balance) so growth in one gas phase
  followed by sputtering/sublimation in another conserves Si, Mg, Fe, and O to machine precision.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from . import exchange, materials

AMU = 1.66053906660e-24
RHO_FE = 7.87         # g cm^-3, metallic Fe
RHO_SIO2 = 2.20       # g cm^-3, amorphous SiO2
RHO_MG_OLIV = 3.27    # g cm^-3, amorphous/crystalline Mg2SiO4
RHO_FE_OLIV = 4.39    # g cm^-3, fayalite Fe2SiO4


def silicate_host_density(x_Mg: float, y_Fe_ox: float) -> float:
    """Volume-interpolated density [g cm^-3] of amorphous ``(Mg_x Fe2+_y)SiO_{2+x+y}``."""
    s = min(max(float(x_Mg) + float(y_Fe_ox), 0.0), 2.0)
    if s <= 0.0:
        return RHO_SIO2
    f_ol = 0.5 * s
    f_fe = float(y_Fe_ox) / s
    rho_ol = (1.0 - f_fe) * RHO_MG_OLIV + f_fe * RHO_FE_OLIV
    return (1.0 - f_ol) * RHO_SIO2 + f_ol * rho_ol


def gems_effective_density(x_Mg: float, y_Fe_ox: float, y_Fe_met: float) -> tuple[float, float]:
    """Return ``(rho_eff [g cm^-3], f_vol_fe)`` for a GEMS silicate + metallic Fe0 mantle."""
    el = materials.ELEMENT_AMU
    z_O = 2.0 + float(x_Mg) + float(y_Fe_ox)
    m_sil = el["Si"] + float(x_Mg) * el["Mg"] + float(y_Fe_ox) * el["Fe"] + z_O * el["O"]
    m_fe = max(float(y_Fe_met), 0.0) * el["Fe"]
    rho_sil = silicate_host_density(x_Mg, y_Fe_ox)
    v_sil = m_sil / rho_sil
    v_fe = m_fe / RHO_FE
    v_tot = v_sil + v_fe
    return float((m_sil + m_fe) / v_tot), float(v_fe / v_tot)


@dataclass(frozen=True)
class GEMSStoichiometry:
    """Instantaneous charge-balanced mantle stoichiometry ``(Mg_x Fe2+_y)SiO_{2+x+y} + y_met Fe0``."""

    x_Mg: float
    y_Fe_ox: float
    y_Fe_met: float
    z_O: float
    rho_eff: float
    f_vol_fe: float
    area_bias: float          # (rho_grid / rho_eff)^(2/3) diagnostic
    regime: str               # 'cation_limited', 'olivine_capped', 'oxygen_limited', 'si_oxygen_limited'
    growth_data: materials.GrowthData

    @property
    def y_Fe_tot(self) -> float:
        return self.y_Fe_ox + self.y_Fe_met


def solve_gems_stoichiometry(J_Si: float, J_Mg: float, J_Fe: float, J_O: float,
                             f_ox: float = 0.35, f_vol_fe_max: float = 0.15,
                             rho_grid: float = 3.5) -> GEMSStoichiometry:
    """Solve instantaneous charge-balanced GEMS stoichiometry from per-element arrival fluxes ``J_e``.

    ``f_ox`` (opt-in model parameter, default 0.35): fraction of arriving Fe directed into oxidized
    ``Fe2+`` silicate sites before filling metallic ``Fe0`` GEMS inclusions.
    ``f_vol_fe_max`` (opt-in model parameter, default 0.15): maximum volume fraction of metallic ``Fe0``
    inclusions in the mantle (GEMS observations: ~5-15% by volume).
    """
    j_si = max(float(J_Si), 0.0)
    j_mg = max(float(J_Mg), 0.0)
    j_fe = max(float(J_Fe), 0.0)
    j_o = max(float(J_O), 0.0)
    fox = min(max(float(f_ox), 0.0), 1.0)
    fv_max = min(max(float(f_vol_fe_max), 0.0), 0.9)

    if j_si <= 0.0 or j_o <= 0.0:
        # Degenerate zero-Si or zero-O arrival: return neutral MgSiO3 proxy with zero growth
        x, y_ox, y_met = 1.0, 0.0, 0.0
        regime = "no_growth"
    else:
        x0 = j_mg / j_si
        y0 = fox * j_fe / j_si
        s_cat = x0 + y0
        if s_cat > 2.0:
            scale = 2.0 / s_cat
            x, y_ox = x0 * scale, y0 * scale
            regime = "olivine_capped"
        else:
            x, y_ox = x0, y0
            regime = "cation_limited"

        # Oxygen availability check (normal CNM regime when Coulomb focusing boosts Mg+/Si+/Fe+ over neutral O)
        o_ratio = j_o / j_si
        o_need = 2.0 + x + y_ox
        j_si_eff = j_si
        if o_ratio < o_need:
            if o_ratio <= 2.0:
                # Oxygen limits SiO2 formation itself
                x, y_ox = 0.0, 0.0
                j_si_eff = 0.5 * j_o
                regime = "si_oxygen_limited"
            else:
                avail_cat = o_ratio - 2.0
                scale_o = avail_cat / max(x + y_ox, 1e-300)
                x *= scale_o
                y_ox *= scale_o
                regime = "oxygen_limited"

        # Remaining arriving Fe enters metallic Fe0 inclusions up to volume-fraction cap f_vol_fe_max
        j_fe_rem = max(j_fe - y_ox * j_si_eff, 0.0)
        y_met_raw = j_fe_rem / max(j_si_eff, 1e-300)
        if fv_max > 0.0 and y_met_raw > 0.0:
            el = materials.ELEMENT_AMU
            z_o_tmp = 2.0 + x + y_ox
            m_sil = el["Si"] + x * el["Mg"] + y_ox * el["Fe"] + z_o_tmp * el["O"]
            v_sil = m_sil / silicate_host_density(x, y_ox)
            y_met_cap = (fv_max / (1.0 - fv_max)) * v_sil * RHO_FE / el["Fe"]
            y_met = min(y_met_raw, y_met_cap)
        else:
            y_met = 0.0

    if x <= 1e-12:
        x = 0.0
    if y_ox + y_met <= 1e-12:
        y_ox, y_met = 0.0, 0.0
    z_O = 2.0 + x + y_ox
    rho_eff, f_vol = gems_effective_density(x, y_ox, y_met)
    area_bias = (float(rho_grid) / rho_eff) ** (2.0 / 3.0)
    y_fe_tot = y_ox + y_met
    formula = [("O", z_O), ("Si", 1.0)]
    if x > 0.0:
        formula.append(("Mg", x))
    if y_fe_tot > 0.0:
        formula.append(("Fe", y_fe_tot))
    gd = materials.GrowthData(
        tuple(formula), 1000.0, 1160.0, vapour="fiducial",
        sources=dict(formula=f"charge-balanced GEMS (Mg_{x:.3f} Fe2+_{y_ox:.3f})SiO_{z_O:.3f} + {y_met:.3f} Fe0"),
    )
    return GEMSStoichiometry(x, y_ox, y_met, z_O, rho_eff, f_vol, area_bias, regime, gd)


@dataclass
class GEMSInventory:
    """3-scalar bulk composition inventory per silicate chain per cell (``x_Mg``, ``y_Fe_ox``, ``y_Fe_met``).

    ``z_O = 2 + x_Mg + y_Fe_ox`` follows identically from charge balance. Tracking these 3 scalars
    per chain guarantees exact 4-element (Si, Mg, Fe, O) conservation across growth and sputtering
    without adding per-bin hydro tracers.
    """

    x_Mg: float = 1.2
    y_Fe_ox: float = 0.0
    y_Fe_met: float = 0.0

    @property
    def z_O(self) -> float:
        return 2.0 + self.x_Mg + self.y_Fe_ox

    @property
    def y_Fe_tot(self) -> float:
        return self.y_Fe_ox + self.y_Fe_met

    @property
    def unit_mass_amu(self) -> float:
        el = materials.ELEMENT_AMU
        return el["Si"] + self.x_Mg * el["Mg"] + self.y_Fe_tot * el["Fe"] + self.z_O * el["O"]

    def atoms_per_gram(self) -> dict[str, float]:
        """Exact atoms of ``O, Mg, Si, Fe`` per gram of the chain's current bulk composition."""
        m = self.unit_mass_amu * AMU
        return {
            "O": self.z_O / m,
            "Mg": self.x_Mg / m,
            "Si": 1.0 / m,
            "Fe": self.y_Fe_tot / m,
        }

    def element_densities(self, M_tot: float) -> dict[str, float]:
        """Total atoms per cm^3 of each element locked in dust mass ``M_tot`` [g cm^-3]."""
        apg = self.atoms_per_gram()
        return {e: float(M_tot) * v for e, v in apg.items()}

    def record_growth(self, M_old: float, dM_added: float, stoich: GEMSStoichiometry) -> None:
        """Mix newly accreted mantle mass ``dM_added`` of composition ``stoich`` into the bulk inventory."""
        if dM_added <= 0.0:
            return
        n_si_old = max(float(M_old), 0.0) / (self.unit_mass_amu * AMU)
        n_si_new = float(dM_added) / (stoich.growth_data.unit_mass_amu * AMU)
        n_si_tot = n_si_old + n_si_new
        if n_si_tot <= 0.0:
            return
        self.x_Mg = (n_si_old * self.x_Mg + n_si_new * stoich.x_Mg) / n_si_tot
        self.y_Fe_ox = (n_si_old * self.y_Fe_ox + n_si_new * stoich.y_Fe_ox) / n_si_tot
        self.y_Fe_met = (n_si_old * self.y_Fe_met + n_si_new * stoich.y_Fe_met) / n_si_tot

    def return_to_gas(self, dM_lost: float) -> dict[str, float]:
        """Atoms ``{O, Mg, Si, Fe}`` returned to gas when mass ``dM_lost`` [g cm^-3] is sputtered/sublimated."""
        apg = self.atoms_per_gram()
        dm = max(float(dM_lost), 0.0)
        return {e: dm * v for e, v in apg.items()}


def gems_growth_step(grid, N, M, inv: GEMSInventory, gas: dict[str, float], T_gas: float, T_d,
                     dt: float, D=None, f_bare=None, opt: exchange.GrowthOptions = exchange.GrowthOptions(law="reactants"),
                     stages: dict | None = None, f_ox: float = 0.35, f_vol_fe_max: float = 0.15,
                     method=None) -> tuple[np.ndarray, np.ndarray, dict[str, float], GEMSStoichiometry]:
    """Two-pass charge-balanced GEMS silicate growth step conserving ``Si, Mg, Fe, O`` to machine precision.

    Pass 1 evaluates reference per-element arrival fluxes ``J_e`` (including sticking, ice coverage, and
    Coulomb focusing ``D``). Pass 2 builds the charge-balanced ``CellLaw`` with ``key='Si'`` pinned at
    ``rho = grid.rho``, advances via ``exchange.chain_exchange``, and updates ``inv`` in place.
    """
    from .closures import area_node, pieces, radius_moments

    base_mat = replace(materials.get_material("silicate"), rho=float(grid.rho))
    area = radius_moments(pieces(grid, N, M, method), 2)
    a_nodes = area_node(grid, N, M, method)[0]
    els = ("O", "Mg", "Si", "Fe")
    st_map = {e: np.array([0.0, 1.0]) if e != "O" else np.array([1.0]) for e in els} if stages is None else stages
    avail = {e: max(float(gas.get(e, 0.0)), 0.0) for e in els}

    # Pass 1: reference arrival fluxes J_e
    ref_law = exchange.CellLaw(base_mat, grid, opt, T_gas, T_d, avail, st_map, area, a_nodes, D=D, f_bare=f_bare)
    J = ref_law.element_fluxes()
    stoich = solve_gems_stoichiometry(J["Si"], J["Mg"], J["Fe"], J["O"],
                                      f_ox=f_ox, f_vol_fe_max=f_vol_fe_max, rho_grid=float(grid.rho))
    if float(np.sum(area)) <= 0.0 or dt <= 0.0:
        return np.asarray(N, float).copy(), np.asarray(M, float).copy(), dict(gas), stoich

    # Pass 2: charge-balanced CellLaw; pin key='O' when O limits SiO2 formation, else 'Si'
    key_el = "O" if stoich.regime == "si_oxygen_limited" else "Si"
    gems_mat = replace(base_mat, growth=stoich.growth_data)
    law = exchange.CellLaw(gems_mat, grid, opt, T_gas, T_d, avail, st_map, area, a_nodes,
                           D=D, f_bare=f_bare, key=key_el)
    pop = exchange.Population(law.vapour, grid, np.asarray(N, float).copy(), np.asarray(M, float).copy(),
                              T_d, nucleation=False, method=method, law=law)
    apg = stoich.growth_data.atoms_per_gram()
    shares = {e: law.shares(e) for e in apg}
    M_old = float(np.sum(M))
    res = exchange.chain_exchange(pop, key_el, apg, shares, {e: avail[e] for e in apg},
                                  {e: st_map[e] for e in apg}, T_gas, dt)
    overflow = float(getattr(pop, "overflow_M", 0.0))
    if overflow > 0.0:
        pop.M[-1] += overflow
        pop.N[-1] += float(getattr(pop, "overflow_N", 0.0))
        pop.N[-1] = float(np.clip(pop.N[-1], pop.M[-1] / float(grid.m_edges[-1]), pop.M[-1] / float(grid.m_edges[-2])))
    dM = float(res.dM)
    new_gas = dict(gas)
    if dM >= 0.0:
        inv.record_growth(M_old, dM, stoich)
        for e, val in res.gas.items():
            new_gas[e] = float(val)
    else:
        # Sublimation returns atoms at the chain's bulk inventory for exact 4-element conservation
        ret = inv.return_to_gas(-dM)
        for e, dv in ret.items():
            new_gas[e] = float(gas.get(e, 0.0)) + dv
    return pop.N.copy(), pop.M.copy(), new_gas, stoich
