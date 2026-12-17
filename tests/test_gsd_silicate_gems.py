"""Topic 10 tests: charge-balanced GEMS silicate stoichiometry (gsd.silicate_gems), 3-scalar GEMSInventory
multi-step Si/Mg/Fe/O conservation across growth -> sputtering, float GrowthData.nu, iron_oxide & ac_o_mantle
materials, and stellar dust yields / arbitrary-grid seeding (gsd.stellar_yields)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from pycalima.gsd import grid as gmod, materials, silicate_gems as gems, sputtering, stellar_yields as sy

pytestmark = pytest.mark.gsd_quick


def test_growth_data_nu_preserves_floats_and_new_materials_registered():
    """GrowthData.nu returns float coefficients without truncation; iron_oxide and ac_o_mantle are registered."""
    gd = materials.GrowthData((("O", 3.2), ("Mg", 1.2), ("Si", 1.0)), 1000.0, 1160.0)
    assert math.isclose(gd.nu["O"], 3.2) and math.isclose(gd.nu["Mg"], 1.2)
    m_feo = materials.get_material("iron_oxide")
    m_aco = materials.get_material("ac_o_mantle")
    assert m_feo.growth.nu == {"Fe": 1.0, "O": 1.0}
    assert m_aco.growth.nu == {"C": 4.0, "O": 1.0}


def test_gems_stoichiometry_bounds_proportional_scaling_and_oxygen_limiting():
    """solve_gems_stoichiometry obeys 0 <= x + y_ox <= 2, z_O = 2+x+y_ox, volume-fraction Fe0 cap, and O-limiting."""
    rng = np.random.default_rng(42)
    for _ in range(100):
        j_si, j_mg, j_fe, j_o = 10.0 ** rng.uniform(-3, 2, size=4)
        st = gems.solve_gems_stoichiometry(j_si, j_mg, j_fe, j_o, f_ox=0.35, f_vol_fe_max=0.15)
        assert 0.0 <= st.x_Mg + st.y_Fe_ox <= 2.0 + 1e-12
        assert math.isclose(st.z_O, 2.0 + st.x_Mg + st.y_Fe_ox, rel_tol=1e-12)
        assert st.f_vol_fe <= 0.15 + 1e-12

    # Alpha-enhanced gas (Mg/Si = 5, Fe/Si = 1): proportional scaling must keep Fe2+ > 0
    st_alpha = gems.solve_gems_stoichiometry(1.0, 5.0, 1.0, 100.0, f_ox=0.35, f_vol_fe_max=0.15)
    assert st_alpha.regime == "olivine_capped"
    assert st_alpha.y_Fe_ox > 0.05
    assert math.isclose(st_alpha.x_Mg + st_alpha.y_Fe_ox, 2.0, rel_tol=1e-12)

    # Coulomb-focused O-limited CNM (J_O / J_Si = 2.5 < 4): oxygen caps x + y_ox = 0.5
    st_olim = gems.solve_gems_stoichiometry(1.0, 1.5, 1.0, 2.5, f_ox=0.35, f_vol_fe_max=0.15)
    assert st_olim.regime == "oxygen_limited"
    assert math.isclose(st_olim.x_Mg + st_olim.y_Fe_ox, 0.5, rel_tol=1e-12)
    assert math.isclose(st_olim.z_O, 2.5, rel_tol=1e-12)


def test_gems_inventory_conserves_all_four_elements_across_growth_and_sputtering():
    """Growing in CNM and then sputtering in HIM conserves Si, Mg, Fe, and O to < 1e-12."""
    gr = gmod.MassGrid(4.0 / 3.0 * math.pi * 3.5 * np.geomspace(5e-8, 2.5e-5, 9) ** 3, rho=3.5)
    N = np.full(8, 1e-10)
    M = N * np.sqrt(gr.m_edges[:-1] * gr.m_edges[1:])
    inv = gems.GEMSInventory(x_Mg=1.5, y_Fe_ox=0.2, y_Fe_met=0.1)
    gas = {"O": 2e-2, "Mg": 1.5e-3, "Si": 1.2e-3, "Fe": 1.0e-3}
    tot0 = {e: gas[e] + inv.element_densities(float(M.sum()))[e] for e in gas}

    # 1. Grow in CNM (changes bulk composition via new GEMS mantle)
    N1, M1, gas1, st = gems.gems_growth_step(gr, N, M, inv, gas, T_gas=100.0, T_d=np.full(8, 18.0), dt=1e12)
    assert float(M1.sum()) > float(M.sum())
    # Verify actual O taken from gas matches exact charge balance (2 + x + y_ox) * dSi
    dSi = gas["Si"] - gas1["Si"]
    dO = gas["O"] - gas1["O"]
    assert math.isclose(dO / dSi, st.z_O, rel_tol=1e-10)

    # 2. Sputter in HIM (returns atoms at chain's updated bulk inventory)
    adot = sputtering.erosion_rate("forsterite", T=1e6, n_H=1.0, rho=3.5)
    N2, M2, dM_sput = sputtering.sputter(gr, N1, M1, adot, dt=1e12, with_jump=False)
    assert dM_sput > 0.0
    ret = inv.return_to_gas(dM_sput)
    gas2 = {e: gas1[e] + ret[e] for e in gas1}

    tot2 = {e: gas2[e] + inv.element_densities(float(M2.sum()))[e] for e in gas2}
    for e in ("O", "Mg", "Si", "Fe"):
        assert math.isclose(tot2[e], tot0[e], rel_tol=1e-11), f"{e} drifted: {tot0[e]} vs {tot2[e]}"


def test_stellar_yields_and_arbitrary_grid_seeding_realizability():
    """IMF-integrated CCSN + AGB yields are positive and seed_chain_moments conserves mass & bin bounds."""
    y_sol = sy.imf_integrated_yields(Z=0.014, f_surv=0.15)
    y_low = sy.imf_integrated_yields(Z=0.0014, f_surv=0.15)
    assert y_sol["CCSN"]["mg_silicate"] > 0.0 and y_sol["CCSN"]["carbon"] > 0.0 and y_sol["CCSN"]["iron"] > 0.0
    assert y_sol["AGB"]["mg_silicate"] > y_low["AGB"]["mg_silicate"]  # AGB silicate scales with Z

    for nb in (4, 8, 16):
        gr = gmod.MassGrid(4.0 / 3.0 * math.pi * 3.5 * np.geomspace(5e-8, 2.5e-5, nb + 1) ** 3, rho=3.5)
        N, M = sy.seed_chain_moments(gr, 1.5e-25, a_0_cm=8e-6, sigma=0.5)
        assert math.isclose(float(M.sum()), 1.5e-25, rel_tol=1e-12)
        filled = M > 0.0
        m_bar = M[filled] / N[filled]
        assert np.all(m_bar >= gr.m_edges[:-1][filled] * (1.0 - 1e-12))
        assert np.all(m_bar <= gr.m_edges[1:][filled] * (1.0 + 1e-12))
