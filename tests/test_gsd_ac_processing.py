"""Topic 8 tests: skin-depth helper (hydrogen.skin_fraction), opt-in Alata+14/15 UV photolysis & H chemical
sputtering (gsd.ac_processing), anti-double-counting guards (effective & lebourlot12), and cell.py wiring."""
from __future__ import annotations

import math

import numpy as np
import pytest

from pycalima.gsd import ac_processing as acp, carbon, cell, exchange, hydrogen, materials

pytestmark = pytest.mark.gsd_quick


def test_skin_fraction_limits_and_continuity():
    """skin_fraction equals 1 for a <= d_skin, is continuous at d_skin, and saturates a*f/3 -> d_skin."""
    d = 1.5e-7
    a_small = np.array([0.5e-7, 1.0e-7, d])
    np.testing.assert_allclose(hydrogen.skin_fraction(a_small, d), 1.0)
    # Continuity across a = d_skin
    eps = 1e-12
    assert math.isclose(float(hydrogen.skin_fraction(d * (1.0 + eps), d)), 1.0, rel_tol=1e-9)
    # Large-grain limit: a * f_skin(a) / 3 -> d_skin
    a_big = 1.0e-3
    assert math.isclose(a_big * float(hydrogen.skin_fraction(a_big, d)) / 3.0, d, rel_tol=1e-3)


def test_uv_photolysis_magnitude_limits_and_ice_gate():
    """CNM photolysis is H-supply limited (~1-2e-21 cm/s at large a), vanishes in dark cores and under ice."""
    mod = acp.ACProcessingModel()
    a = np.array([1.0e-7, 1.0e-6, 1.0e-5, 1.0e-4])
    e_tot, e_phot, e_chem = mod.erosion_speed(a, n_HI=30.0, T_gas=100.0, f_bare=1.0, G0_bg=1.0)
    # Default eta_chem = 0 -> e_chem == 0
    np.testing.assert_allclose(e_chem, 0.0)
    np.testing.assert_allclose(e_tot, e_phot)
    # CNM magnitude check: ~1-3e-21 cm/s for large grains (a >> d_skin)
    assert 5e-22 < e_phot[-1] < 5e-21
    # Saturates at large a (finite, independent of a)
    assert math.isclose(e_phot[-1], e_phot[-2], rel_tol=0.05)
    # Dark cell -> 0
    assert np.all(mod.erosion_speed(a, n_HI=30.0, T_gas=100.0, G0_bg=1.0, dark=True)[1] == 0.0)
    # Iced surface -> 0
    assert np.all(mod.erosion_speed(a, n_HI=30.0, T_gas=100.0, f_bare=0.0, G0_bg=1.0)[1] == 0.0)


def test_chemical_sputtering_shares_mennella_activation_barrier():
    """Opt-in H chemical sputtering scales with hydrogen.sigma_f(T)/SIGMA_F (70 K barrier) and vanishes under ice."""
    mod = acp.ACProcessingModel(params=acp.ACProcessingParams(eta_chem=1e-4))
    a = np.array([1e-6])
    _, _, ec_300 = mod.erosion_speed(a, n_HI=30.0, T_gas=300.0, f_bare=1.0, dark=True)
    _, _, ec_10 = mod.erosion_speed(a, n_HI=30.0, T_gas=10.0, f_bare=1.0, dark=True)
    # Ratio should match (sigma_f(10)/sigma_f(300)) * sqrt(10/300)
    expected = (float(hydrogen.sigma_f(10.0)) / float(hydrogen.sigma_f(300.0))) * math.sqrt(10.0 / 300.0)
    assert math.isclose(ec_10[0] / ec_300[0], expected, rel_tol=1e-12)
    assert mod.erosion_speed(a, n_HI=30.0, T_gas=300.0, f_bare=0.0, dark=True)[2][0] == 0.0


def test_anti_double_counting_guard_for_effective_and_lebourlot12():
    """Combining ACProcessingModel with sticking='effective' or law='lebourlot12' raises unless opted in."""
    layout = carbon.CarbonLayout(n_pah_bins=0, n_grain_bins=6)
    gr = layout.grid()
    mat = materials.get_material("themis_ac")
    N = np.full(6, 1e-10)
    M = N * np.sqrt(gr.m_edges[:-1] * gr.m_edges[1:])
    c = cell.Composition(gr, N, M, key="C", per_gram=mat.growth.atoms_per_gram()["C"],
                         material="graphite", grain=mat, ac_processing=acp.ACProcessingModel())
    inp = cell.CellInputs(T=100.0, T_d=18.0, n_H=30.0, n_e=0.03, n_HI=30.0, gas={"C": 1e-2, "O": 2e-2}, G0=1.7, G0_bg=1.7)

    with pytest.raises(ValueError, match="double-counting"):
        cell.update([c], inp, None, dt=1e11,
                    opt=cell.Options(processes=frozenset({"accretion"}), growth=exchange.GrowthOptions(law="reactants", sticking="effective")))
    with pytest.raises(ValueError, match="double-counting"):
        cell.update([c], inp, None, dt=1e11,
                    opt=cell.Options(processes=frozenset({"accretion"}), growth=exchange.GrowthOptions(law="lebourlot12")))


def test_cell_update_with_esmerian26_and_ac_processing_conserves_carbon_and_erodes_wnm():
    """End-to-end cell.update with sticking='esmerian26' + ACProcessingModel conserves carbon exactly and erodes in WNM."""
    layout = carbon.CarbonLayout(n_pah_bins=0, n_grain_bins=8)
    gr = layout.grid()
    mat = materials.get_material("themis_ac")
    N = np.full(8, 1e-10)
    M = N * np.sqrt(gr.m_edges[:-1] * gr.m_edges[1:])
    c = cell.Composition(gr, N.copy(), M.copy(), key="C", per_gram=mat.growth.atoms_per_gram()["C"],
                         material="graphite", grain=mat, ac_processing=acp.ACProcessingModel())
    # WNM: low n_C, strong FUV -> net erosion (unlike effective 0.0022 which can never go negative)
    gas0 = {"C": 1e-4, "O": 2e-4}
    inp = cell.CellInputs(T=8000.0, T_d=20.0, n_H=0.5, n_e=0.05, n_HI=0.45, gas=gas0, G0=1.7, G0_bg=1.7)
    opt = cell.Options(processes=frozenset({"accretion"}),
                       growth=exchange.GrowthOptions(law="reactants", sticking="esmerian26"))
    tot0 = gas0["C"] + float(c.M.sum()) * c.per_gram
    res = cell.update([c], inp, None, dt=1e13, opt=opt)
    tot1 = res.gas["C"] + float(c.M.sum()) * c.per_gram
    assert math.isclose(tot1, tot0, rel_tol=1e-12)
    assert float(c.M.sum()) < float(M.sum())
